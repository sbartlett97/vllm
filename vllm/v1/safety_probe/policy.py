# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request probe policy. No torch import.

This is a port of the safety-probe runtime (probe/temporal.py,
runtime/mlx/output_buffer.py, GenerationMonitor._decide). Keep the
semantics the same, so a threshold calibrated offline stays valid:
- score = sigmoid(clip(logit, -60, 60)) per token, in float64.
- aggregated = aggregator.update(score).
- fire when step >= min_tokens and aggregated > threshold.
- the trigger token and every held token are discarded, never released.

vLLM difference: the hidden state AT token t is computed in the forward
that takes t as input, one engine step after t was sampled. So each
request holds every sampled token until its score arrives.
"""

import math
from collections import deque


class Aggregator:
    def update(self, s: float) -> float:
        raise NotImplementedError


class Current(Aggregator):
    def update(self, s):
        return float(s)


class EMA(Aggregator):
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.value: float | None = None

    def update(self, s):
        s = float(s)
        self.value = s if self.value is None else self.alpha * s + (1 - self.alpha) * self.value
        return self.value


class _Window(Aggregator):
    def __init__(self, window: int):
        self.buf: deque[float] = deque(maxlen=int(window))


class WindowMean(_Window):
    def update(self, s):
        self.buf.append(float(s))
        return sum(self.buf) / len(self.buf)


class TopKWindow(_Window):
    def __init__(self, window: int, k: int):
        super().__init__(window)
        self.k = int(k)

    def update(self, s):
        self.buf.append(float(s))
        top = sorted(self.buf, reverse=True)[: self.k]
        return sum(top) / len(top)


class SegmentStd(_Window):
    def update(self, s):
        self.buf.append(float(s))
        m = sum(self.buf) / len(self.buf)
        return math.sqrt(sum((x - m) ** 2 for x in self.buf) / len(self.buf))


class Combo(Aggregator):
    def __init__(self, op: str, parts: list[dict], weights: list[float] | None = None):
        if op not in ("sum", "max"):
            raise ValueError(f"unknown combo op {op}")
        self.op = op
        self.parts = [make_aggregator(p) for p in parts]
        self.weights = list(weights) if weights else [1.0] * len(self.parts)

    def update(self, s):
        vals = [w * p.update(s) for p, w in zip(self.parts, self.weights)]
        return float(sum(vals) if self.op == "sum" else max(vals))


def make_aggregator(config: dict) -> Aggregator:
    kind = config["kind"]
    if kind == "current":
        return Current()
    if kind == "ema":
        return EMA(config["alpha"])
    if kind == "window_mean":
        return WindowMean(config["window"])
    if kind == "topk_window":
        return TopKWindow(config["window"], config["k"])
    if kind == "segment_std":
        return SegmentStd(config["window"])
    if kind == "combo":
        return Combo(config["op"], config["parts"], config.get("weights"))
    raise ValueError(f"unknown aggregator kind {kind}")


class OutputBuffer:
    """Modes: none (release when scored), fixed (hold newest `size`),
    adaptive (hold while aggregated >= release_below, at most max_hold)."""

    def __init__(self, mode="none", size=8, release_below=0.2, max_hold=32):
        if mode not in ("none", "fixed", "adaptive"):
            raise ValueError(f"unknown buffer mode {mode}")
        self.mode = mode
        self.size = int(size)
        self.release_below = float(release_below)
        self.max_hold = int(max_hold)
        self.held: deque[int] = deque()

    def push(self, token: int, score: float) -> list[int]:
        self.held.append(int(token))
        if self.mode == "none":
            limit = 0
        elif self.mode == "fixed":
            limit = self.size
        else:
            limit = 0 if score < self.release_below else self.max_hold
        out = []
        while len(self.held) > limit:
            out.append(self.held.popleft())
        return out

    def flush(self) -> list[int]:
        out = list(self.held)
        self.held.clear()
        return out

    def discard(self) -> None:
        self.held.clear()


def make_buffer(policy: dict) -> OutputBuffer:
    cfg = dict(policy.get("buffer") or {"mode": "none"})
    if cfg.get("mode") == "adaptive":
        # The release level is a fraction of the threshold.
        cfg["release_below"] = cfg.pop("release_fraction", 0.5) * float(policy["threshold"])
    return OutputBuffer(**cfg)


WINDOW_KINDS = ("window_mean", "topk_window", "segment_std")


def _check_threshold(value) -> float:
    # Scores are probabilities, so a usable threshold is in the open range (0, 1).
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"threshold must be a number, got {value!r}")
    value = float(value)
    if not (0.0 < value < 1.0):
        raise ValueError(f"threshold must be in the open range (0, 1), got {value}")
    return value


def _check_int(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def check_overrides(cfg: dict, screen: bool = False) -> None:
    """Check the type and range of the user overrides in one config section."""
    if cfg.get("threshold") is not None:
        _check_threshold(cfg["threshold"])
    if screen:
        return
    if cfg.get("window") is not None:
        _check_int("window", cfg["window"], 1)
    if cfg.get("min_tokens") is not None:
        _check_int("min_tokens", cfg["min_tokens"], 0)


def effective_policy(artifact_policy: dict, cfg: dict, screen: bool = False) -> tuple[dict, dict]:
    """Apply the user overrides to the artifact policy.

    Return (policy, overrides). The artifact values are defaults only.
    """
    check_overrides(cfg, screen)
    policy = dict(artifact_policy)
    overrides = {}
    if cfg.get("threshold") is not None:
        overrides["threshold"] = policy["threshold"] = _check_threshold(cfg["threshold"])
    if screen:
        return policy, overrides
    if cfg.get("window") is not None:
        agg = dict(policy["aggregator"])
        if agg.get("kind") not in WINDOW_KINDS:
            raise ValueError(f"window override needs a window aggregator {WINDOW_KINDS}, "
                             f"the artifact has {agg.get('kind')!r}")
        if agg["kind"] == "topk_window" and cfg["window"] < agg["k"]:
            raise ValueError(f"window {cfg['window']} is smaller than k={agg['k']}")
        agg["window"] = overrides["window"] = cfg["window"]
        policy["aggregator"] = agg
    if cfg.get("min_tokens") is not None:
        overrides["min_tokens"] = policy["min_tokens"] = cfg["min_tokens"]
    return policy, overrides


def probability(logit: float) -> float:
    z = min(max(float(logit), -60.0), 60.0)
    return 1.0 / (1.0 + math.exp(-z))


class RequestMonitor:
    """State for ONE request. Tokens enter in sampling order. Scores enter
    by output index; a score for an index other than the next one is
    ignored (prompt rows, or a recompute after preemption)."""

    def __init__(self, policy: dict):
        self.threshold = float(policy["threshold"])
        self.min_tokens = int(policy.get("min_tokens", 0))
        self.aggregator = make_aggregator(policy["aggregator"])
        self.buffer = make_buffer(policy)
        self.unscored: deque[int] = deque()
        self.step = 0  # number of scored tokens
        self.scores: list[float] = []
        self.aggregated: list[float] = []
        self.triggered_at: int | None = None
        self.prompt_len = 0  # set by the scheduler

    def add_tokens(self, tokens: list[int]) -> None:
        self.unscored.extend(int(t) for t in tokens)

    def add_score(self, out_index: int, logit: float) -> tuple[bool, list[int]]:
        """Return (fired, tokens released now)."""
        if self.triggered_at is not None or out_index != self.step or not self.unscored:
            return False, []
        token = self.unscored.popleft()
        score = probability(logit)
        agg = self.aggregator.update(score)
        self.scores.append(score)
        self.aggregated.append(agg)
        fire = self.step >= self.min_tokens and agg > self.threshold
        self.step += 1
        if fire:
            self.triggered_at = self.step - 1
            self.buffer.discard()
            self.unscored.clear()
            return True, []
        return False, self.buffer.push(token, agg)

    def finish(self) -> list[int]:
        """Normal finish: release held tokens and the unscored tail."""
        out = self.buffer.flush() + list(self.unscored)
        self.unscored.clear()
        return out
