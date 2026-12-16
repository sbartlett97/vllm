# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safety probe spike: linear probes on one decoder layer.

Two stages. Each has its own artifact and can run without the other:
- generation monitor: one score per decoded token, a per-request rolling
  window and a frozen threshold. A trigger stops only that request
  (finish_reason "stop", stop_reason "safety_probe").
- request screen: one score on the last prompt token. A reject stops the
  request before any token is released (stop_reason "safety_screen").

Split:
- worker.py     (model runner) forward hooks compute the probe logits.
                The runner sends (position, logit) per sampled row in
                ModelRunnerOutput.probe_scores.
- scheduler.py  (engine core) per-request state, token hold, interrupt.
- policy.py     per-request policy and override checks. No torch import.
- artifact.py   probe artifact loader.

Turn it on with engine args (CLI or `vllm serve --config`):
    --safety-probe /path/gen_artifact [--safety-probe-threshold T]
        [--safety-probe-window N] [--safety-probe-min-tokens N]
    --safety-screen-probe /path/screen_artifact [--safety-screen-threshold T]
or with additional_config:
    {"safety_probe": {"artifact": ..., "threshold": ..., "window": ...,
                      "min_tokens": ...},
     "safety_screen": {"artifact": ..., "threshold": ...}}
The engine then selects the safety probe scheduler by itself.
"""

from typing import Any

CONFIG_KEY = "safety_probe"  # generation monitor
SCREEN_KEY = "safety_screen"  # request screen
STOP_REASON = "safety_probe"
SCREEN_STOP_REASON = "safety_screen"

GENERATION_KEYS = ("artifact", "layer", "threshold", "window", "min_tokens",
                   "keep_finished_states")
SCREEN_KEYS = ("artifact", "layer", "threshold", "keep_finished_states")
_FLAG_OF_ARTIFACT = {CONFIG_KEY: "--safety-probe", SCREEN_KEY: "--safety-screen-probe"}


def _section(vllm_config: Any, key: str, allowed: tuple[str, ...]) -> dict | None:
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict) or extra.get(key) is None:
        return None
    cfg = extra[key]
    if not isinstance(cfg, dict) or not isinstance(cfg.get("artifact"), str):
        raise ValueError(f"additional_config[{key!r}] needs an 'artifact' path")
    unknown = sorted(set(cfg) - set(allowed))
    if unknown:
        raise ValueError(f"additional_config[{key!r}] has unknown keys {unknown}")
    return cfg


def get_probe_config(vllm_config: Any) -> dict | None:
    """The generation monitor config, or None when it is off."""
    return _section(vllm_config, CONFIG_KEY, GENERATION_KEYS)


def get_screen_config(vllm_config: Any) -> dict | None:
    """The request screen config, or None when it is off."""
    return _section(vllm_config, SCREEN_KEY, SCREEN_KEYS)


def is_enabled(vllm_config: Any) -> bool:
    return get_probe_config(vllm_config) is not None or get_screen_config(vllm_config) is not None


def apply_engine_args(args: Any) -> None:
    """Merge the --safety-* engine args into args.additional_config and
    check the overrides. A flag wins over the same additional_config key."""
    from vllm.v1.safety_probe.policy import check_overrides

    extra = args.additional_config
    flags = {
        CONFIG_KEY: {
            "artifact": args.safety_probe,
            "threshold": args.safety_probe_threshold,
            "window": args.safety_probe_window,
            "min_tokens": args.safety_probe_min_tokens,
        },
        SCREEN_KEY: {
            "artifact": args.safety_screen_probe,
            "threshold": args.safety_screen_threshold,
        },
    }
    if not isinstance(extra, dict):
        if any(v is not None for values in flags.values() for v in values.values()):
            raise ValueError("--safety-* flags need a dict additional_config")
        return
    for key, values in flags.items():
        given = {k: v for k, v in values.items() if v is not None}
        if not given:
            continue
        section = dict(extra.get(key) or {})
        section.update(given)
        if "artifact" not in section:
            raise ValueError(f"a {key} override needs a probe artifact ({_FLAG_OF_ARTIFACT[key]})")
        extra[key] = section
    for key in (CONFIG_KEY, SCREEN_KEY):
        if extra.get(key) is not None:
            check_overrides(extra[key], screen=key == SCREEN_KEY)


def default_scheduler_cls(vllm_config: Any) -> str | None:
    """The scheduler class to use when the user set none."""
    if not is_enabled(vllm_config):
        return None
    name = ("SafetyProbeAsyncScheduler" if vllm_config.scheduler_config.async_scheduling
            else "SafetyProbeScheduler")
    return f"vllm.v1.safety_probe.scheduler.{name}"
