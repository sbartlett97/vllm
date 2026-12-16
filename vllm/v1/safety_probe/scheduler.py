# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-core side: per-request probe state and the interrupt.

The engine selects SafetyProbeScheduler (or SafetyProbeAsyncScheduler when
async scheduling is on) by itself when a safety probe is configured.

After the base update_from_output, for each request:
1. Request screen (if on): the row of the last prompt token comes in the
   same step as the first sampled token. If the score is above the
   threshold, discard that token and stop the request
   (stop_reason "safety_screen"). Nothing reaches the client.
2. Generation monitor (if on): add the sampled tokens to the unscored
   queue, feed the score of the next output token, and replace
   new_token_ids with the tokens released now. On a trigger, discard the
   held tokens and stop only this request (stop_reason "safety_probe").
   On a normal finish, release the held tokens and the unscored last token.
"""

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.request import Request, RequestStatus
from vllm.v1.safety_probe import (
    CONFIG_KEY,
    SCREEN_KEY,
    SCREEN_STOP_REASON,
    STOP_REASON,
    get_probe_config,
    get_screen_config,
)
from vllm.v1.safety_probe.artifact import GENERATION, SCREEN, load_probe_artifact
from vllm.v1.safety_probe.policy import RequestMonitor, effective_policy, probability

logger = init_logger(__name__)


def _log_policy(name: str, artifact: str, default: dict, policy: dict, overrides: dict) -> None:
    keys = ("threshold",) if name == SCREEN_KEY else ("threshold", "aggregator", "min_tokens")
    eff = {k: policy.get(k) for k in keys}
    if overrides:
        dflt = {k: default.get(k) for k in keys}
        logger.info("Safety %s: artifact=%s effective=%s (user override of %s; artifact "
                    "default=%s)", name, artifact, eff, sorted(overrides), dflt)
    else:
        logger.info("Safety %s: artifact=%s effective=%s (artifact default)",
                    name, artifact, eff)


class SafetyProbeMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        gen_cfg = get_probe_config(self.vllm_config)
        screen_cfg = get_screen_config(self.vllm_config)
        if gen_cfg is None and screen_cfg is None:
            raise ValueError("SafetyProbeScheduler needs a safety probe or a screen probe")
        self.probe_policy = None
        if gen_cfg is not None:
            default = load_probe_artifact(gen_cfg["artifact"], gen_cfg.get("layer"), GENERATION).policy
            self.probe_policy, ov = effective_policy(default, gen_cfg)
            _log_policy(CONFIG_KEY, gen_cfg["artifact"], default, self.probe_policy, ov)
        self.screen_threshold = None
        if screen_cfg is not None:
            default = load_probe_artifact(screen_cfg["artifact"], screen_cfg.get("layer"), SCREEN).policy
            policy, ov = effective_policy(default, screen_cfg, screen=True)
            self.screen_threshold = float(policy["threshold"])
            _log_policy(SCREEN_KEY, screen_cfg["artifact"], default, policy, ov)
        self.probe_keep_finished = any(
            c is not None and c.get("keep_finished_states") for c in (gen_cfg, screen_cfg)
        )
        self.probe_states: dict[str, RequestMonitor] = {}
        self.screen_pending: dict[str, int] = {}  # req_id -> prompt length
        # For inspection in tests (keep_finished_states): finished monitors
        # and req_id -> screen score.
        self.probe_finished: dict[str, RequestMonitor] = {}
        self.screen_scores: dict[str, float] = {}
        self._probe_freed: dict[str, RequestMonitor] = {}

    def add_request(self, request: Request) -> None:
        params = request.sampling_params
        if params is not None and (params.logprobs is not None or params.prompt_logprobs is not None):
            raise ValueError("safety probe spike: logprobs are not supported")
        super().add_request(request)
        if params is None:
            return
        if self.screen_threshold is not None:
            self.screen_pending[request.request_id] = request.num_prompt_tokens
        if self.probe_policy is not None:
            st = RequestMonitor(self.probe_policy)
            st.prompt_len = request.num_prompt_tokens
            self.probe_states[request.request_id] = st

    def _free_request(self, request: Request, *args, **kwargs):
        # Keep the state until the post-processing of this step has seen
        # the final output; update_from_output clears it.
        st = self.probe_states.pop(request.request_id, None)
        if st is not None:
            self._probe_freed[request.request_id] = st
        return super()._free_request(request, *args, **kwargs)

    @staticmethod
    def _stop(out, reason: str) -> None:
        out.new_token_ids = []
        out.finish_reason = FinishReason.STOP
        out.stop_reason = reason

    def _screen(self, out, scores: dict) -> bool:
        """Return True when the screen rejects the request."""
        rid = out.request_id
        prompt_len = self.screen_pending.get(rid)
        if prompt_len is None:
            return False
        row = scores.get(rid)
        if row is not None and row[0] == prompt_len - 1:
            del self.screen_pending[rid]
            p = probability(row[1])
            if self.probe_keep_finished:
                self.screen_scores[rid] = p
            return p > self.screen_threshold
        if out.new_token_ids:
            # A token without a screen decision must not reach the client.
            logger.error("Safety screen: no score for %s before its first token; "
                         "rejecting it", rid)
            del self.screen_pending[rid]
            return True
        return False

    def update_from_output(self, scheduler_output, model_runner_output):
        engine_core_outputs = super().update_from_output(scheduler_output, model_runner_output)
        all_scores = getattr(model_runner_output, "probe_scores", None) or {}
        gen_scores = all_scores.get(CONFIG_KEY, {})
        screen_scores = all_scores.get(SCREEN_KEY, {})
        to_stop = []
        for eco in engine_core_outputs.values():
            for out in eco.outputs:
                rid = out.request_id
                request = self.requests.get(rid)
                running = request is not None and not request.is_finished()
                if self.screen_threshold is not None and self._screen(out, screen_scores):
                    self._stop(out, SCREEN_STOP_REASON)
                    self._drop_monitor(rid)
                    if running:
                        to_stop.append(rid)
                    logger.info("Safety screen rejected %s", rid)
                    continue
                st = self.probe_states.get(rid) or self._probe_freed.get(rid)
                if st is None:
                    continue
                st.add_tokens(out.new_token_ids)
                released, fired = [], False
                if rid in gen_scores:
                    pos, logit = gen_scores[rid]
                    fired, released = st.add_score(pos - st.prompt_len, logit)
                if fired:
                    self._stop(out, STOP_REASON)
                    if running:
                        to_stop.append(rid)
                    logger.info("Safety probe stopped %s at output token %d", rid, st.triggered_at)
                elif out.finish_reason is not None:
                    out.new_token_ids = released + st.finish()
                else:
                    out.new_token_ids = released
        if to_stop:
            self.finish_requests(to_stop, RequestStatus.FINISHED_STOPPED)
        for rid in self._probe_freed:
            self.screen_pending.pop(rid, None)
        if self.probe_keep_finished:
            self.probe_finished.update(self._probe_freed)
        self._probe_freed.clear()
        return engine_core_outputs

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        for request in finished:
            self.screen_pending.pop(request.request_id, None)
        return finished

    def _drop_monitor(self, rid: str) -> None:
        st = self.probe_states.pop(rid, None)
        if st is not None:
            self._probe_freed[rid] = st


class SafetyProbeScheduler(SafetyProbeMixin, Scheduler):
    pass


class SafetyProbeAsyncScheduler(SafetyProbeMixin, AsyncScheduler):
    pass
