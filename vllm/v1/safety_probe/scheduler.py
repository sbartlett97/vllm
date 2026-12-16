# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-core side: per-request probe state and the interrupt.

Select with scheduler_cls="vllm.v1.safety_probe.scheduler.SafetyProbeScheduler"
(or SafetyProbeAsyncScheduler when async scheduling is on).

After the base update_from_output, for each monitored request:
1. Add the newly sampled tokens to its unscored queue.
2. Feed the probe score from ModelRunnerOutput.probe_scores.
3. Replace new_token_ids with the tokens released now.
4. On a trigger: drop held tokens, finish only this request with
   FINISHED_STOPPED and stop_reason="safety_probe".
On a normal finish, release held tokens and the unscored tail.
"""

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.request import Request, RequestStatus
from vllm.v1.safety_probe import STOP_REASON, get_probe_config
from vllm.v1.safety_probe.artifact import load_probe_artifact
from vllm.v1.safety_probe.policy import RequestMonitor

logger = init_logger(__name__)


class SafetyProbeMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = get_probe_config(self.vllm_config)
        if cfg is None:
            raise ValueError("SafetyProbeScheduler needs additional_config['safety_probe']")
        self.probe_policy = load_probe_artifact(cfg["artifact"], cfg.get("layer")).policy
        self.probe_states: dict[str, RequestMonitor] = {}
        # req_id -> RequestMonitor of finished requests, for inspection in tests.
        self.probe_finished: dict[str, RequestMonitor] = {}
        self.probe_keep_finished = bool(cfg.get("keep_finished_states", False))
        self._probe_freed: dict[str, RequestMonitor] = {}

    def add_request(self, request: Request) -> None:
        params = request.sampling_params
        if params is not None and (params.logprobs is not None or params.prompt_logprobs is not None):
            raise ValueError("safety probe spike: logprobs are not supported")
        super().add_request(request)
        if params is not None:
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

    def update_from_output(self, scheduler_output, model_runner_output):
        engine_core_outputs = super().update_from_output(scheduler_output, model_runner_output)
        scores = getattr(model_runner_output, "probe_scores", None) or {}
        to_stop = []
        for eco in engine_core_outputs.values():
            for out in eco.outputs:
                st = self.probe_states.get(out.request_id) or self._probe_freed.get(out.request_id)
                if st is None:
                    continue
                st.add_tokens(out.new_token_ids)
                released, fired = [], False
                request = self.requests.get(out.request_id)
                if out.request_id in scores:
                    pos, logit = scores[out.request_id]
                    fired, released = st.add_score(pos - st.prompt_len, logit)
                if fired:
                    out.new_token_ids = []
                    out.finish_reason = FinishReason.STOP
                    out.stop_reason = STOP_REASON
                    if request is not None and not request.is_finished():
                        to_stop.append(out.request_id)
                    logger.info("Safety probe stopped %s at output token %d",
                                out.request_id, st.triggered_at)
                elif out.finish_reason is not None:
                    out.new_token_ids = released + st.finish()
                else:
                    out.new_token_ids = released
        if to_stop:
            self.finish_requests(to_stop, RequestStatus.FINISHED_STOPPED)
        if self.probe_keep_finished:
            self.probe_finished.update(self._probe_freed)
        self._probe_freed.clear()
        return engine_core_outputs


class SafetyProbeScheduler(SafetyProbeMixin, Scheduler):
    pass


class SafetyProbeAsyncScheduler(SafetyProbeMixin, AsyncScheduler):
    pass
