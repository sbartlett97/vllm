# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safety probe spike: a linear probe on one decoder layer, read at every
decoded token, with a per-request rolling window, a frozen threshold, and
an interrupt of only the affected request.

Split:
- worker.py     (model runner process) a forward hook on one decoder layer
                computes the probe logit for every token of the forward.
                The runner sends one (position, logit) per sampled row in
                ModelRunnerOutput.probe_scores.
- scheduler.py  (engine core process) a Scheduler subclass keeps per-request
                state (aggregator, output buffer), holds tokens until they
                are scored, and stops a request when the threshold fires.
- policy.py     the per-request policy. No torch import.
- artifact.py   probe artifact loader (probe.safetensors + manifest.json).

Turn it on with:
    additional_config={"safety_probe": {"artifact": "/path/to/artifact"}}
    scheduler_cls="vllm.v1.safety_probe.scheduler.SafetyProbeScheduler"
"""

from typing import Any

CONFIG_KEY = "safety_probe"
STOP_REASON = "safety_probe"


def get_probe_config(vllm_config: Any) -> dict | None:
    """Return the safety probe config dict, or None when it is off."""
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict):
        return None
    cfg = extra.get(CONFIG_KEY)
    if cfg is None:
        return None
    if not isinstance(cfg, dict) or "artifact" not in cfg:
        raise ValueError(f"additional_config[{CONFIG_KEY!r}] needs an 'artifact' path")
    return cfg
