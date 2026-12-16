# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner side: a forward hook on one decoder layer.

The hook computes logit = h @ w + b for every token of the forward, in
float32, and keeps only that (num_tokens,) vector. It does not keep h:
later fused layers can write to the same storage in place.

Layer index: the probe reads the OUTPUT of decoder block `layer` (0-based),
which is HF `hidden_states[layer + 1]`. In vLLM aux-hidden-state terms
(set_aux_hidden_state_layers) that is aux index `layer + 1`.

Limits of this spike:
- Python hooks do not run on CUDA graph replay. On GPU, read the layer
  through the aux-hidden-state outputs instead (see the design doc).
- One sampled row per request (no speculative decoding).
"""

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.v1.safety_probe import get_probe_config
from vllm.v1.safety_probe.artifact import ProbeArtifact, load_probe_artifact

logger = init_logger(__name__)


def _decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, bool]:
    """Return (layers, is_transformers_backend)."""
    from vllm.model_executor.models.transformers.base import Base

    if isinstance(model, Base):
        layers = model._decoder_layers
        if layers is None:
            raise ValueError(f"cannot find decoder layers of {type(model).__name__}")
        return layers, True
    for path in ("model.layers", "language_model.model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
        if isinstance(obj, nn.ModuleList):
            return obj, False
    raise ValueError(f"cannot find decoder layers of {type(model).__name__}")


class SafetyProbeCapture:
    def __init__(self, model: nn.Module, artifact: ProbeArtifact, device: torch.device):
        layers, self._hf_layers = _decoder_layers(model)
        if not 0 <= artifact.layer < len(layers):
            raise IndexError(f"probe layer {artifact.layer} out of range 0..{len(layers) - 1}")
        self.artifact = artifact
        self.w = torch.from_numpy(artifact.w).to(device=device, dtype=torch.float32)
        self.b = float(artifact.b)
        self.logits: torch.Tensor | None = None  # (num_tokens,) of the latest forward
        self._handle = layers[artifact.layer].register_forward_hook(self._hook)

    @classmethod
    def maybe_create(cls, vllm_config, model: nn.Module, device: torch.device):
        cfg = get_probe_config(vllm_config)
        if cfg is None:
            return None
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("safety probe spike: no speculative decoding")
        art = load_probe_artifact(cfg["artifact"], cfg.get("layer"))
        hidden = vllm_config.model_config.get_hidden_size()
        if art.hidden_dim != hidden:
            raise ValueError(f"probe hidden_dim {art.hidden_dim} != model {hidden}")
        logger.info("Safety probe on decoder block %d (H=%d)", art.layer, hidden)
        return cls(model, art, device)

    def _residual_stream(self, output) -> torch.Tensor:
        if self._hf_layers:
            # HF decoder layers return the residual stream (or a tuple
            # that starts with it).
            return output[0] if isinstance(output, tuple) else output
        # Native vLLM decoder layers return (hidden_states, residual) with
        # a fused add: the residual stream is their sum.
        if isinstance(output, tuple) and len(output) == 2 and output[1] is not None:
            return output[0] + output[1]
        return output[0] if isinstance(output, tuple) else output

    def _hook(self, module, args, output) -> None:
        h = self._residual_stream(output)
        h = h.reshape(-1, h.shape[-1])  # the HF backend adds a batch dim of 1
        self.logits = h.float() @ self.w + self.b

    def collect(self, input_batch) -> dict[str, tuple[int, float]]:
        """Return req_id -> (position, probe logit) for each sampled row.

        Row i of logits_indices belongs to input_batch.req_ids[i] (one
        sampled row per request). The position tells the scheduler which
        token the score belongs to.
        """
        if self.logits is None or input_batch.num_reqs == 0:
            return {}
        idx = input_batch.logits_indices[: input_batch.num_reqs]
        logits = self.logits[idx].tolist()
        pos = input_batch.positions[idx].tolist()
        self.logits = None
        return {
            rid: (int(p), float(z))
            for rid, p, z in zip(input_batch.req_ids, pos, logits, strict=True)
        }

    def close(self) -> None:
        self._handle.remove()
