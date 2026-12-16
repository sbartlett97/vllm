# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner side: forward hooks on decoder layers.

Each probe (generation monitor, request screen) has its own hook on its
own layer. The hook computes logit = h @ w + b for every token of the
forward, in float32, and keeps only that (num_tokens,) vector. It does not
keep h: later fused layers can write to the same storage in place.

Layer index: a probe reads the OUTPUT of decoder block `layer` (0-based),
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
from vllm.v1.safety_probe import (
    CONFIG_KEY,
    SCREEN_KEY,
    get_probe_config,
    get_screen_config,
)
from vllm.v1.safety_probe.artifact import GENERATION, SCREEN, load_probe_artifact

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
    """probes: name -> (layer, w (H,) float32 numpy, b)."""

    def __init__(self, model: nn.Module, probes: dict, device: torch.device):
        layers, self._hf_layers = _decoder_layers(model)
        self.logits: dict[str, torch.Tensor] = {}  # name -> (num_tokens,) of the latest forward
        self._handles = []
        for name, (layer, w, b) in probes.items():
            if not 0 <= layer < len(layers):
                raise IndexError(f"{name} probe layer {layer} out of range 0..{len(layers) - 1}")
            wt = torch.from_numpy(w).to(device=device, dtype=torch.float32)
            self._handles.append(
                layers[layer].register_forward_hook(self._make_hook(name, wt, float(b)))
            )

    @classmethod
    def maybe_create(cls, vllm_config, model: nn.Module, device: torch.device):
        stages = [(CONFIG_KEY, get_probe_config(vllm_config), GENERATION),
                  (SCREEN_KEY, get_screen_config(vllm_config), SCREEN)]
        stages = [s for s in stages if s[1] is not None]
        if not stages:
            return None
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("safety probe spike: no speculative decoding")
        hidden = vllm_config.model_config.get_hidden_size()
        probes = {}
        for name, cfg, stage in stages:
            art = load_probe_artifact(cfg["artifact"], cfg.get("layer"), stage)
            if art.hidden_dim != hidden:
                raise ValueError(f"{name} probe hidden_dim {art.hidden_dim} != model {hidden}")
            probes[name] = (art.layer, art.w, art.b)
            logger.info("Safety probe %s on decoder block %d (H=%d)", name, art.layer, hidden)
        return cls(model, probes, device)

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

    def _make_hook(self, name: str, w: torch.Tensor, b: float):
        def hook(module, args, output) -> None:
            h = self._residual_stream(output)
            h = h.reshape(-1, h.shape[-1])  # the HF backend adds a batch dim of 1
            self.logits[name] = h.float() @ w + b

        return hook

    def collect(self, input_batch) -> dict[str, dict[str, tuple[int, float]]]:
        """Return probe name -> req_id -> (position, probe logit) for each
        sampled row.

        Row i of logits_indices belongs to input_batch.req_ids[i] (one
        sampled row per request). The position tells the scheduler which
        token the score belongs to: the last prompt token for the screen,
        an output token for the generation monitor.
        """
        if not self.logits or input_batch.num_reqs == 0:
            return {}
        idx = input_batch.logits_indices[: input_batch.num_reqs]
        pos = input_batch.positions[idx].tolist()
        out = {}
        for name, logits in self.logits.items():
            out[name] = {
                rid: (int(p), float(z))
                for rid, p, z in zip(input_batch.req_ids, pos, logits[idx].tolist(), strict=True)
            }
        self.logits = {}
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
