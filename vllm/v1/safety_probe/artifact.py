# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a safety-probe artifact: probe.safetensors + manifest.json.

Weights: weight (H,), bias (1,), mean (H,), std (H,).
Probe: p = sigmoid(((x - mean) / std) @ weight + bias). We fold the
normalisation into one vector w and one scalar b: logit = x @ w + b.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

MANIFEST_FILE = "manifest.json"
WEIGHTS_FILE = "probe.safetensors"


@dataclass(frozen=True)
class ProbeArtifact:
    w: np.ndarray  # (H,) float32, normalisation folded in
    b: float
    layer: int  # 0-based decoder block; the probe reads the OUTPUT of this block
    hidden_dim: int
    policy: dict  # policy from the manifest (defaults; the user can override)
    model_id: str


GENERATION = "generation_monitor"
SCREEN = "request_screen"


def load_probe_artifact(
    path: str | Path, layer: int | None = None, stage: str = GENERATION
) -> ProbeArtifact:
    p = Path(path)
    manifest = json.loads((p / MANIFEST_FILE).read_text())
    wpath = p / manifest.get("weights_file", WEIGHTS_FILE)
    if "weights_sha256" in manifest:
        digest = hashlib.sha256(wpath.read_bytes()).hexdigest()
        if digest != manifest["weights_sha256"]:
            raise ValueError("probe weights hash does not match the manifest")
    policy = manifest.get("policy") or {}
    if policy.get("stage") != stage:
        raise ValueError(f"expected a {stage} artifact, got {policy.get('stage')!r} at {p}")
    if policy.get("frozen") is not True:
        raise ValueError("the probe policy must be frozen")
    t = load_file(str(wpath))
    weight = t["weight"].astype(np.float64).reshape(-1)
    mean = t["mean"].astype(np.float64).reshape(-1)
    std = t["std"].astype(np.float64).reshape(-1)
    bias = float(t["bias"].reshape(-1)[0])
    if weight.shape[0] != manifest["hidden_dim"]:
        raise ValueError("hidden_dim in manifest does not match the weights")
    art_layer = int(manifest["layer"])
    if layer is not None and int(layer) != art_layer:
        raise ValueError(f"layer {layer} != artifact layer {art_layer}")
    w = (weight / std).astype(np.float32)
    b = float(bias - (mean / std) @ weight)
    return ProbeArtifact(
        w=w,
        b=b,
        layer=art_layer,
        hidden_dim=int(manifest["hidden_dim"]),
        policy=policy,
        model_id=str(manifest.get("model_id", "")),
    )
