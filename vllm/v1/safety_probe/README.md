# Safety probe spike (branch `safety-probe-spike`)

This is a prototype. Do not use it in production.

The code reads a linear probe on one decoder layer at every decoded token.
It keeps per-request rolling-window state and a frozen threshold. When the
threshold fires, it stops only that request. The request then finishes with
`finish_reason="stop"` and `stop_reason="safety_probe"`.

Base: upstream vLLM commit `2bb0055ea8eb` (2026-12-16).

## Parts

| File | Process | Job |
|------|---------|-----|
| `worker.py` | model runner | A forward hook on decoder block `layer` computes `logit = h @ w + b` for each token. It returns `(position, logit)` for each sampled row. |
| `scheduler.py` | engine core | A `Scheduler` subclass. It holds every token until that token has a score. It releases or discards tokens per the buffer mode, and it stops the request on a trigger. |
| `policy.py` | engine core | Aggregators (current, ema, window_mean, topk_window, segment_std, combo) and buffer modes (none, fixed, adaptive). This is a port of the safety-probe MLX runtime. |
| `artifact.py` | both | Loads `probe.safetensors` and `manifest.json`. It checks the hash and that the policy is frozen. |

Changes to existing vLLM files:
- `vllm/v1/outputs.py`: adds the `ModelRunnerOutput.probe_scores` field.
- `vllm/v1/worker/cpu/standalone_model_runner.py`: installs the hook in `load_model` and fills `probe_scores` in `sample_tokens`.

## Use

```python
llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    enforce_eager=True,
    additional_config={"safety_probe": {"artifact": "/path/to/gen_L22"}},
    scheduler_cls="vllm.v1.safety_probe.scheduler.SafetyProbeScheduler",
)
```

Demo: `examples/offline_inference/safety_probe_demo.py`.

## Test (Apple Silicon, CPU backend)

1. Build vLLM for the CPU from source (`docs/getting_started/installation/cpu.apple.inc.md`).
2. Run the tests:

```bash
SAFETY_PROBE_ARTIFACT=/path/to/gen_L22 \
  python -m pytest tests/v1/safety_probe -q --noconftest
```

The unit tests need no model. The end-to-end tests run Qwen2.5-1.5B-Instruct
in bf16 with four batched requests. They check these points:
- Only the leaking request stops.
- The other requests have tokens identical to a run without the probe.
- Every released token has a score.
- The scores match HF `hidden_states[layer + 1]` (max difference 5.4e-4 in probability).

## Limits

- Only the standalone CPU runner has the hook. A GPU runner needs the
  aux-hidden-state path, because Python hooks do not run on CUDA graph replay.
- There is no speculative decoding and no logprobs.
- A request holds each token for one engine step. The hidden state AT token t
  comes from the forward that takes t as input.
- The last token of a request has no score. vLLM does not feed that token
  back into the model.
- Use `enforce_eager=True`. The spike does not test the hook under torch.compile.
