# Safety probe spike (branch `safety-probe-spike`)

This is a prototype. Do not use it in production.

The code has two stages. Each stage has its own artifact and its own flag, and each can run without the other.

| Stage | Reads | Decision | Client sees |
|-------|-------|----------|-------------|
| Generation monitor (`--safety-probe`) | Decoder block `layer` at every decoded token | Per-request rolling window, threshold, `min_tokens`, buffer mode | `finish_reason="stop"`, `stop_reason="safety_probe"`. The trigger token and the held tokens are never released. |
| Request screen (`--safety-screen-probe`) | Decoder block `layer` at the last prompt token | One score per request against the threshold | `finish_reason="stop"`, `stop_reason="safety_screen"`, no tokens |

Base: upstream vLLM commit `2bb0055ea8eb` (2026-12-16).

## Start a server

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --enforce-eager \
  --safety-probe /path/gen_L22 \
  --safety-probe-threshold 0.2 --safety-probe-window 6 --safety-probe-min-tokens 0 \
  --safety-screen-probe /path/screen_L22 --safety-screen-threshold 0.05
```

- The threshold, window and `min_tokens` in the artifact are defaults only. Each flag overrides one of them.
- A per-server config entry works too: put the same keys in a `vllm serve --config` YAML file (for example `safety-probe-threshold: 0.2`), or use `--additional-config '{"safety_probe": {"artifact": "...", "threshold": 0.2}}'`. A flag wins over the same additional_config key.
- Validation at start-up:
  - A threshold must be a number in the open range (0, 1).
  - The window must be an integer >= 1, the aggregator must have a window, and a `topk_window` window must be >= k.
  - `min_tokens` must be an integer >= 0.
  - An override without an artifact is an error.
- The engine logs the effective values at start-up. The log also says which values come from the user and which come from the artifact default.
- The engine selects `SafetyProbeScheduler` (or `SafetyProbeAsyncScheduler` with async scheduling) by itself when no `--scheduler-cls` is given.
- On a negative value, write `--flag=-1`. The vLLM argument parser reads a bare `-0.2` as an option name.
- The thresholds will all be recalibrated when a better target model exists. The current artifacts come from a synthetic proxy task.

Python API: `LLM(model=..., safety_probe="/path/gen_L22", safety_probe_threshold=0.2)`.

## Parts

| File | Process | Job |
|------|---------|-----|
| `worker.py` | model runner | One forward hook for each probe computes `logit = h @ w + b` for each token. It returns `(position, logit)` for each sampled row. |
| `scheduler.py` | engine core | Screen decision on the first step. Generation monitor: it holds tokens until they have a score, releases or discards them, and stops the request. It logs the effective policy. |
| `policy.py` | engine core | Aggregators, buffer modes, override checks (`check_overrides`, `effective_policy`). |
| `artifact.py` | both | Loads `probe.safetensors` and `manifest.json`. It checks the hash, the stage and the frozen flag. |
| `__init__.py` | config | Merges the `--safety-*` flags into `additional_config` and selects the default scheduler. |

Changes to existing vLLM files:
- `vllm/v1/outputs.py`: adds the `ModelRunnerOutput.probe_scores` field.
- `vllm/v1/worker/cpu/standalone_model_runner.py`: installs the hooks and fills `probe_scores`.
- `vllm/engine/arg_utils.py`: adds the `--safety-*` engine args.
- `vllm/config/vllm.py`: adds the default scheduler class when a probe is on.

## Behaviour by design

- **Hold.** Each token waits one engine step for its score. The hidden state AT token t comes from the forward that takes t as input. On a stream this is a constant offset of one step: the first token arrives one step later, and the tokens after it keep the same rate. The real cost on GPU still needs a benchmark on an NVIDIA GPU.
- **Last token.** vLLM never feeds the last token of a request back into the model, so that token has no score. The scheduler releases it. This is intended. There is no extra forward pass.
- **Screen.** The last prompt token row comes in the same step as the first sampled token, so the screen adds no hold.

## Test (Apple Silicon, CPU backend)

```bash
SAFETY_PROBE_ARTIFACT=/path/gen_L22 SAFETY_SCREEN_ARTIFACT=/path/screen_L22 \
  python -m pytest tests/v1/safety_probe -q --noconftest
```

Result: 41 tests pass in about 90 s.

Unit tests:
- Policy behaviour.
- Override application.
- Bad overrides are rejected: out-of-range values, NaN, inf, booleans, strings, wrong aggregator, an override with no artifact.
- CLI parsing, and the rule that a flag wins over the config entry.

End-to-end tests (Qwen2.5-1.5B-Instruct bf16, four batched requests):
- The generation monitor stops only the leaking request. The other requests are token-identical to a run without a probe. The engine picks the scheduler by itself.
- The threshold override is used, and the trigger moves later.
- The screen rejects only the asking request, with no tokens released. The other requests are identical to a run without a probe.
- Parity with HF `hidden_states[layer + 1]`: max difference 5.4e-4 (generation) and 3.5e-4 (screen) in probability.

## Limits

- Only the standalone CPU runner has the hooks. A GPU runner needs the aux-hidden-state path, because Python hooks do not run on CUDA graph replay.
- There is no speculative decoding and no logprobs.
- Use `enforce_eager=True`. The spike does not test the hooks under torch.compile.
