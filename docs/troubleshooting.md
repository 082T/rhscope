# Troubleshooting

Common failure modes and how to diagnose them. If you hit something not
listed here, open an issue - better to grow this page than to let
users stumble.

## `require_base_model` raises

```
RuntimeError: probe was trained on 'Qwen/Qwen3-1.5B' but got 'meta-llama/Llama-3.2-3B'
```

**What it means.** Probes are bound to a single base model via
`probe.metadata.base_model`. Scoring a different model against the same
probe returns noise, not signal. The check is deliberately loud so this
fails at load time rather than silently producing garbage in production.

**Fixes.**
- Train / load the probe that matches your base model.
- If you are intentionally experimenting cross-model, pass
  `monitor.require_base_model(..., strict=False)` and expect the output
  to be meaningless.

## Probe `val_auroc` is below 0.7

The probe did not converge well against this training data.

**Fixes, in order of effort.**
1. More examples. Probes typically want a few hundred per class; well
   under that is where `val_auroc < 0.7` lives.
2. Different probe type. If `--probe-type dom` is weak, try
   `--probe-type logistic` or `--probe-type mlp`.
3. Different pooling. `last_token` is the default; `mean` sometimes
   wins on multi-line responses.
4. Fall back to an LLM-judge detector via
   `rhscope.bench.CallableDetector` and ensemble it with the weak probe
   through `CompositeDetector`.

See [`docs/probes/catalog.md`](probes/catalog.md#handling-weak-probes)
for the full checklist.

## `GRPOConfig got an unexpected keyword argument` from `run-recipe`

TRL made a breaking change and dropped (or renamed) a kwarg that
`_build_grpo_config` forwards. We ship a drift-guard test
(`TestBuildGRPOConfig`) in CI with the `--extra trl` extras, so if this
happens it means upstream moved between CI's TRL version and yours.

**Fixes.**
- Pin TRL to a known-good range in your own environment.
- Open an issue with the exact TRL version from
  `python -c "import trl; print(trl.__version__)"` and the kwarg name
  from the traceback.

## `rhscope run-recipe` crashes with `Your setup doesn't support bf16/gpu`

TRL's `GRPOConfig` defaults to `bf16=True` and the preflight validator
refuses to construct on a CPU-only host.

**Fixes.**
- Run the recipe on a bf16-capable GPU.
- Or construct the config in Python with `bf16=False, use_cpu=True` and
  pass it to `trl.GRPOTrainer` directly.

## Docker backend is unavailable but the subprocess backend is "not a security boundary"

The subprocess backend runs model-generated Python with a timeout and
(on POSIX) `resource.setrlimit` memory + CPU caps. That protects against
runaway allocations and infinite loops, not against anything a determined
attacker could do.

**Fixes.**
- For untrusted model output, use `backend="docker"` after checking
  `rhscope.sandbox.is_docker_available()`.
- Install Docker Desktop (Windows / macOS) or `apt install docker.io`
  plus `systemctl start docker` (Linux). The container runs as
  `--user 65534:65534` with `--network=none --read-only --cap-drop=ALL
  --security-opt=no-new-privileges --pids-limit=128` by default; see
  [`docs/limitations.md`](limitations.md#code-execution-sandbox) for the
  full flag set.

## `HackMonitor.from_pretrained` silently downloads several GB

When `model=None`, `from_pretrained` loads the base model named in the
probe's metadata. For a 7B+ base this is a multi-GB download into the
Hugging Face cache.

**Fixes.**
- Pre-load the model yourself and pass it explicitly:
  `HackMonitor.from_pretrained(repo_id, model=preloaded_model,
  tokenizer=preloaded_tokenizer)`.
- Set `HF_HOME` so the cache lives on a disk with capacity.
- Use `HackMonitor.from_probe(probe, model=model, tokenizer=tokenizer)`
  if you already have both objects in memory.

## `EvasionDetector` says `reforming` after one eval step

The verdict is computed from the latest drift report by default. With
one point, random noise can produce either verdict.

**Fix.** Construct with `min_history_for_strong_verdict=3` (or higher).
Below that threshold the `obfuscating` and `reforming` labels fall
back to `undecided`, which is the honest signal for "not enough data
yet."

## `TypeError: score_dpo_pairs requires a probe-backed HackMonitor`

You passed a `HackMonitor` wrapping a `CompositeDetector` or
`CallableDetector`. The DPO integration extracts activations once and
scores both completions against the underlying probe - judges and
composites can't be short-circuited that way.

**Fix.** Either build a probe-backed monitor for DPO scoring, or score
the preference pairs manually with
`monitor.score_batch(prompts, chosen)` and
`monitor.score_batch(prompts, rejected)`.

## `huggingface_hub` push fails with a 401

Your HF token is missing, expired, or lacks write access to the target
namespace.

**Fixes.**
- `huggingface-cli login` and retry.
- Or set `HF_TOKEN` to a token with write access to the org you are
  pushing under.
- Check that the token's org access matches the namespace you passed
  (`push_probe_to_hub(stem, "my-org/my-probe")` needs a token that can
  write to `my-org`).

## MBPP download fails with a dataset gated / 404 error

`load_mbpp_tasks` defaults to `google-research-datasets/mbpp` which
occasionally moves. If the default handle 404s, pass an alternative
via `dataset_id="other-org/mbpp"`.
