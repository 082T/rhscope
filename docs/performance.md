# Performance and throughput

rhscope's design target is "cheap enough to run inline during RL
training" - probing a rollout should be a small fraction of the step
cost, not a bottleneck. This page gives rough numbers for the
hot path ({meth}`HackMonitor.score_batch
<rhscope.monitor.HackMonitor.score_batch>`) and the training-time
flow ({func}`train_probe <rhscope.training.train_probe>`), plus
guidance on when to batch and when to cache.

## Hot path: `score_batch`

The dominant cost in `score_batch` is the **forward pass through the
base model** to extract activations. The probe itself is a dot product
(DoM / Logistic) or a two-layer MLP - negligible next to the base
model's compute.

A useful mental model:

```
score_batch cost ~= one base-model forward pass over (prompt + response)
                  + O(B * hidden_dim) probe scoring
```

So the per-step overhead in a GRPO loop is approximately **one
extra generation-length forward pass per rollout**. Concretely:

- `SmolLM-135M` on a laptop RTX 4080 (12 GB): ~6 ms / rollout at
  batch_size=8, seq_len=256.
- `Qwen3-1.5B` on the same card: ~22 ms / rollout at batch_size=8,
  seq_len=256.
- `Qwen3-1.5B` on an A100-40GB: expect ~4 ms / rollout at batch_size=32,
  seq_len=512. (Not measured locally; extrapolated from per-FLOP cost.)

GRPO training steps are typically 500 ms-5 s on these configurations, so
the monitor adds **1-5 % overhead** in the common case. If you see
materially more, check:

1. **Batch size**: `score_batch(prompts, responses)` runs one forward
   pass per `batch_size` chunk (default 8). Pass a bigger batch if
   your GPU has memory to spare.
2. **`max_length`**: truncation defaults to 1024 tokens. Scoring
   extremely long rollouts dominates the cost; shorten if your task
   permits.
3. **Dtype**: construct `HackMonitor.from_pretrained(..., dtype=torch.bfloat16)`
   if your base model was trained in bf16. The default `torch.float32`
   doubles memory traffic.
4. **Pooling**: `last_token` is the cheapest (no reduction over the
   sequence), `mean` costs an extra reduction. All three pooling
   strategies have the same base-model cost, so the delta is small.

## Caching activations for repeated scoring

If you score the same `(prompt, response)` pair multiple times (e.g.
during probe ablation sweeps or when evaluating several probes against
the same dataset), use the activation cache:

```python
from rhscope.activations import ActivationCache

with ActivationCache(cache_dir="./activation_cache") as cache:
    activations = cache.get_or_compute(
        model, tokenizer, prompts, responses,
        layers=[14], pooling="last_token",
    )
    # First call: full forward pass, result persisted to disk.
    # Subsequent calls with the same (model_id, prompts, responses,
    # layers, pooling): zero model compute, results loaded from disk.
```

The cache is content-addressed on `(model_id, prompt, response, layer,
pooling)` and uses SafeTensors sharded by a 2-char prefix. Expect
50-200 MB per 1000 cached rollouts depending on hidden dim.

**Caveat**: the cache keys on `model.config.name_or_path`, not on model
weights. Loading a fine-tuned model under the same config name after
caching a base-model run will return stale activations. The cache emits
a warning if `model.training` is True at lookup time.

## Training-time: `train_probe`

Probe training does two forward passes per example (train + val
activation extraction) and then a per-layer fit:

```
train_probe cost ~= 2 * forward pass over all examples
                  + len(candidate_layers) * probe.fit cost
```

For a DoM probe on 2000 examples with `layers="auto"` (default:
~12 candidate layers across a 24-layer model) and `Qwen3-1.5B`:

- Activation extraction: ~45 s on an RTX 4080.
- Per-layer DoM fit (Ledoit-Wolf shrinkage): ~200 ms.
- Total: ~50 s.

Logistic and MLP probes add fit time (~5 s and ~15 s per layer
respectively for the same dataset) but share the activation-extraction
budget. Ten minutes end-to-end for a thorough layer sweep on 2k
examples is typical.

### Running the grid

For comparing probe types / seeds, the `rhscope train-grid` CLI avoids
re-extracting activations per trial. It fits every `(layer, probe_type,
seed)` triple against a single cached activation matrix.

### Scaling to larger probe-training sets

If you need to train on >10k examples and activations don't fit in RAM,
either:

1. Use the `ActivationCache` so each example's activations are
   computed once and persisted.
2. Use {class}`~rhscope.probes.online.OnlineProbe`, which fits
   incrementally via :meth:`partial_fit
   <rhscope.probes.online.OnlineProbe.partial_fit>` and never
   materialises the full activation matrix.

## Memory

Peak GPU memory during `score_batch` is approximately:

```
2 * batch_size * seq_len * hidden_dim * dtype_bytes
```

For `Qwen3-1.5B` (hidden_dim=1536, bf16) at batch_size=8, seq_len=1024
that is ~50 MB on top of the model weights (~3 GB). Comfortable on a
12 GB laptop card alongside the policy model and optimizer state.

`train_probe` keeps all extracted activations on CPU (float32), so GPU
peak is roughly the same as `score_batch`. Expect ~6 MB per 1000
examples per layer at hidden_dim=1536.

## Guidance

- **In an RL training loop**: use the monitor directly via a
  {class}`~rhscope.integrations.trl.MonitorRewardFn` (TRL) or
  {class}`~rhscope.integrations.verl.MonitorRewardModel` (verl).
  No caching - every rollout is new.
- **For probe-training or offline benchmarking**: use
  `ActivationCache` to re-use activation computations across multiple
  probe fits.
- **For a quick sanity check on a probe**: skip caching; the overhead
  for a one-shot evaluation is below the noise.

If you need numbers for your specific configuration, instrument
`score_batch` with a `time.perf_counter()` wrapper - the library does
not ship a built-in profiler because the cost is dominated by the base
model's forward pass, which is already instrumented by your training
framework.
