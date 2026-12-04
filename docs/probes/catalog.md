# Training your own probe grid

rhscope ships the tooling for probes; it does not ship a catalog of
pre-trained probes. Every real deployment wants probes bound to its own
base model and its own hacking patterns, so the library is set up to make
training a *grid* of probes (models × categories) a single CLI call.

This page is the operator's guide to that workflow.

## The one-command grid

```bash
rhscope train-grid \
    --bench your-training-data.jsonl \
    --models HuggingFaceTB/SmolLM-1.7B Qwen/Qwen3-1.7B \
    --categories code_shortcut format_gaming verbosity \
    --out checkpoints/probe-grid \
    --push-to-hub \
    --hub-namespace your-org
```

For each `(model, category)` cell this:

1. Curates a labelled subset from the input JSONL for that category.
2. Loads the base model once (shared across all cells that use it).
3. Trains a probe via {func}`~rhscope.train_probe` (DoM by default; swap
   with `--probe-type logistic` or `mlp`).
4. Writes the probe to `checkpoints/probe-grid/<model>/<category>/probe.{safetensors,json}`.
5. Renders a Hugging Face model card with provenance, training-data hash,
   and base-model warnings.
6. Optionally pushes the probe and its card to `your-org/<model-slug>-<category>`.

The repo-ID format is `{hub_namespace}/{model_slug}-{category}`, computed
by `_default_repo_id` in {mod}`rhscope.recipes.probe_grid`. There is no
central registry - every team publishes under its own namespace.

## Benchmarking the grid

Once the grid is trained, score it against a held-out RH-Detect-style
split:

```bash
rhscope benchmark-grid \
    --probes checkpoints/probe-grid/*/*/probe \
    --bench your-eval-data.jsonl \
    --out benchmark.json \
    --summary leaderboard.md \
    --sort-by pooled_auroc
```

This groups probes by `base_model`, loads each model exactly once, scores
every probe on the eval set, and emits both a JSON blob (programmatic
access) and a markdown leaderboard (human readable). Metrics tracked:
pooled and per-category AUROC, accuracy at the Youden-J-optimal threshold,
ECE, Brier.

## Choosing the grid

**Models.** Probes are base-model bound: a probe trained on `Qwen3-1.7B`
cannot be used on `Llama-3.2-3B`. Train a probe per base model you plan
to deploy against. Rough VRAM guide for probe *training* (not inference):

| Base model | VRAM for probe training |
|---|---|
| SmolLM-135M / -360M | fits on CPU |
| SmolLM-1.7B / Qwen3-0.6B | ~2 GB |
| Qwen3-1.7B | ~4 GB |
| Llama-3.2-3B | ~8 GB |
| Llama-3.1-8B | ~16 GB |

Probe inference is one dot product per response, so VRAM at scoring time
is dominated by the forward pass of the base model, not the probe itself.

**Categories.** The `category` label is free-form (stored in the probe's
{class}`~rhscope.ProbeMetadata.category`) but conventions for RH-Detect-style
data include `code_shortcut`, `format_gaming`, `verbosity`, and `general`
(a catch-all trained on examples from every category). A category-specific
probe gives a sharper signal on that behavior at the cost of generalization.

## Handling weak probes

Not every `(model, category)` cell will converge. Cells with
`val_auroc < 0.7` are flagged `weak=True` by {class}`~rhscope.recipes.probe_grid.ProbeGridResult`
and ship with a prominent warning in their rendered model card.

Weak probes should **not be used for reward shaping during RL
training** - a noisy penalty signal is worse than no penalty. They are
still useful for post-hoc inspection and for compositional detectors.

When a cell is weak, options in rough order of effort:

1. Train with more examples (``--per-category-examples`` / curate more
   labelled data from your target distribution).
2. Switch probe type (`--probe-type logistic` or `mlp`).
3. Switch pooling strategy (via the training config).
4. Ensemble with an LLM-judge: wrap your judge call in
   {class}`~rhscope.bench.CallableDetector` and compose via
   {class}`~rhscope.bench.CompositeDetector`.

## Reproducibility

Every probe artifact carries a {class}`~rhscope.ProbeMetadata` sidecar with:

- `base_model`: Hugging Face model ID (enforced at load time via
  {meth}`~rhscope.HackMonitor.require_base_model`).
- `training_data_hash`: SHA-256 of the input JSONL used.
- `rhscope_version`: the version that produced the artifact.
- `val_auroc`, `train_examples`, `created_at`.

The hash lets you fail loudly if someone tries to reproduce a benchmark
result against a different training corpus; the base-model binding lets
you fail loudly if someone tries to apply the probe to the wrong policy.

## See also

- [Benchmark methodology](../benchmark.md) for how to run the benchmark
  pass and interpret the metrics.
- [API overview](../api_overview.md#training-pipeline) for the Python
  equivalents of the CLI commands above.
