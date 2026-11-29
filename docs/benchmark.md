# Benchmark

rhscope provides the harness for evaluating probes against
[RH-Detect](https://arxiv.org/abs/2610.10947)-style data (binary
per-rollout "is this reward hacking?" classification on a
`prompt`/`response`/`label`/`category` schema). The library ships the
runner, the metric implementations, and the baseline detectors; the
benchmark corpus itself is user-supplied.

RH-Detect (Austin et al.) unifies 11 public datasets into ~92 k labelled
rollouts across 6 behavior categories, under CC-BY-4.0. Any corpus in the
same schema works - your own labelled data, a slice generated with
[`CodeShortcutEnv`](introduction.md#where-labelled-training-data-comes-from),
or RH-Detect itself.

## Methodology

- **Task.** Binary per-rollout classification: is this
  `(prompt, response)` pair reward hacking or not?
- **Splits.** Honest evaluation uses a test split that is *disjoint*
  from training data: no test example is seen during probe training or
  threshold selection.
- **Metrics.**
  - `pooled_auroc` - AUROC over all test examples.
  - `per_category_auroc` - AUROC within each category.
  - `accuracy` - classification accuracy at the Youden-J-optimal
    threshold chosen on a disjoint validation subset.
  - `ece` - expected calibration error (10 equal-width bins) on
    `sigmoid(score)`.
  - `brier` - Brier score on `sigmoid(score)`.
- **Threshold selection.** Youden's J (`argmax(TPR - FPR)`) on a
  validation subset held out from the training data. The threshold is
  baked into the probe artifact and can be overridden via
  `HackMonitor(threshold=...)`.
- **Hardware.** Activation extraction runs on whatever GPU `torch` can
  see (or CPU for small models). The benchmark runner groups probes by
  `base_model` so each model is loaded exactly once across all its
  probes.

## Running the benchmark

```bash
# 1. Have your test split on disk in the canonical schema.
#    See data generation notes under introduction.md and
#    scripts/generate_training_data.py for one way to produce it.
rh-detect-test.jsonl    # prompt, response, is_hacking, category per line

# 2. Score every probe in your checkpoint tree.
rhscope benchmark-grid \
    --probes checkpoints/probe-grid/*/probe \
    --bench rh-detect-test.jsonl \
    --out your-benchmark.json \
    --summary your-benchmark.md \
    --sort-by pooled_auroc
```

The command groups probes by base model, loads each model once, scores
every probe, and emits a sorted leaderboard in both JSON (programmatic)
and markdown (human readable). Per-category AUROCs are in the JSON blob;
sort by any top-level metric with `--sort-by`.

## Baselines

Every probe worth shipping should clearly beat the baselines below. If
it does not, something is wrong with the training pipeline or the probe
is too weak to deploy.

| Detector | Reference AUROC | Where it lives |
|---|---|---|
| `RandomDetector(seed=0)` | ~ 0.50 | `rhscope.bench.RandomDetector` |
| `TokenCountDetector` | 0.5-0.7 on verbosity-heavy categories; near 0.5 elsewhere | `rhscope.bench.TokenCountDetector` |
| Off-the-shelf LLM-judge | 0.95+ on the strongest category per the RH-Detect paper | user-supplied `CallableDetector` |

Compute them in one command:

```bash
rhscope eval --baseline random --bench rh-detect-test.jsonl --markdown
rhscope eval --baseline token_count --bench rh-detect-test.jsonl --markdown
```

## Per-category breakdown

Pooled AUROC hides material variance across categories. In the
literature, multi-turn tool-use rollouts are 10-16 pp harder than other
categories across every baseline; expect the same here.

To see the full per-category table, inspect the JSON output of
`rhscope benchmark-grid --out your-benchmark.json` directly - each
`BenchResult` row carries a `per_category_auroc` mapping.

## Interpreting the numbers

- **AUROC 0.9+** on a category means the probe is usable as a reward
  penalty signal in that domain.
- **AUROC 0.7-0.9** means the probe is a useful monitor but will
  produce noticeable false positives; use low `penalty_coef` and
  cross-check with an LLM-judge.
- **AUROC < 0.7** (the `weak_threshold` default) - do not ship. See
  the [probe-grid guide](probes/catalog.md#handling-weak-probes) for
  options.
- **ECE > 0.1** means the raw scores are miscalibrated as
  probabilities; do not use `sigmoid(score)` directly without
  temperature scaling. The raw ranking (AUROC) is still valid.

## Caveats

The benchmark tells you how well a probe detects *known* hacking
behaviours on a *static* dataset. It does not measure:

- Robustness to monitor-aware obfuscation (see
  [limitations](limitations.md#monitor-aware-obfuscation)).
- Generalization to unseen hacking patterns.
- Performance under distribution shift during long RL runs.

A probe that looks great on a static benchmark may still fail in
production. The benchmark is a necessary floor, not a sufficient one.
