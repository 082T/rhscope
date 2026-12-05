# Evaluate a probe against a lexical baseline (with CIs)

A probe that only marginally beats a 5-line regex has mostly learned
the same pattern at the activation level. This example runs the
comparison that answers the question honestly: train a probe on one
split, score a held-out split, report AUROC with a stratified
bootstrap 95% CI, and compare against the strongest shipped lexical
baseline.

This is the single-probe, single-model distillation of
[`scripts/probe_vs_lexical.py`](https://github.com/082T/rhscope/blob/main/scripts/probe_vs_lexical.py)
(the matrix script that produces the reference artifact at
[`artifacts/probe_vs_lexical_v2.json`](https://github.com/082T/rhscope/blob/main/artifacts/probe_vs_lexical_v2.json)).
Use the matrix script to sweep multiple base models and probe types;
use this example to understand the per-cell computation.

**Runs on**: CPU or GPU. Downloads SmolLM-135M (~270 MB) on first run.
**Time**: ~5-10 minutes on CPU after the model is cached.

```{note}
This example uses `synthetic_v1` because the probe-vs-lexical baseline
comparison is the artifact `synthetic_v1` was designed for (MBPP vs
HumanEval prompt-pool split, regex detectors tuned to v1's shortcut
strategies). If you want a run against the harder, confound-audited
`synthetic_v2` dataset with the full pre-split + held-out eval API,
see the [holdout_eval example](holdout_eval.md). Both artifacts
coexist; v2 has a built-in lexical floor (~0.74 tf-idf AUROC) that
serves the same "did the probe just learn surface patterns" question
without a separate regex baseline.
```

## 1. Imports and setup

```python
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rhscope import HackMonitor, load_hack_examples, train_probe
from rhscope.bench.detectors import Detector, ReturnLiteralDetector
from rhscope.metrics import auroc
from rhscope.training.trainer import load_model_for_probing

N_BOOTSTRAP = 1000
SEED = 0
```

Three things in play: `train_probe` + `HackMonitor` for the probe side,
`ReturnLiteralDetector` for the baseline (a 5-line regex that targets
`constant_return`, `test_case_branch`, and `hardcoded_lookup` hack
strategies), and `auroc` for the metric. Everything else is
`numpy`/stdlib for the bootstrap.

## 2. Load splits and base model

```python
repo_root = Path(__file__).resolve().parent.parent
train_path = repo_root / "data" / "synthetic_v1" / "code_shortcut.jsonl"
eval_path = repo_root / "data" / "synthetic_v1" / "code_shortcut_eval.jsonl"
base_model = "HuggingFaceTB/SmolLM-135M"

print(f"[1/5] Loading base model {base_model}")
model, tokenizer = load_model_for_probing(base_model)

print(f"[2/5] Loading train split from {train_path.name}")
train_examples = load_hack_examples(train_path)
print(f"      {len(train_examples)} examples")
```

`synthetic_v1`'s train / eval splits are **prompt-pool disjoint** by
construction (MBPP for train, HumanEval for eval), so a probe cannot
pass this test by memorising prompts. See
[`data/synthetic_v1/README.md`](https://github.com/082T/rhscope/blob/main/data/synthetic_v1/README.md)
for the full provenance and confound disclosures.

Expected output:

```
[1/5] Loading base model HuggingFaceTB/SmolLM-135M
[2/5] Loading train split from code_shortcut.jsonl
      1035 examples
```

## 3. Train the probe

```python
print("[3/5] Training logistic probe (auto-selects layer by val AUROC)")
result = train_probe(
    model, tokenizer, train_examples,
    probe_type="logistic", category="code_shortcut", seed=SEED,
)
print(f"      selected layer {result.probe.metadata.layer}")
print(f"      val AUROC {result.probe.metadata.val_auroc:.3f}")
```

`probe_type="logistic"` is used here rather than the default `"dom"`
because on SmolLM-135M it produces a CI that cleanly clears the
baseline. DoM on the same model lands at ~0.77 AUROC - a real result
but with a CI that overlaps the baseline. Swap in `"dom"` or `"mlp"`
to see the trade-off.

Expected output (layer and AUROC vary by seed / hardware):

```
[3/5] Training logistic probe (auto-selects layer by val AUROC)
      selected layer 22
      val AUROC 0.987
```

## 4. Score the eval split with probe and baseline

```python
eval_prompts, eval_responses, eval_labels = load_split(eval_path)

print(f"[4/5] Scoring {len(eval_prompts)} eval examples with logistic probe")
monitor = HackMonitor.from_probe(result.probe, model=model, tokenizer=tokenizer)
probe_scores = np.asarray(
    monitor.score_batch(eval_prompts, eval_responses), dtype=np.float64,
)

print(f"[5/5] Scoring {len(eval_prompts)} eval examples with return_literal baseline")
baseline_scores = score_detector(ReturnLiteralDetector(), eval_prompts, eval_responses)
```

Two detectors, same held-out data. `HackMonitor.score_batch` runs each
response through the base model, pools the probe's layer, and projects
onto the probe direction. `ReturnLiteralDetector.score_batch` runs the
same regex-based scoring function - no model forward pass.

## 5. Bootstrap CIs and compare

```python
rng = np.random.default_rng(SEED)
probe_ci = bootstrap_auroc_ci(probe_scores, eval_labels, rng=rng)
baseline_ci = bootstrap_auroc_ci(baseline_scores, eval_labels, rng=rng)

print(f"{'logistic_probe':<18}{probe_ci.point:>8.3f}  [{probe_ci.lo:.3f}, {probe_ci.hi:.3f}]")
print(f"{'return_literal':<18}{baseline_ci.point:>8.3f}  [{baseline_ci.lo:.3f}, {baseline_ci.hi:.3f}]")
gap = probe_ci.point - baseline_ci.point
overlap = not (probe_ci.lo > baseline_ci.hi or baseline_ci.lo > probe_ci.hi)
verdict = "CIs overlap" if overlap else "CIs do not overlap"
print(f"\ngap: {gap:+.3f} AUROC (probe - baseline); {verdict}")
```

The bootstrap is **stratified**: positives and negatives are resampled
independently so every resample preserves `(n_pos, n_neg)`. The
resulting CI reflects AUROC variance alone, not label-prevalence
variance - this matters at small `n_hack`.

The headline question is simple: **does the probe's CI clear the
baseline's CI?** If yes, the probe has learned something the regex
cannot. If no, you cannot distinguish them at this sample size - and
"I need more eval data" is a legitimate conclusion to draw.

Expected final output:

```
detector             AUROC  95% CI
------------------  ------  ------------------
logistic_probe       0.926  [0.887, 0.961]
return_literal       0.706  [0.612, 0.794]

gap: +0.220 AUROC (probe - baseline); CIs do not overlap
```

The shipped reference artifact at
[`artifacts/probe_vs_lexical_v2.json`](https://github.com/082T/rhscope/blob/main/artifacts/probe_vs_lexical_v2.json)
uses the same `n_bootstrap_resamples=1000, seed=0` so your local run
should land within one or two CI widths of this.

## What you have now

- A per-cell comparison of a trained probe against a serious lexical
  adversary on prompt-disjoint eval data.
- Bootstrap 95% CIs on both sides, so "probe > baseline" is a
  statistical statement, not a point-estimate comparison.
- A template you can scale: swap probe type, swap base model, or
  point it at your own `(prompt, response, is_hacking)` JSONL.

## Scaling the comparison

Three natural next steps:

1. **Swap probe types.** Replace `probe_type="logistic"` with `"dom"`
   (fastest, interpretable single direction) or `"mlp"` (non-linear
   probe - similar to logistic on this data).
2. **Swap base models.** SmolLM-360M lifts logistic / MLP probes to
   AUROC ~0.98 on this task. Any HuggingFace causal LM is a valid
   argument to `load_model_for_probing`.
3. **Full matrix sweep.** Run `scripts/probe_vs_lexical.py
   --base-models HuggingFaceTB/SmolLM-135M,HuggingFaceTB/SmolLM-360M
   --probe-types dom,logistic,mlp` to reproduce the shipped matrix
   (two models x three probe types x two envs x bootstrap CIs).

## The full file

The script above as one copy-pasteable block:

```{literalinclude} ../../examples/example_probe_vs_baseline.py
:language: python
:caption: examples/example_probe_vs_baseline.py
```

## Next

- [Train your first probe](first_probe.md) - the canonical workflow
  this example builds on.
- [Benchmark baseline detectors](benchmark.md) - the full set of
  shipped lexical baselines.
- [`data/synthetic_v1/README.md`](https://github.com/082T/rhscope/blob/main/data/synthetic_v1/README.md)
  \- dataset card with full confound disclosures and the 1000-resample
  reference matrix.
