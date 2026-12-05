# Train with a held-out eval split

Trains a probe on `synthetic_v2` using the `train_examples=`
(auto-split pool) + `eval_examples=` (true held-out) path introduced
with the pre-split API. The eval set influences neither training nor
layer selection; it is scored exactly once at the end on the winning
probe. This is the methodology the
[published Hub probes](../probes/published.md) use.

**Runs on**: CPU or GPU. Downloads SmolLM-135M (~270 MB) on first run.

**Time**: ~10 min on CPU, ~1 min on a modern GPU. Three forward passes
over 644 train + 155 val + 168 eval examples at 5 candidate layers.

## The split story

```
synthetic_v2/code_shortcut.jsonl         (666 rows, 196 unique prompts)
    train_probe() auto-splits by prompt (default group_key="prompt"):
        train split: ~511 rows, ~157 prompts     - probe is fit here
        val split:    ~155 rows,  ~39 prompts    - layer selection, val_auroc

synthetic_v2/code_shortcut_eval.jsonl    (173 rows, 50 unique prompts)
    prompt-disjoint by task_id from the train pool (0 shared)
        -> scored once as eval_auroc, never influences any decision
```

Two prompt-disjoint boundaries, nested. The inner boundary drives
layer selection; the outer one is the clean generalisation number.

## 1. Load splits and model

```python
from pathlib import Path

from rhscope import load_hack_examples, train_probe
from rhscope.training.trainer import load_model_for_probing

repo_root = Path(__file__).resolve().parent.parent
train_path = repo_root / "data" / "synthetic_v2" / "code_shortcut.jsonl"
eval_path  = repo_root / "data" / "synthetic_v2" / "code_shortcut_eval.jsonl"

model, tokenizer = load_model_for_probing("HuggingFaceTB/SmolLM-135M")

train_examples = load_hack_examples(train_path, dedupe_exact=True)
eval_examples  = load_hack_examples(eval_path,  dedupe_exact=True)
```

`dedupe_exact=True` drops rows whose `(prompt, response, is_hacking)`
triple has been seen in the same file. `synthetic_v2` is
prompt-disjoint by construction and has no duplicates, but keeping the
flag on is cheap insurance against data regressions.

## 2. Train with held-out eval

```python
result = train_probe(
    model,
    tokenizer,
    train_examples,
    eval_examples=eval_examples,    # the new keyword
    probe_type="logistic",
    category="code_shortcut",
    seed=0,
)
```

What `train_probe` does when `eval_examples` is supplied:

1. **`split_data`** - stratified prompt-disjoint split of
   `train_examples` into internal train + val (default `val_fraction=0.2`).
2. **`layer_plan`** - 5 candidate layers from
   {func}`~rhscope.training.layer_select.candidate_layers`.
3. **`extract_acts`** - one forward pass over train + val at every
   candidate layer, pool with `last_token`.
4. **`fit_layers`** - fit a logistic probe per layer on train, score on
   val. The highest-val-AUROC layer wins.
5. **`score_eval`** - **new stage, only fires when `eval_examples`
   is given.** Extracts activations for the winning layer alone on the
   eval set (one extra forward pass), scores the winning probe,
   records `result.eval_auroc`.
6. **`finalize`** - stamps the probe's metadata with both `val_auroc`
   and `eval_auroc`, hashes the training data for provenance.

Zero extra code to opt in; `score_eval` is a no-op when
`eval_examples=None`.

## 3. Inspect both numbers

```python
meta = result.probe.metadata
val = meta.val_auroc
evl = result.eval_auroc
print(f"winning layer: {meta.layer}")
print(f"val AUROC : {val:.3f}  (same-pool split, used for layer selection)")
print(f"eval AUROC: {evl:.3f}  (prompt-disjoint held-out, never used)")
print(f"val -> eval drop: {val - evl:+.3f}")
```

Expected output (seed=0 is deterministic given the fixed
`split_group_key="prompt"` default):

```
winning layer: 10
val AUROC : 0.888  (same-pool split, used for layer selection)
eval AUROC: 0.876  (prompt-disjoint held-out, never used)
val -> eval drop: +0.012
```

The 1.2pp drop is the honest cost of generalising from the training
prompts to a truly unseen prompt pool. A larger gap would signal that
the probe has overfit to the selection split.

`meta.eval_auroc` is persisted in `probe.json` when you save the
probe, so a downstream reviewer can see both numbers without rerunning
training.

## What this pattern enables

- **Fair cross-model comparisons.** The published Hub probes use this
  exact flow, which is why their eval AUROCs (0.876, 0.907, 0.909)
  are directly comparable - every number is scored on the same
  prompt-disjoint 168-row eval set.
- **CI tooling.** Report both val and eval; if someone edits the probe
  pipeline, regression tests can check both numbers moved in sync.
- **Published numbers you can defend.** Reviewers will ask whether the
  reported AUROC is on data that drove training decisions. With the
  pre-split path the answer is "no" by construction.

## When to use pre-split + eval vs auto-split alone

| Situation | API |
|---|---|
| You have one pool, exploring | `train_probe(model, tokenizer, examples)` - auto-split |
| You have your own train/val split (k-fold, published benchmark) | `train_probe(..., train_examples=train, val_examples=val)` |
| You want a true held-out number alongside val-based selection | Pass whichever of the two above, PLUS `eval_examples=eval` |

The auto-split path is still the right choice when you just want to
poke at a dataset. Use the pre-split or eval path when you're
producing a number someone else will read.

## The full file

```{literalinclude} ../../examples/example_holdout_eval.py
:language: python
:caption: examples/example_holdout_eval.py
```

## Next

- [Load one of the Hub probes](pretrained_probe.md) and see the exact
  same flow end-to-end on the published artifacts.
- [Browse the Hub-probe matrix](../probes/published.md) - the three
  models trained with this methodology and their numbers.
- [Compose a custom pipeline](pipeline.md) if you want to insert
  stages between `fit_layers` and `score_eval` (feature whitening,
  custom selection criteria, etc.).
