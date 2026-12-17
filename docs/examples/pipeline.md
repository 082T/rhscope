# Compose a probe-training run

{func}`~rhscope.train_probe` is a thin wrapper over a fixed six-stage
pipeline. The pipeline is the real surface; ``train_probe`` just exposes
a functional-style facade over it. Working directly with
{class}`~rhscope.training.ProbePipeline` unlocks three composition moves
``train_probe`` cannot express: observing mid-run via callbacks,
inserting a stage between two defaults, and replacing a stage with a
custom one.

The full runnable file is
[`examples/example_pipeline.py`](https://github.com/082T/rhscope/blob/main/examples/example_pipeline.py).

**Runs on**: CPU or GPU. Downloads SmolLM-135M (~270 MB) on first run.
**Time**: ~30 seconds on CPU after the model is cached.

## The six default stages

`ProbePipeline.default()` returns:

```
split_data -> layer_plan -> extract_acts -> fit_layers -> score_eval -> finalize
```

`score_eval` is a zero-cost no-op when no `eval_examples` is passed to
the pipeline, so its presence in the default list costs nothing on the
single-list code path.

Each stage is a small class with a `name` and a `run(ctx)` method.
Stages write to typed fields on the shared {class}`~rhscope.training.RunContext`;
later stages read earlier fields through a `_require` guard that
raises a one-line "stage X must run before stage Y" error if the
ordering is wrong. Stages do not inherit from each other - the extension
story is **composition**, not subclassing:

- Add a stage: `pipe.insert_after("extract_acts", MyStage())`.
- Replace a stage: `pipe.replace("fit_layers", MyFitter())`.
- Observe without mutating: `pipe.with_callbacks([MyLogger()])`.

The pipeline is immutable: every composition method returns a *new*
`ProbePipeline`, so a parent pipeline is safe from downstream edits.

## 1. Observe with a `ProbeCallback`

```python
from rhscope.training import LayerTrialResult, ProbeCallback, RunContext


class LayerLogger(ProbeCallback):
    def __init__(self, tag: str) -> None:
        self._tag = tag

    def on_layer_trial(self, trial: LayerTrialResult, ctx: RunContext) -> None:
        print(
            f"      [{self._tag}] layer {trial.layer:>2}: "
            f"val AUROC {trial.val_auroc:.3f}  (train {trial.train_auroc:.3f})"
        )
```

{class}`~rhscope.training.ProbeCallback` has five hooks:
`on_run_start`, `on_stage_start`, `on_stage_end`, `on_layer_trial`,
and `on_run_end`. All default to no-ops, so you override only the hooks
you need. `on_layer_trial` is the one mid-stage hook - it fires from
inside `FitLayers` as each candidate layer finishes, which is where
real-time progress reporting lives.

Callbacks observe but never mutate control flow - no HF-Trainer-style
`control.should_stop` semantics. If you need to abort a run, raise an
exception; the pipeline will still fire `on_stage_end` and
`on_run_end` symmetrically so cleanup pairs stay safe.

## 2. Run the default pipeline

```python
from rhscope.training import ProbePipeline, TrainProbeConfig

cfg = TrainProbeConfig(probe_type="logistic", category="code_shortcut", seed=0)

default_pipe = ProbePipeline.default()
print(f"stages: {[s.name for s in default_pipe.stages]}")

default_result = default_pipe.with_callbacks([LayerLogger("default")]).run(
    model, tokenizer, examples, cfg=cfg,
)
```

Expected output:

```
[2/5] Inspecting the default pipeline
      stages: ['split_data', 'layer_plan', 'extract_acts', 'fit_layers', 'score_eval', 'finalize']
      named_steps keys: ['split_data', 'layer_plan', 'extract_acts', 'fit_layers', 'score_eval', 'finalize']
[3/5] Running default pipeline with a LayerLogger callback
      [default] layer 10: val AUROC 1.000  (train 1.000)
      [default] layer 15: val AUROC 1.000  (train 1.000)
      [default] layer 20: val AUROC 1.000  (train 1.000)
      [default] layer 22: val AUROC 1.000  (train 1.000)
      [default] layer 30: val AUROC 1.000  (train 1.000)
      best: layer 10, val AUROC 1.000
```

The returned {class}`~rhscope.training.TrainProbeResult` is identical
to what `train_probe(...)` returns - same probe, same trials, same
best_trial, same training_data_hash. The pipeline path is strictly a
superset of the functional path.

## 3. Insert `WhitenActivations` between stages

```python
from rhscope.training import WhitenActivations

whitened_pipe = default_pipe.insert_after("extract_acts", WhitenActivations())
print(f"stages: {[s.name for s in whitened_pipe.stages]}")

whitened_result = whitened_pipe.with_callbacks([LayerLogger("whiten ")]).run(
    model, tokenizer, examples, cfg=cfg,
)
```

Expected output:

```
[4/5] Inserting WhitenActivations between extract_acts and fit_layers
      stages: ['split_data', 'layer_plan', 'extract_acts', 'whiten_activations', 'fit_layers', 'score_eval', 'finalize']
      [whiten ] layer 10: val AUROC 0.667  (train 1.000)
      [whiten ] layer 15: val AUROC 1.000  (train 1.000)
      [whiten ] layer 20: val AUROC 1.000  (train 1.000)
      [whiten ] layer 22: val AUROC 1.000  (train 1.000)
      [whiten ] layer 30: val AUROC 1.000  (train 1.000)
      best: layer 15, val AUROC 1.000
```

{class}`~rhscope.training.WhitenActivations` fits per-feature
mean/std on the train split only and applies the same transform to
val - this is the right semantics (fitting whitening stats on val would
leak selection signal). It is a lighter alternative to
{class}`~rhscope.DoMProbe`'s `whiten=True` ZCA transform: ZCA is a
within-class whitening fit *inside* the probe; `WhitenActivations` is a
per-feature rescaling fit *outside* the probe, so it transfers across
probe families.

The best-layer AUROC is unchanged at 1.000 because the shipped
32-example fixture is highly separable - every layer saturates. The
layer-10 trial *did* move (1.000 -> 0.667), which shows whitening is
affecting the fit; the headline AUROC just cannot move past the ceiling.
On real training data (`data/synthetic_v1/code_shortcut.jsonl`,
1035 examples) scale-sensitive probes like `logistic` and `mlp`
typically see 2-5% AUROC lifts from this stage.

## 4. Inspect the pipeline

```python
default_pipe.named_steps                 # {name: Stage} dict, sklearn-style
default_pipe is whitened_pipe            # False: compositions return new pipelines
whitened_pipe.stages                     # the full tuple, including whiten_activations
```

`named_steps` is a `{stage.name: Stage}` dict for ergonomic lookup -
useful for callbacks that want to inspect their peer stages, or tests
that assert a pipeline carries the right stages after composition.

## Replacing a stage (not demoed here)

The same composition surface supports stage replacement for the
"customise one stage, keep the other four" use case:

```python
class FixedLayerSelector(Stage):
    name = "fit_layers"
    def __init__(self, layer: int) -> None: self._layer = layer
    def run(self, ctx: RunContext) -> None: ...   # fit at self._layer only

pipe = ProbePipeline.default().replace("fit_layers", FixedLayerSelector(layer=18))
```

The `name` collision tells `replace` where to slot the new stage. Any
`Stage` subclass works - the pipeline enforces unique names and
correct field dependencies through `_require`, so a broken stage fails
fast with an actionable message.

## What you have now

- A composable, observable probe-training loop.
- A `ProbeCallback` pattern for streaming per-layer metrics to
  TensorBoard / wandb / stdout without subclassing the trainer.
- A one-line move (`insert_after`) for stacking preprocessing on top of
  the default pipeline.

## The full file

```{literalinclude} ../../examples/example_pipeline.py
:language: python
:caption: examples/example_pipeline.py
```

## Next

- [Train your first probe](first_probe.md) - the functional-facade
  path (`train_probe`) over the same pipeline.
- [Write your own probe](custom_probe.md) - the `Probe` registry
  extension story; drops into any pipeline without editing stages.
- [API overview](../api_overview.md#training-pipeline) - full signatures
  for every stage and callback hook.
