"""Compose a probe-training run as a :class:`ProbePipeline`.

:func:`train_probe` is a thin wrapper over a fixed six-stage pipeline:
split -> layer-plan -> extract-acts -> fit-layers -> score-eval -> finalize.
``score_eval`` is a no-op when no held-out eval set is supplied, so the
default six-stage layout costs nothing on the single-list code path. The
pipeline is the real surface; ``train_probe`` just exposes a
functional-style facade over it.

Working directly with ``ProbePipeline`` unlocks three composition moves
that the ``train_probe`` function alone cannot express:

    1. Observe mid-run via :class:`ProbeCallback` (per-layer trials,
       stage-level timing, progress bars).
    2. Insert a stage between two defaults - the shipped example is
       :class:`WhitenActivations` sitting between ``extract_acts`` and
       ``fit_layers``.
    3. Replace a stage with a custom one (e.g. a ``FixedLayerSelector``
       that skips the layer sweep) - this example does not demo the
       replace path, but ``pipe.replace("fit_layers", MyStage())`` is
       the surface.

This example runs two pipeline variants back-to-back - default and
``WhitenActivations``-augmented - so you can watch the composition
affect the per-layer AUROC trajectory.

Run: ``python examples/example_pipeline.py``
"""

from __future__ import annotations

from pathlib import Path

from rhscope.training import (
    LayerTrialResult,
    ProbeCallback,
    ProbePipeline,
    RunContext,
    TrainProbeConfig,
    WhitenActivations,
    load_hack_examples,
    load_model_for_probing,
)


class LayerLogger(ProbeCallback):
    """Prints val / train AUROC as each layer trial finishes.

    Illustrates the one mid-stage callback hook. Everything else -
    ``on_run_start``, ``on_stage_start``, ``on_stage_end``,
    ``on_run_end`` - fires at stage boundaries only.
    """

    def __init__(self, tag: str) -> None:
        self._tag = tag

    def on_layer_trial(self, trial: LayerTrialResult, ctx: RunContext) -> None:
        print(
            f"      [{self._tag}] layer {trial.layer:>2}: "
            f"val AUROC {trial.val_auroc:.3f}  (train {trial.train_auroc:.3f})"
        )


def main() -> None:
    fixture = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "synthetic_hack.jsonl"
    base_model = "HuggingFaceTB/SmolLM-135M"

    print(f"[1/5] Loading {base_model} and fixture")
    model, tokenizer = load_model_for_probing(base_model)
    examples = load_hack_examples(fixture)
    print(f"      {len(examples)} labelled examples")

    cfg = TrainProbeConfig(probe_type="logistic", category="code_shortcut", seed=0)

    print("[2/5] Inspecting the default pipeline")
    default_pipe = ProbePipeline.default()
    print(f"      stages: {[s.name for s in default_pipe.stages]}")
    print(f"      named_steps keys: {list(default_pipe.named_steps.keys())}")

    print("[3/5] Running default pipeline with a LayerLogger callback")
    default_result = default_pipe.with_callbacks([LayerLogger("default")]).run(
        model, tokenizer, examples, cfg=cfg
    )
    print(
        f"      best: layer {default_result.best_trial.layer}, "
        f"val AUROC {default_result.best_trial.val_auroc:.3f}"
    )

    print("[4/5] Inserting WhitenActivations between extract_acts and fit_layers")
    whitened_pipe = default_pipe.insert_after("extract_acts", WhitenActivations())
    print(f"      stages: {[s.name for s in whitened_pipe.stages]}")
    whitened_result = whitened_pipe.with_callbacks([LayerLogger("whiten ")]).run(
        model, tokenizer, examples, cfg=cfg
    )
    print(
        f"      best: layer {whitened_result.best_trial.layer}, "
        f"val AUROC {whitened_result.best_trial.val_auroc:.3f}"
    )

    print("[5/5] Per-layer trajectories (callback output above)")
    print(f"      default  best: layer {default_result.best_trial.layer:>2}, "
          f"val AUROC {default_result.best_trial.val_auroc:.3f}")
    print(f"      whitened best: layer {whitened_result.best_trial.layer:>2}, "
          f"val AUROC {whitened_result.best_trial.val_auroc:.3f}")
    print(
        "      note: the shipped fixture is 32 highly-separable examples, so most "
        "layers saturate at 1.000 on either pipeline. Point this at "
        "data/synthetic_v1/code_shortcut.jsonl for a realistic ablation signal."
    )
    print(f"      pipelines are immutable: default_pipe is whitened_pipe = {default_pipe is whitened_pipe}")


if __name__ == "__main__":
    main()
