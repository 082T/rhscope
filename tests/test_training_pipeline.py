"""Tests for the composable probe-training pipeline.

The pipeline surface is the library's main extension story (sklearn-
flavoured named stages + observer callbacks). Covers:

- Default pipeline produces the same artifact as the legacy
  ``train_probe`` function (train_probe is itself a thin wrapper now,
  so this is really a regression guard on the five default stages).
- Stage composition (``replace``, ``insert_after``, ``insert_before``)
  returns a new ``ProbePipeline`` and executes the resulting sequence.
- Immutability: mutating one pipeline cannot affect another.
- Stage-ordering violations produce actionable errors.
- Callbacks fire in the expected order with the expected arguments.
- A custom stage can observe and transform the context (concrete
  "insert a no-op whitening step" example).
- The ``Finalize`` stage uses :meth:`Probe.with_metadata` rather than
  patching ``_metadata`` in place.

The fast-path tests reuse the deterministic ``_SeparableFakeModel`` +
``_SignalTokenizer`` from ``test_training_trainer.py``.
"""

from __future__ import annotations

import pytest
import torch
from tests.test_training_trainer import (
    _balanced_examples,
    _SeparableFakeModel,
    _SignalTokenizer,
)

from rhscope.probes import DoMProbe
from rhscope.training import (
    ExtractActs,
    Finalize,
    FitLayers,
    HackExample,
    LayerPlan,
    LayerTrialResult,
    ProbeCallback,
    ProbePipeline,
    RunContext,
    SplitData,
    Stage,
    TrainProbeConfig,
    TrainProbeResult,
    train_probe,
)


def _fresh_pipeline_inputs() -> tuple[_SeparableFakeModel, _SignalTokenizer, list[HackExample]]:
    torch.manual_seed(0)
    return _SeparableFakeModel(), _SignalTokenizer(), _balanced_examples(n_per_class=20)


# --- Default pipeline parity ----------------------------------------------


class TestTypeHints:
    """Regression: ``from __future__ import annotations`` turns every
    annotation into a string, hiding missing ``typing`` imports until a
    doc generator, Pydantic schema builder, or IDE calls
    ``get_type_hints``. Pin that the public dataclasses resolve cleanly.
    """

    def test_train_probe_config_hints_resolve(self) -> None:
        from typing import get_type_hints

        from rhscope.training.pipeline import TrainProbeConfig

        hints = get_type_hints(TrainProbeConfig)
        # Every forward-referenced name must be importable from the
        # module; missing one raises NameError here.
        assert "layers" in hints
        assert "probe_type" in hints

    def test_train_probe_result_hints_resolve(self) -> None:
        from typing import get_type_hints

        from rhscope.training.pipeline import LayerTrialResult, TrainProbeResult

        get_type_hints(TrainProbeResult)
        get_type_hints(LayerTrialResult)


class TestDefaultPipeline:
    """The default pipeline must produce the same artifact as ``train_probe``."""

    def test_default_pipeline_matches_train_probe(self) -> None:
        model1, tok1, examples1 = _fresh_pipeline_inputs()
        result_legacy = train_probe(model1, tok1, examples1, probe_type="dom", batch_size=4)

        model2, tok2, examples2 = _fresh_pipeline_inputs()
        pipeline = ProbePipeline.default()
        result_pipeline = pipeline.run(
            model2,
            tok2,
            examples2,
            cfg=TrainProbeConfig(probe_type="dom", batch_size=4),
        )

        assert type(result_legacy.probe) is type(result_pipeline.probe)
        assert result_legacy.best_trial.layer == result_pipeline.best_trial.layer
        assert result_legacy.best_trial.val_auroc == pytest.approx(
            result_pipeline.best_trial.val_auroc
        )
        assert result_legacy.training_data_hash == result_pipeline.training_data_hash

    def test_default_pipeline_named_steps(self) -> None:
        pipeline = ProbePipeline.default()
        assert list(pipeline.named_steps) == [
            "split_data",
            "layer_plan",
            "extract_acts",
            "fit_layers",
            "score_eval",
            "finalize",
        ]
        # Each registered stage is reachable by name.
        assert isinstance(pipeline.named_steps["fit_layers"], FitLayers)

    def test_default_pipeline_produces_final_metadata(self) -> None:
        model, tok, examples = _fresh_pipeline_inputs()
        result = ProbePipeline.default().run(
            model, tok, examples, cfg=TrainProbeConfig(probe_type="dom", batch_size=4)
        )
        # Finalize must have minted authoritative metadata on the probe
        # (data hash populated, val_auroc matches the winning trial).
        assert isinstance(result, TrainProbeResult)
        assert isinstance(result.probe, DoMProbe)
        assert result.probe.metadata.training_data_hash == result.training_data_hash
        assert result.probe.metadata.val_auroc == result.best_trial.val_auroc


# --- Stage composition (replace / insert_before / insert_after) -----------


class TestComposition:
    def test_replace_returns_new_pipeline(self) -> None:
        base = ProbePipeline.default()

        class _StubFinalize(Stage):
            name = "finalize"

            def run(self, ctx: RunContext) -> None:
                # Grab what FitLayers produced and build a minimal result.
                assert ctx.best_probe is not None and ctx.best_trial is not None
                assert ctx.trials is not None
                ctx.training_data_hash = "stub"
                ctx.result = TrainProbeResult(
                    probe=ctx.best_probe,
                    trials=ctx.trials,
                    best_trial=ctx.best_trial,
                    training_data_hash="stub",
                    extra={"replaced": True},
                )

        new = base.replace("finalize", _StubFinalize())
        # New pipeline, original untouched.
        assert new is not base
        assert isinstance(base.named_steps["finalize"], Finalize)
        assert isinstance(new.named_steps["finalize"], _StubFinalize)

        model, tok, examples = _fresh_pipeline_inputs()
        result = new.run(model, tok, examples, cfg=TrainProbeConfig(batch_size=4))
        assert result.extra.get("replaced") is True
        assert result.training_data_hash == "stub"

    def test_insert_after_runs_new_stage(self) -> None:
        """Insert a custom stage after extract_acts; confirm it ran in order."""
        witness: list[str] = []

        class _Witness(Stage):
            name = "post_extract"

            def run(self, ctx: RunContext) -> None:
                witness.append("post_extract")
                # Sanity: upstream stage wrote train_acts before we ran.
                assert ctx.train_acts is not None
                assert ctx.val_acts is not None

        class _PreExtract(Stage):
            name = "pre_extract"

            def run(self, ctx: RunContext) -> None:
                witness.append("pre_extract")
                # train_examples was set by split_data; train_acts not yet.
                assert ctx.train_examples is not None
                assert ctx.train_acts is None

        pipeline = (
            ProbePipeline.default()
            .insert_before("extract_acts", _PreExtract())
            .insert_after("extract_acts", _Witness())
        )

        expected_order = [
            "split_data",
            "layer_plan",
            "pre_extract",
            "extract_acts",
            "post_extract",
            "fit_layers",
            "score_eval",
            "finalize",
        ]
        assert [s.name for s in pipeline.stages] == expected_order

        model, tok, examples = _fresh_pipeline_inputs()
        pipeline.run(model, tok, examples, cfg=TrainProbeConfig(batch_size=4))
        assert witness == ["pre_extract", "post_extract"]

    def test_replace_unknown_stage_raises(self) -> None:
        with pytest.raises(KeyError, match="No stage named"):
            ProbePipeline.default().replace("nonexistent", SplitData())

    def test_duplicate_stage_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            ProbePipeline([SplitData(), SplitData()])

    def test_empty_pipeline_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one stage"):
            ProbePipeline([])

    def test_concrete_stage_without_name_rejected_at_subclass_time(self) -> None:
        """Forgetting to set ``name`` on a concrete stage is caught early."""
        with pytest.raises(TypeError, match="non-empty"):

            class _NoName(Stage):
                def run(self, ctx: RunContext) -> None:
                    pass


# --- Context + ordering ---------------------------------------------------


class TestContextOrdering:
    """``_require`` must give actionable errors on upstream-ordering bugs."""

    def test_fit_layers_without_extract_raises_clearly(self) -> None:
        """Running FitLayers before ExtractActs produces a readable error."""
        broken = ProbePipeline([SplitData(), LayerPlan(), FitLayers(), Finalize()])
        model, tok, examples = _fresh_pipeline_inputs()
        with pytest.raises(RuntimeError, match="train_acts is None"):
            broken.run(model, tok, examples, cfg=TrainProbeConfig(batch_size=4))

    def test_pipeline_without_finalize_raises(self) -> None:
        """A pipeline that never writes ctx.result raises at the end."""
        pipeline = ProbePipeline([SplitData(), LayerPlan(), ExtractActs(), FitLayers()])
        model, tok, examples = _fresh_pipeline_inputs()
        with pytest.raises(RuntimeError, match=r"ctx\.result"):
            pipeline.run(model, tok, examples, cfg=TrainProbeConfig(batch_size=4))


# --- Callbacks ------------------------------------------------------------


class TestCallbacks:
    def test_lifecycle_hooks_fire_in_order(self) -> None:
        events: list[tuple[str, str | None]] = []

        class _Recorder(ProbeCallback):
            def on_run_start(self, ctx: RunContext) -> None:
                events.append(("run_start", None))

            def on_stage_start(self, stage: Stage, ctx: RunContext) -> None:
                events.append(("stage_start", stage.name))

            def on_stage_end(self, stage: Stage, ctx: RunContext) -> None:
                events.append(("stage_end", stage.name))

            def on_layer_trial(self, trial: LayerTrialResult, ctx: RunContext) -> None:
                events.append(("layer_trial", str(trial.layer)))

            def on_run_end(self, ctx: RunContext) -> None:
                events.append(("run_end", None))

        model, tok, examples = _fresh_pipeline_inputs()
        ProbePipeline.default().run(
            model, tok, examples, cfg=TrainProbeConfig(batch_size=4), callbacks=[_Recorder()]
        )

        # First event is run_start; last is run_end.
        assert events[0] == ("run_start", None)
        assert events[-1] == ("run_end", None)

        # Stages fire in order and each has a matching start/end pair.
        stage_starts = [name for kind, name in events if kind == "stage_start"]
        stage_ends = [name for kind, name in events if kind == "stage_end"]
        assert (
            stage_starts
            == stage_ends
            == [
                "split_data",
                "layer_plan",
                "extract_acts",
                "fit_layers",
                "score_eval",
                "finalize",
            ]
        )

        # At least one layer trial fired.
        trial_events = [e for e in events if e[0] == "layer_trial"]
        assert len(trial_events) >= 1

    def test_callback_default_no_ops(self) -> None:
        """A callback that overrides nothing is harmless."""
        model, tok, examples = _fresh_pipeline_inputs()
        result = ProbePipeline.default().run(
            model, tok, examples, cfg=TrainProbeConfig(batch_size=4), callbacks=[ProbeCallback()]
        )
        assert isinstance(result.probe, DoMProbe)

    def test_with_callbacks_persists_and_run_level_appends(self) -> None:
        """Callbacks on the pipeline AND passed to run() both fire."""
        pipeline_calls: list[str] = []
        run_calls: list[str] = []

        class _PipeCb(ProbeCallback):
            def on_run_start(self, ctx: RunContext) -> None:
                pipeline_calls.append("pipe")

        class _RunCb(ProbeCallback):
            def on_run_start(self, ctx: RunContext) -> None:
                run_calls.append("run")

        pipeline = ProbePipeline.default().with_callbacks([_PipeCb()])
        model, tok, examples = _fresh_pipeline_inputs()
        pipeline.run(model, tok, examples, cfg=TrainProbeConfig(batch_size=4), callbacks=[_RunCb()])
        assert pipeline_calls == ["pipe"]
        assert run_calls == ["run"]

    def test_stage_end_and_run_end_fire_on_stage_exception(self) -> None:
        """Regression: cleanup hooks must fire even when a stage raises
        mid-pipeline, so a callback that opened a resource in
        ``on_stage_start`` can release it.
        """
        from rhscope.training.pipeline import Stage

        events: list[tuple[str, str | None]] = []

        class _CleanupCb(ProbeCallback):
            def on_run_start(self, ctx: RunContext) -> None:
                events.append(("run_start", None))

            def on_stage_start(self, stage: Stage, ctx: RunContext) -> None:
                events.append(("stage_start", stage.name))

            def on_stage_end(self, stage: Stage, ctx: RunContext) -> None:
                events.append(("stage_end", stage.name))

            def on_run_end(self, ctx: RunContext) -> None:
                events.append(("run_end", None))

        class _Boom(Stage):
            name = "boom"

            def run(self, ctx: RunContext) -> None:
                raise RuntimeError("stage raised")

        pipeline = ProbePipeline.default().insert_after("split_data", _Boom())
        model, tok, examples = _fresh_pipeline_inputs()
        with pytest.raises(RuntimeError, match="stage raised"):
            pipeline.run(
                model, tok, examples, cfg=TrainProbeConfig(batch_size=4), callbacks=[_CleanupCb()]
            )
        # run_start fired, boom's stage_start AND stage_end both fired
        # despite the exception, run_end fired on the failure path.
        kinds = [e[0] for e in events]
        assert kinds[0] == "run_start"
        assert kinds[-1] == "run_end"
        assert ("stage_start", "boom") in events
        assert ("stage_end", "boom") in events


# --- Custom stage inserting into the pipeline ----------------------------


class TestCustomStage:
    """A realistic 'insert a preprocessing stage' example.

    This is the headline extension story: a user wants to apply mean-
    centering to activations after extraction. They write a Stage
    subclass, call ``insert_after("extract_acts", ...)``, and the
    downstream FitLayers stage transparently uses the transformed
    activations.
    """

    def test_mean_centering_stage_feeds_downstream(self) -> None:
        class MeanCenter(Stage):
            """Centre train+val activations by the train-set mean per layer."""

            name = "mean_center"

            def run(self, ctx: RunContext) -> None:
                assert ctx.train_acts is not None and ctx.val_acts is not None
                centred_train: dict[int, torch.Tensor] = {}
                centred_val: dict[int, torch.Tensor] = {}
                for layer, tr in ctx.train_acts.items():
                    mu = tr.mean(dim=0, keepdim=True)
                    centred_train[layer] = tr - mu
                    centred_val[layer] = ctx.val_acts[layer] - mu
                ctx.train_acts = centred_train
                ctx.val_acts = centred_val

        pipeline = ProbePipeline.default().insert_after("extract_acts", MeanCenter())
        model, tok, examples = _fresh_pipeline_inputs()
        result = pipeline.run(
            model, tok, examples, cfg=TrainProbeConfig(probe_type="dom", batch_size=4)
        )
        # Smoke: the probe still trains and separates on the toy data.
        assert result.best_trial.val_auroc > 0.9


class TestWhitenActivationsStage:
    """The shipped :class:`WhitenActivations` stage referenced in the
    pipeline module docstring: ``insert_after("extract_acts",
    WhitenActivations())``. Regression guard that the marketed
    extension pattern copy-pastes into working code.
    """

    def test_docstring_example_runs_end_to_end(self) -> None:
        from rhscope.training import WhitenActivations

        pipeline = ProbePipeline.default().insert_after("extract_acts", WhitenActivations())
        assert "whiten_activations" in pipeline.named_steps
        model, tok, examples = _fresh_pipeline_inputs()
        result = pipeline.run(
            model, tok, examples, cfg=TrainProbeConfig(probe_type="logistic", batch_size=4)
        )
        # Logistic probe fits better on whitened features than raw; we
        # only assert the pipeline trained a usable probe, not the
        # magnitude of the improvement.
        assert result.best_trial.val_auroc > 0.9

    def test_fit_on_val_rejected(self) -> None:
        """Fitting whitening stats on the val split would leak; refuse."""
        from rhscope.training import WhitenActivations

        with pytest.raises(ValueError, match="fit_on"):
            WhitenActivations(fit_on="val")

    def test_val_uses_train_statistics(self) -> None:
        """After the stage, val activations are centered by the *train*
        mean, not the val mean. Verify the invariant.
        """
        from rhscope.training.pipeline import WhitenActivations

        stage = WhitenActivations(eps=1e-6)
        train = torch.tensor([[1.0, 0.0], [3.0, 0.0]])  # mean=2, std=sqrt(2)
        val = torch.tensor([[5.0, 0.0]])  # should land ~ (3/sqrt(2), 0)
        ctx = RunContext(
            cfg=TrainProbeConfig(),
            model=None,
            tokenizer=None,
            examples=[],
            train_acts={7: train.clone()},
            val_acts={7: val.clone()},
            candidate_layers=[7],
        )
        stage.run(ctx)
        # Train centered to zero mean along feature 0.
        assert torch.allclose(ctx.train_acts[7][:, 0].mean(), torch.tensor(0.0), atol=1e-6)
        # Val transformed by train stats, not val stats.
        expected_val = (val[0, 0] - 2.0) / train[:, 0].std()
        assert ctx.val_acts[7][0, 0].item() == pytest.approx(expected_val.item(), abs=1e-5)


# --- Probe.with_metadata (used by Finalize) ------------------------------


class TestWithMetadata:
    """Direct guard on ``Probe.with_metadata`` since Finalize depends on it."""

    def test_with_metadata_preserves_state_dict(self) -> None:
        from rhscope.metadata import ProbeMetadata

        base_meta = ProbeMetadata(
            base_model="fake/model",
            layer=3,
            pooling="last_token",
            probe_type="dom",
            category="general",
            hidden_dim=4,
        )
        probe = DoMProbe(metadata=base_meta)
        probe.fit(torch.randn(16, 4) + 2.0, torch.randn(16, 4) - 2.0)
        original_state = probe.state_dict()

        new_meta = ProbeMetadata(
            base_model="fake/model",
            layer=3,
            pooling="last_token",
            probe_type="dom",
            category="general",
            hidden_dim=4,
            val_auroc=0.95,
            training_data_hash="deadbeef",
        )
        new_probe = probe.with_metadata(new_meta)

        assert new_probe is not probe
        assert new_probe.metadata.val_auroc == 0.95
        assert new_probe.metadata.training_data_hash == "deadbeef"
        # State dict round-trips byte-for-byte.
        new_state = new_probe.state_dict()
        assert set(new_state) == set(original_state)
        for k, v in new_state.items():
            assert torch.equal(v, original_state[k])

    def test_with_metadata_rejects_type_mismatch(self) -> None:
        from rhscope.metadata import ProbeMetadata

        probe = DoMProbe(
            metadata=ProbeMetadata(
                base_model="m",
                layer=3,
                pooling="last_token",
                probe_type="dom",
                category="general",
                hidden_dim=4,
            )
        )
        wrong = ProbeMetadata(
            base_model="m",
            layer=3,
            pooling="last_token",
            probe_type="logistic",
            category="general",
            hidden_dim=4,
        )
        with pytest.raises(ValueError, match="Cannot attach"):
            probe.with_metadata(wrong)
