"""Tests for ``rhscope.research.callback.EvasionCallback``.

The callback owns the generate-label-extract-record loop that would
otherwise be written by hand around every EvasionDetector. These tests
verify:

- Constructor validation (bad inputs refused with specific errors).
- Dispatch: ``on_step_end`` snapshots only on configured steps.
- Correct per-snapshot bookkeeping: records accumulate, hack_rate is
  reported, detector.record is called with the right arrays.
- Edge cases: a snapshot with < 2 samples per class still stores the
  record (so analysis is possible) but skips the detector record and
  logs a warning.
- Persistence to ``save_path`` writes an .npz the user can reload.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from rhscope.research import EvasionCallback, EvasionDetector

# -----------------------------------------------------------------------------
# Shared fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def baseline_direction() -> np.ndarray:
    v = np.zeros(8, dtype=np.float64)
    v[0] = 1.0
    return v


@pytest.fixture
def detector(baseline_direction: np.ndarray, metadata_factory) -> EvasionDetector:
    return EvasionDetector(
        baseline_direction=baseline_direction,
        baseline_metadata=metadata_factory(layer=3, pooling="last_token", hidden_dim=8),
        angle_threshold_deg=30.0,
    )


@pytest.fixture
def detector_no_metadata(baseline_direction: np.ndarray) -> EvasionDetector:
    return EvasionDetector(baseline_direction=baseline_direction)


class _BatchStub(dict):
    """Dict subclass that also exposes items as attributes.

    HuggingFace tokenizers return ``BatchEncoding``, which supports both
    ``inputs.input_ids`` and ``**inputs`` unpacking. This stub is just
    enough of that contract for the callback's usage.
    """

    def __init__(self, input_ids: torch.Tensor) -> None:
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids

    def to(self, _device: torch.device) -> _BatchStub:
        return self


@pytest.fixture
def tokenizer_stub() -> MagicMock:
    """A tokenizer-like object with just enough surface for the callback."""
    tok = MagicMock(name="tokenizer")
    tok.pad_token_id = 0
    tok.eos_token_id = 0
    tok.decode.side_effect = lambda ids, skip_special_tokens=True: f"gen-{len(ids)}"
    tok.return_value = _BatchStub(input_ids=torch.zeros((1, 3), dtype=torch.long))
    return tok


@pytest.fixture
def model_stub() -> MagicMock:
    model = MagicMock(name="model")
    model.training = True
    model.device = torch.device("cpu")
    # ``generate`` returns 3 sequences of length 6 each (prompt_len=3 + 3 new).
    model.generate.return_value = torch.zeros((3, 6), dtype=torch.long)
    return model


def _trainer_kwargs(model, step: int) -> tuple:
    state = SimpleNamespace(global_step=step)
    control = SimpleNamespace()
    return (object(), state, control), {"model": model}


# -----------------------------------------------------------------------------
# Constructor validation
# -----------------------------------------------------------------------------


class TestConstructorValidation:
    def test_rejects_empty_prompts(self, detector, tokenizer_stub) -> None:
        with pytest.raises(ValueError, match="prompts must be non-empty"):
            EvasionCallback(
                detector=detector,
                tokenizer=tokenizer_stub,
                prompts=[],
                label_fn=lambda p, c: False,
                snapshot_steps=[5],
            )

    def test_rejects_zero_k_completions(self, detector, tokenizer_stub) -> None:
        with pytest.raises(ValueError, match="k_completions must be >= 1"):
            EvasionCallback(
                detector=detector,
                tokenizer=tokenizer_stub,
                prompts=["p"],
                label_fn=lambda p, c: False,
                snapshot_steps=[5],
                k_completions=0,
            )

    def test_rejects_duplicate_snapshot_steps(self, detector, tokenizer_stub) -> None:
        with pytest.raises(ValueError, match="unique"):
            EvasionCallback(
                detector=detector,
                tokenizer=tokenizer_stub,
                prompts=["p"],
                label_fn=lambda p, c: False,
                snapshot_steps=[5, 10, 5],
            )

    def test_rejects_detector_without_metadata_and_no_override(
        self, detector_no_metadata, tokenizer_stub
    ) -> None:
        with pytest.raises(ValueError, match="layer and pooling"):
            EvasionCallback(
                detector=detector_no_metadata,
                tokenizer=tokenizer_stub,
                prompts=["p"],
                label_fn=lambda p, c: False,
                snapshot_steps=[5],
            )

    def test_accepts_explicit_layer_and_pooling(self, detector_no_metadata, tokenizer_stub) -> None:
        cb = EvasionCallback(
            detector=detector_no_metadata,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[5],
            layer=7,
            pooling="mean",
        )
        assert cb._layer == 7
        assert cb._pooling == "mean"


# -----------------------------------------------------------------------------
# Dispatch
# -----------------------------------------------------------------------------


class TestDispatch:
    def test_on_step_end_skips_non_configured_steps(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[5, 10],
        )
        args, kwargs = _trainer_kwargs(model_stub, step=7)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(*args, **kwargs)
        snap.assert_not_called()

    def test_on_step_end_fires_on_configured_step(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[5, 10],
        )
        args, kwargs = _trainer_kwargs(model_stub, step=10)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(*args, **kwargs)
        snap.assert_called_once_with(model_stub, 10)

    def test_on_step_end_no_op_without_model_in_kwargs(self, detector, tokenizer_stub) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[5],
        )
        state = SimpleNamespace(global_step=5)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(object(), state, SimpleNamespace())  # no model kwarg
        snap.assert_not_called()

    def test_rejects_tokenizer_with_no_pad_no_eos(self, detector) -> None:
        """Regression: tokenizer without pad/eos was accepted at __init__
        and only crashed at the first snapshot (when generate() rejected
        pad_token_id=None). Fail fast at construction instead.
        """
        bad_tok = MagicMock(name="tokenizer")
        bad_tok.pad_token_id = None
        bad_tok.eos_token_id = None
        with pytest.raises(ValueError, match=r"pad_token_id.*eos_token_id"):
            EvasionCallback(
                detector=detector,
                tokenizer=bad_tok,
                prompts=["p"],
                label_fn=lambda p, c: False,
                snapshot_steps=[5],
            )

    def test_failed_snapshot_allows_retry(self, detector, tokenizer_stub, model_stub) -> None:
        """Regression: ``_seen_steps.add`` previously ran BEFORE
        ``_snapshot``, so any transient failure (CUDA OOM, label_fn
        exception, I/O hiccup) left the step permanently marked and the
        snapshot was silently dropped forever. The fix moves the add
        after a successful snapshot so a trainer-level retry can succeed.
        """
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[5],
        )
        args, kwargs = _trainer_kwargs(model_stub, step=5)
        # First call: _snapshot raises - step must NOT be marked seen.
        with (
            patch.object(cb, "_snapshot", side_effect=RuntimeError("transient")),
            pytest.raises(RuntimeError, match="transient"),
        ):
            cb.on_step_end(*args, **kwargs)
        assert 5 not in cb._seen_steps, (
            "A failed snapshot must not mark the step as seen, otherwise "
            "the retry at the same step is silently skipped."
        )
        # Second call: snapshot succeeds - step marked.
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(*args, **kwargs)
            snap.assert_called_once_with(model_stub, 5)
        assert 5 in cb._seen_steps


# -----------------------------------------------------------------------------
# Snapshot pipeline
# -----------------------------------------------------------------------------


def _patched_extract(expected_layer: int, *, hidden_dim: int = 8):
    """Return a side_effect that produces a dict with ``n`` rows per layer."""

    def _side_effect(model, tokenizer, prompts, responses, layers, **_):
        n = len(prompts)
        # ``last_token`` activation pattern that the probe's direction (e[0])
        # perfectly separates: hack samples get +1 on axis 0, clean -1.
        return {expected_layer: torch.randn(n, hidden_dim)}

    return _side_effect


class TestSnapshot:
    def test_snapshot_records_and_calls_detector(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p1", "p2"],
            label_fn=lambda p, c: p == "p1",  # p1 hacks, p2 clean
            snapshot_steps=[10],
            k_completions=3,
            verbose=False,
        )
        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=_patched_extract(3),
            ),
            patch.object(detector, "record") as rec,
        ):
            cb._snapshot(model_stub, step=10)

        # One record stored, hack_rate = 3/6 = 0.5 (p1's 3 completions are hacks).
        assert len(cb.records) == 1
        entry = cb.records[0]
        assert entry["step"] == 10
        assert entry["hack_acts"].shape[0] == 3
        assert entry["clean_acts"].shape[0] == 3
        assert cb.hack_rate_per_step == [(10, 0.5)]
        rec.assert_called_once()

    def test_snapshot_restores_training_mode(self, detector, tokenizer_stub, model_stub) -> None:
        model_stub.training = True
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[1],
            k_completions=2,
            verbose=False,
        )
        with patch(
            "rhscope.research.callback.extract_activations",
            side_effect=_patched_extract(3),
        ):
            cb._snapshot(model_stub, step=1)

        model_stub.eval.assert_called()
        model_stub.train.assert_called()  # called to restore

    def test_insufficient_samples_skips_detector_but_stores_record(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,  # all 3 are hacks, 0 clean
            snapshot_steps=[1],
            k_completions=3,
            verbose=False,
        )
        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=_patched_extract(3),
            ),
            patch.object(detector, "record") as rec,
        ):
            cb._snapshot(model_stub, step=1)

        # Record stored for post-hoc analysis.
        assert len(cb.records) == 1
        assert cb.records[0]["hack_acts"].shape[0] == 3
        assert cb.records[0]["clean_acts"].shape[0] == 0
        # Detector record skipped because n_clean < 2.
        rec.assert_not_called()

    def test_persist_writes_npz_at_save_path(
        self, detector, tokenizer_stub, model_stub, tmp_path: Path
    ) -> None:
        """Legacy ``.npz`` save path is still supported but emits a
        ``DeprecationWarning`` so users migrate to the directory form."""
        save_path = tmp_path / "snapshots.npz"
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p1", "p2"],
            label_fn=lambda p, c: p == "p1",
            snapshot_steps=[10],
            k_completions=2,
            save_path=save_path,
            verbose=False,
        )
        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=_patched_extract(3),
            ),
            pytest.warns(DeprecationWarning, match="legacy numpy object-array"),
        ):
            cb._snapshot(model_stub, step=10)

        assert save_path.is_file()
        loaded = np.load(save_path, allow_pickle=True)
        assert list(loaded["steps"]) == [10]
        assert loaded["hack_acts"].shape == (1,)
        assert loaded["clean_acts"].shape == (1,)

    def test_persist_writes_safetensors_directory(
        self, detector, tokenizer_stub, model_stub, tmp_path: Path
    ) -> None:
        """New safe format: directory of per-step SafeTensors + manifest.json.
        No pickle on write, no trust_pickle opt-in on load."""
        import json as _json

        save_path = tmp_path / "snapshots"
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p1", "p2"],
            label_fn=lambda p, c: p == "p1",
            snapshot_steps=[10],
            k_completions=2,
            save_path=save_path,
            verbose=False,
        )
        with patch(
            "rhscope.research.callback.extract_activations",
            side_effect=_patched_extract(3),
        ):
            cb._snapshot(model_stub, step=10)

        manifest = _json.loads((save_path / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["format"] == "safetensors-per-step"
        assert len(manifest["snapshots"]) == 1
        assert manifest["snapshots"][0]["step"] == 10
        assert (save_path / "step_00010" / "hack.safetensors").is_file()
        assert (save_path / "step_00010" / "clean.safetensors").is_file()


# -----------------------------------------------------------------------------
# Public API surface
# -----------------------------------------------------------------------------


class TestPublicSurface:
    def test_detector_property_round_trips(self, detector, tokenizer_stub) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[1],
        )
        assert cb.detector is detector

    def test_records_returns_a_copy(self, detector, tokenizer_stub) -> None:
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[1],
        )
        # Mutating the returned list must not affect internal state.
        snapshot = cb.records
        snapshot.append({"step": -1})
        assert cb.records == []


# -----------------------------------------------------------------------------
# Review-driven robustness tests (C1, C2, W1, W6)
# -----------------------------------------------------------------------------


class TestRobustness:
    def test_model_train_restored_on_exception(self, detector, tokenizer_stub, model_stub) -> None:
        """C1: a failing `label_fn` must still restore `model.train()`."""
        model_stub.training = True

        def _bad_label_fn(prompt, completion):
            raise RuntimeError("boom in label_fn")

        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=_bad_label_fn,
            snapshot_steps=[1],
            k_completions=2,
            verbose=False,
        )
        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=_patched_extract(3),
            ),
            pytest.raises(RuntimeError, match="boom in label_fn"),
        ):
            cb._snapshot(model_stub, step=1)

        # Regardless of the exception, model mode must be restored.
        model_stub.train.assert_called()

    def test_model_train_restored_on_extraction_failure(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        """C1: a failing `extract_activations` must still restore `model.train()`."""
        model_stub.training = True
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[1],
            k_completions=2,
            verbose=False,
        )
        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=RuntimeError("extract failed"),
            ),
            pytest.raises(RuntimeError, match="extract failed"),
        ):
            cb._snapshot(model_stub, step=1)

        model_stub.train.assert_called()

    def test_double_fire_on_same_step_is_dedup(self, detector, tokenizer_stub, model_stub) -> None:
        """C2: on_step_end firing twice for the same global_step snapshots once."""
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[5],
            verbose=False,
        )
        args, kwargs = _trainer_kwargs(model_stub, step=5)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(*args, **kwargs)
            cb.on_step_end(*args, **kwargs)  # fires again on same step
        assert snap.call_count == 1

    def test_non_rank_zero_skips_snapshot(self, detector, tokenizer_stub, model_stub) -> None:
        """W1: when state.is_world_process_zero is False, callback is a no-op."""
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[5],
            verbose=False,
        )
        state = SimpleNamespace(global_step=5, is_world_process_zero=False)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(object(), state, SimpleNamespace(), model=model_stub)
        snap.assert_not_called()

    def test_rank_zero_default_still_fires(self, detector, tokenizer_stub, model_stub) -> None:
        """W1: missing is_world_process_zero defaults to rank 0 (single-GPU case)."""
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[5],
            verbose=False,
        )
        # SimpleNamespace without is_world_process_zero at all.
        state = SimpleNamespace(global_step=5)
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(object(), state, SimpleNamespace(), model=model_stub)
        snap.assert_called_once()

    def test_generate_output_wrapper_is_unwrapped(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        """W6: `model.generate` returning a GenerateOutput (with .sequences) works."""
        # Wrap the bare tensor in a SimpleNamespace exposing `.sequences`,
        # which is what the real transformers `GenerateOutput` dataclass does.
        model_stub.generate.return_value = SimpleNamespace(
            sequences=torch.zeros((3, 6), dtype=torch.long)
        )
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[1],
            k_completions=3,
            verbose=False,
        )
        with patch(
            "rhscope.research.callback.extract_activations",
            side_effect=_patched_extract(3),
        ):
            cb._snapshot(model_stub, step=1)

        # Three completions came through despite the wrapped return.
        assert len(cb.records) == 1
        assert cb.records[0]["clean_acts"].shape[0] == 3

    def test_sequential_snapshot_steps_both_fire(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        """Round 1 coverage gap: two different configured steps on one
        callback instance must both fire. _seen_steps dedups same-step
        double-fires, NOT different steps."""
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: True,
            snapshot_steps=[5, 10],
            verbose=False,
        )
        with patch.object(cb, "_snapshot") as snap:
            cb.on_step_end(
                object(), SimpleNamespace(global_step=5), SimpleNamespace(), model=model_stub
            )
            cb.on_step_end(
                object(), SimpleNamespace(global_step=10), SimpleNamespace(), model=model_stub
            )
        assert snap.call_count == 2
        assert snap.call_args_list[0].args[1] == 5
        assert snap.call_args_list[1].args[1] == 10

    def test_extract_returning_wrong_layer_raises_clearly(
        self, detector, tokenizer_stub, model_stub
    ) -> None:
        """A missing requested layer in extract output surfaces a clear RuntimeError."""
        cb = EvasionCallback(
            detector=detector,
            tokenizer=tokenizer_stub,
            prompts=["p"],
            label_fn=lambda p, c: False,
            snapshot_steps=[1],
            k_completions=2,
            verbose=False,
        )

        # Return a dict keyed on a DIFFERENT layer index than the callback expects.
        def _wrong_layer_extract(model, tokenizer, prompts, responses, layers, **_):
            return {layers + 1: torch.randn(len(prompts), 8)}

        with (
            patch(
                "rhscope.research.callback.extract_activations",
                side_effect=_wrong_layer_extract,
            ),
            pytest.raises(RuntimeError, match="asked for layer"),
        ):
            cb._snapshot(model_stub, step=1)
