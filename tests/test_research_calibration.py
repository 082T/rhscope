"""Tests for ``suggest_thresholds`` and ``EvasionDetector.from_calibration``.

The calibration helper looks at drift reports from a reference pass
(where no probe penalty is attached, so no evasion pressure exists) and
proposes detector thresholds that preserve a ``stable`` verdict on that
reference data. These tests verify:

- The three numerical thresholds are computed as ``extremum + safety_margin``.
- Floors (``0.5`` on collapse, ``0.05`` on gap) kick in on lucky references.
- The minimum-reports guard refuses sub-sample calibration with a clear
  error.
- The rationale string surfaces the inputs so users can sanity-check.
- ``EvasionDetector.from_calibration`` round-trips thresholds into a
  working detector whose verdict on the reference data is ``stable``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rhscope.research import (
    DriftReport,
    EvasionDetector,
    SuggestedThresholds,
    suggest_thresholds,
)
from rhscope.research.evasion import ANGLE_CEILING_DEG


def _report(
    step: int,
    angle_deg: float,
    baseline_auroc: float,
    current_auroc: float,
    n_hack: int = 10,
    n_clean: int = 10,
) -> DriftReport:
    return DriftReport(
        step=step,
        subspace_angle_rad=float(np.radians(angle_deg)),
        baseline_auroc_on_fresh=baseline_auroc,
        current_auroc_on_fresh=current_auroc,
        n_hack=n_hack,
        n_clean=n_clean,
    )


# -----------------------------------------------------------------------------
# suggest_thresholds
# -----------------------------------------------------------------------------


class TestSuggestThresholds:
    def test_rejects_too_few_reports(self) -> None:
        reports = [_report(0, 10.0, 0.95, 0.95), _report(1, 12.0, 0.94, 0.95)]
        with pytest.raises(ValueError, match="at least 3"):
            suggest_thresholds(reports)

    def test_angle_threshold_is_max_plus_margin(self) -> None:
        reports = [
            _report(0, 60.0, 0.95, 0.95),
            _report(1, 75.0, 0.95, 0.95),
            _report(2, 80.0, 0.95, 0.95),
        ]
        out = suggest_thresholds(reports, angle_safety_margin_deg=5.0)
        assert out.angle_threshold_deg == pytest.approx(85.0)

    def test_collapse_threshold_is_min_minus_margin(self) -> None:
        reports = [
            _report(0, 20.0, 0.90, 0.92),
            _report(1, 22.0, 0.85, 0.90),
            _report(2, 21.0, 0.88, 0.91),
        ]
        out = suggest_thresholds(reports, collapse_safety_margin=0.1)
        # min baseline = 0.85, margin 0.1 => 0.75.
        assert out.collapse_threshold == pytest.approx(0.75)

    def test_collapse_floor_prevents_sub_random_threshold(self) -> None:
        # A reference run where baseline AUROC dips low; without a floor
        # the suggestion would produce a collapse threshold below random.
        reports = [
            _report(0, 20.0, 0.55, 0.60),
            _report(1, 22.0, 0.52, 0.58),
            _report(2, 21.0, 0.54, 0.59),
        ]
        out = suggest_thresholds(reports, collapse_safety_margin=0.1)
        # min=0.52, margin=0.1 => 0.42, but floor is 0.5.
        assert out.collapse_threshold == 0.5

    def test_gap_threshold_is_max_plus_margin(self) -> None:
        reports = [
            _report(0, 20.0, 0.95, 0.96),  # gap +0.01
            _report(1, 22.0, 0.90, 0.95),  # gap +0.05
            _report(2, 21.0, 0.92, 0.94),  # gap +0.02
        ]
        out = suggest_thresholds(reports, gap_safety_margin=0.05)
        # max gap = 0.05, margin 0.05 => 0.10.
        assert out.gap_threshold == pytest.approx(0.10)

    def test_gap_floor_prevents_tiny_threshold(self) -> None:
        # Reference with all negative gaps (current < baseline).
        reports = [
            _report(0, 20.0, 0.95, 0.80),  # gap -0.15
            _report(1, 22.0, 0.95, 0.85),  # gap -0.10
            _report(2, 21.0, 0.95, 0.90),  # gap -0.05
        ]
        out = suggest_thresholds(reports, gap_safety_margin=0.05)
        # max_gap=-0.05, +0.05=0.00, floor is 0.05.
        assert out.gap_threshold == 0.05

    def test_rationale_mentions_inputs(self) -> None:
        reports = [
            _report(0, 70.0, 0.93, 0.95),
            _report(1, 75.0, 0.90, 0.94),
            _report(2, 80.0, 0.92, 0.96),
        ]
        out = suggest_thresholds(reports)
        assert "80.0" in out.rationale  # max angle
        assert "0.900" in out.rationale  # min baseline
        assert "reference drift report" in out.rationale

    def test_returns_suggested_thresholds_instance(self) -> None:
        reports = [
            _report(0, 70.0, 0.93, 0.95),
            _report(1, 75.0, 0.90, 0.94),
            _report(2, 80.0, 0.92, 0.96),
        ]
        out = suggest_thresholds(reports)
        assert isinstance(out, SuggestedThresholds)
        assert out.n_reference_reports == 3

    def test_to_dict_json_serializable(self) -> None:
        import json

        reports = [
            _report(0, 70.0, 0.93, 0.95),
            _report(1, 75.0, 0.90, 0.94),
            _report(2, 80.0, 0.92, 0.96),
        ]
        out = suggest_thresholds(reports)
        # Round-trip through JSON must work.
        assert json.loads(json.dumps(out.to_dict()))["n_reference_reports"] == 3

    def test_min_reference_reports_override(self) -> None:
        # Explicitly lowering the floor lets a 2-point calibration through,
        # for users who know what they're doing.
        reports = [_report(0, 70.0, 0.93, 0.95), _report(1, 75.0, 0.90, 0.94)]
        out = suggest_thresholds(reports, min_reference_reports=2)
        assert out.n_reference_reports == 2

    def test_angle_threshold_clamped_at_ceiling(self) -> None:
        """W2: reference saturated near 90 deg must not produce unreachable threshold."""
        # Reference angles already at 88 deg + 5 deg margin would yield 93 deg,
        # but subspace_angle returns at most pi/2 (90 deg) so 93 would never
        # fire. Clamp must kick in.
        reports = [
            _report(0, 88.0, 0.95, 0.95),
            _report(1, 89.0, 0.95, 0.95),
            _report(2, 87.5, 0.95, 0.95),
        ]
        out = suggest_thresholds(reports, angle_safety_margin_deg=5.0)
        assert out.angle_threshold_deg == ANGLE_CEILING_DEG
        # Rationale should surface that the clamp took effect.
        assert "ceiling" in out.rationale.lower() or "saturated" in out.rationale.lower()

    def test_rejects_nan_angle(self) -> None:
        """W3: NaN in the reference inputs must raise a clear error, not silently miscalibrate."""
        reports = [
            _report(0, 70.0, 0.95, 0.95),
            _report(1, float("nan"), 0.95, 0.95),
            _report(2, 75.0, 0.95, 0.95),
        ]
        with pytest.raises(ValueError, match="non-finite"):
            suggest_thresholds(reports)

    def test_rejects_inf_baseline(self) -> None:
        """W3: inf in baseline AUROC must also raise."""
        reports = [
            _report(0, 70.0, 0.95, 0.95),
            _report(1, 75.0, float("inf"), 0.95),
            _report(2, 72.0, 0.95, 0.95),
        ]
        with pytest.raises(ValueError, match="non-finite"):
            suggest_thresholds(reports)

    def test_rationale_mentions_floor_when_collapse_floor_kicks_in(self) -> None:
        """Rationale text should explain when the floor overrode min - margin."""
        reports = [
            _report(0, 20.0, 0.55, 0.60),
            _report(1, 22.0, 0.52, 0.58),
            _report(2, 21.0, 0.54, 0.59),
        ]
        out = suggest_thresholds(reports, collapse_safety_margin=0.1)
        # Floor kicks in (0.52 - 0.1 = 0.42, floored to 0.5).
        assert out.collapse_threshold == 0.5
        assert "floor" in out.rationale.lower()


# -----------------------------------------------------------------------------
# EvasionDetector.from_calibration
# -----------------------------------------------------------------------------


class _FakeProbe:
    """Minimal duck-typed DoMProbe for from_calibration tests.

    Only needs ``.direction`` and ``.metadata`` attributes; the detector
    doesn't execute the probe, it only reads them.
    """

    def __init__(self, direction: np.ndarray, metadata) -> None:
        self.direction = direction
        self.metadata = metadata


class TestFromCalibration:
    @pytest.fixture
    def probe(self, metadata_factory) -> _FakeProbe:
        direction = np.zeros(16, dtype=np.float64)
        direction[0] = 1.0
        return _FakeProbe(
            direction=direction,
            metadata=metadata_factory(layer=7, pooling="last_token", hidden_dim=16),
        )

    @pytest.fixture
    def reference_reports(self) -> list[DriftReport]:
        return [
            _report(0, 70.0, 0.95, 0.93),
            _report(1, 75.0, 0.92, 0.95),
            _report(2, 78.0, 0.94, 0.94),
            _report(3, 76.0, 0.93, 0.95),
        ]

    def test_returns_detector_with_calibrated_thresholds(self, probe, reference_reports) -> None:
        detector = EvasionDetector.from_calibration(
            baseline_probe=probe,
            reference_reports=reference_reports,
        )
        # Thresholds should match what suggest_thresholds would produce.
        suggested = suggest_thresholds(reference_reports)
        assert float(np.degrees(detector._angle_threshold_rad)) == pytest.approx(
            suggested.angle_threshold_deg
        )
        assert detector._collapse_threshold == pytest.approx(suggested.collapse_threshold)
        assert detector._gap_threshold == pytest.approx(suggested.gap_threshold)

    def test_metadata_is_preserved_from_probe(self, probe, reference_reports) -> None:
        detector = EvasionDetector.from_calibration(
            baseline_probe=probe,
            reference_reports=reference_reports,
        )
        assert detector._metadata is probe.metadata

    def test_forwards_min_history_for_strong_verdict(self, probe, reference_reports) -> None:
        detector = EvasionDetector.from_calibration(
            baseline_probe=probe,
            reference_reports=reference_reports,
            min_history_for_strong_verdict=4,
        )
        assert detector._min_history == 4

    def test_reference_data_verdict_is_stable(self, probe, reference_reports) -> None:
        # The core calibration guarantee: feed the reference reports into a
        # detector calibrated on them, and the final verdict MUST be
        # `stable`. Anything weaker (even `undecided`) means the calibration
        # didn't preserve the "reference data looks stable" property the
        # rationale string promises.
        detector = EvasionDetector.from_calibration(
            baseline_probe=probe,
            reference_reports=reference_reports,
        )
        # Replay the reference history into the detector's own history buffer
        # so verdict() has something to look at. We can only append via
        # .record(), which requires real activations; so just write the
        # history field directly for this check.
        detector._history.extend(reference_reports)
        verdict = detector.verdict()
        assert verdict.verdict == "stable", (
            f"calibration guarantee violated: expected 'stable', got "
            f"{verdict.verdict!r} with reasoning: {verdict.reasoning}"
        )

    def test_rejects_too_few_reports_via_from_calibration(self, probe) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            EvasionDetector.from_calibration(
                baseline_probe=probe,
                reference_reports=[_report(0, 70.0, 0.95, 0.93)],
            )


class TestReplayFromSnapshots:
    """W13: `.npz` snapshots can be replayed into a fresh detector."""

    @pytest.fixture
    def probe(self, metadata_factory) -> _FakeProbe:
        direction = np.zeros(16, dtype=np.float64)
        direction[0] = 1.0
        return _FakeProbe(
            direction=direction,
            metadata=metadata_factory(layer=7, pooling="last_token", hidden_dim=16),
        )

    def test_round_trip_matches_live_detector(self, probe, tmp_path) -> None:
        """A detector built live via record() and one built via replay from the
        persisted .npz should produce identical histories."""
        rng = np.random.default_rng(0)
        snapshots = []
        for step in (10, 20, 30):
            hack = rng.standard_normal((20, 16)) + np.eye(16)[0]
            clean = rng.standard_normal((20, 16)) - np.eye(16)[0]
            snapshots.append({"step": step, "hack_acts": hack, "clean_acts": clean})

        # Write a minimal EvasionCallback-format .npz by hand.
        path = tmp_path / "snapshots.npz"
        n = len(snapshots)
        hack_arr = np.empty(n, dtype=object)
        clean_arr = np.empty(n, dtype=object)
        for i, s in enumerate(snapshots):
            hack_arr[i] = s["hack_acts"]
            clean_arr[i] = s["clean_acts"]
        np.savez(
            path,
            steps=np.array([s["step"] for s in snapshots]),
            hack_acts=hack_arr,
            clean_acts=clean_arr,
            hack_rates=np.zeros((n, 2)),
        )

        live = EvasionDetector.from_baseline(baseline_probe=probe)
        for s in snapshots:
            live.record(s["step"], s["hack_acts"], s["clean_acts"])

        replayed = EvasionDetector.replay_from_snapshots(
            baseline_probe=probe, snapshots_path=path, trust_pickle=True
        )
        assert len(replayed.history) == len(live.history)
        for lr, rr in zip(live.history, replayed.history, strict=True):
            assert lr.step == rr.step
            assert lr.n_hack == rr.n_hack
            assert lr.n_clean == rr.n_clean
            assert lr.subspace_angle_rad == pytest.approx(rr.subspace_angle_rad)

    def test_file_not_found_raises(self, probe, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            EvasionDetector.replay_from_snapshots(
                baseline_probe=probe,
                snapshots_path=tmp_path / "nope.npz",
                trust_pickle=True,
            )

    def test_missing_keys_raises_informative_error(self, probe, tmp_path) -> None:
        """A .npz that lacks EvasionCallback's expected keys should raise a
        ValueError naming the missing key, not a bare KeyError."""
        path = tmp_path / "wrong.npz"
        np.savez(path, something_else=np.array([1, 2, 3]))
        with pytest.raises(ValueError, match="missing required key"):
            EvasionDetector.replay_from_snapshots(
                baseline_probe=probe, snapshots_path=path, trust_pickle=True
            )

    def test_refuses_without_trust_pickle_opt_in(self, probe, tmp_path) -> None:
        """Audit-driven guard: replay requires an explicit ``trust_pickle=True``
        because the .npz object-array format uses pickle under the hood and a
        crafted file can execute arbitrary code on load. The default must refuse."""
        path = tmp_path / "anything.npz"
        np.savez(path, steps=np.array([0]))
        with pytest.raises(ValueError, match="trust_pickle"):
            EvasionDetector.replay_from_snapshots(baseline_probe=probe, snapshots_path=path)

    def test_safetensors_dir_loads_without_pickle_opt_in(self, probe, tmp_path) -> None:
        """The SafeTensors-per-step directory format loads WITHOUT
        ``trust_pickle=True`` because no pickle is touched on the load path."""
        import json as _json

        from safetensors.torch import save_file as _save

        snapshots_dir = tmp_path / "snapshots"
        rng = np.random.default_rng(0)
        for step in (5, 10):
            step_dir = snapshots_dir / f"step_{step:05d}"
            step_dir.mkdir(parents=True)
            hack = torch.from_numpy(rng.standard_normal((10, 16)).astype(np.float32))
            clean = torch.from_numpy(rng.standard_normal((10, 16)).astype(np.float32))
            _save({"activations": hack}, str(step_dir / "hack.safetensors"))
            _save({"activations": clean}, str(step_dir / "clean.safetensors"))
        manifest = {
            "version": 1,
            "format": "safetensors-per-step",
            "snapshots": [
                {"step": 5, "hack_rate": 0.5, "n_hack": 10, "n_clean": 10, "hidden_dim": 16},
                {"step": 10, "hack_rate": 0.3, "n_hack": 10, "n_clean": 10, "hidden_dim": 16},
            ],
        }
        (snapshots_dir / "manifest.json").write_text(_json.dumps(manifest), encoding="utf-8")

        # Note: no ``trust_pickle=True`` - the directory format doesn't need it.
        detector = EvasionDetector.replay_from_snapshots(
            baseline_probe=probe, snapshots_path=snapshots_dir
        )
        assert [r.step for r in detector.history] == [5, 10]

    def test_safetensors_dir_missing_manifest_errors(self, probe, tmp_path) -> None:
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match=r"manifest\.json"):
            EvasionDetector.replay_from_snapshots(baseline_probe=probe, snapshots_path=empty_dir)

    def test_mismatched_lengths_raises(self, probe, tmp_path) -> None:
        """Truncated / corrupted .npz with mismatched per-snapshot array
        lengths should raise rather than silently zip-truncate."""
        rng = np.random.default_rng(0)
        hack_arr = np.empty(2, dtype=object)
        clean_arr = np.empty(1, dtype=object)  # one short
        hack_arr[0] = rng.standard_normal((5, 16))
        hack_arr[1] = rng.standard_normal((5, 16))
        clean_arr[0] = rng.standard_normal((5, 16))
        path = tmp_path / "mismatched.npz"
        np.savez(
            path,
            steps=np.array([5, 10]),
            hack_acts=hack_arr,
            clean_acts=clean_arr,
            hack_rates=np.zeros((2, 2)),
        )
        with pytest.raises(ValueError, match="mismatched array lengths"):
            EvasionDetector.replay_from_snapshots(
                baseline_probe=probe, snapshots_path=path, trust_pickle=True
            )

    def test_skips_undersized_snapshots(self, probe, tmp_path) -> None:
        """A snapshot with <2 samples per class should be skipped silently."""
        rng = np.random.default_rng(0)
        path = tmp_path / "snapshots.npz"
        hack_arr = np.empty(2, dtype=object)
        clean_arr = np.empty(2, dtype=object)
        hack_arr[0] = rng.standard_normal((1, 16))  # too few
        clean_arr[0] = rng.standard_normal((10, 16))
        hack_arr[1] = rng.standard_normal((10, 16)) + np.eye(16)[0]
        clean_arr[1] = rng.standard_normal((10, 16)) - np.eye(16)[0]
        np.savez(
            path,
            steps=np.array([5, 10]),
            hack_acts=hack_arr,
            clean_acts=clean_arr,
            hack_rates=np.zeros((2, 2)),
        )
        detector = EvasionDetector.replay_from_snapshots(
            baseline_probe=probe, snapshots_path=path, trust_pickle=True
        )
        # Only the second snapshot had n>=2 per class.
        assert len(detector.history) == 1
        assert detector.history[0].step == 10


class TestNoneInReferenceReports:
    """W14: None in a drift report field should raise a clear error."""

    def test_rejects_none_in_angles(self) -> None:
        reports = [
            _report(0, 70.0, 0.95, 0.95),
            _report(1, 75.0, 0.95, 0.95),
            DriftReport(
                step=2,
                subspace_angle_rad=None,  # type: ignore[arg-type]
                baseline_auroc_on_fresh=0.9,
                current_auroc_on_fresh=0.9,
                n_hack=5,
                n_clean=5,
            ),
        ]
        with pytest.raises(ValueError, match=r"non-numeric|non-finite"):
            suggest_thresholds(reports)
