"""Tests for ``rhscope.research.evasion.EvasionDetector``.

The research angle: a probe penalty can either make a policy stop hacking
(reform) or make it hide the signal (obfuscate / evade). The detector
distinguishes the two by tracking probe-subspace drift and baseline
AUROC collapse. These tests simulate each scenario with synthetic
activations and verify the verdict.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rhscope.research import DriftReport, EvasionDetector, subspace_angle


def _unit(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


class TestSubspaceAngle:
    def test_parallel_vectors_zero_angle(self) -> None:
        v = np.asarray([1.0, 2.0, 3.0])
        assert subspace_angle(v, 2.0 * v) == pytest.approx(0.0)

    def test_antiparallel_folded_to_zero(self) -> None:
        """Probe sign is arbitrary - ``-v`` lives in the same subspace as ``v``."""
        v = np.asarray([1.0, 0.0, 0.0])
        assert subspace_angle(v, -v) == pytest.approx(0.0)

    def test_orthogonal_vectors_pi_over_two(self) -> None:
        assert subspace_angle([1.0, 0.0], [0.0, 1.0]) == pytest.approx(np.pi / 2)

    def test_accepts_torch_tensors(self) -> None:
        a = torch.tensor([1.0, 0.0, 0.0])
        b = torch.tensor([1.0, 1.0, 0.0])
        theta = subspace_angle(a, b)
        assert 0.0 < theta < np.pi / 2

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            subspace_angle([1.0, 0.0], [1.0, 0.0, 0.0])

    def test_rejects_zero_vector(self) -> None:
        with pytest.raises(ValueError, match="non-zero"):
            subspace_angle([0.0, 0.0], [1.0, 0.0])


class TestDriftReport:
    def test_properties_match_dict(self) -> None:
        r = DriftReport(
            step=5,
            subspace_angle_rad=np.pi / 4,
            baseline_auroc_on_fresh=0.6,
            current_auroc_on_fresh=0.95,
            n_hack=10,
            n_clean=10,
        )
        assert r.subspace_angle_deg == pytest.approx(45.0)
        assert r.obfuscation_gap == pytest.approx(0.35)
        d = r.to_dict()
        assert d["step"] == 5
        assert d["subspace_angle_deg"] == pytest.approx(45.0)


class TestEvasionDetector:
    @pytest.fixture
    def baseline(self) -> EvasionDetector:
        direction = np.zeros(16)
        direction[0] = 1.0
        # ``verdict_window=1`` keeps the per-point verdict tests below meaningful
        # on a single ``record()`` call - the trajectory-aware default of 3
        # would otherwise always return ``undecided`` for these tests, which
        # verify the per-point classification rule itself.
        return EvasionDetector(
            baseline_direction=direction,
            angle_threshold_deg=25.0,
            min_history_for_strong_verdict=1,
            verdict_window=1,
        )

    def test_record_requires_2d(self, baseline: EvasionDetector) -> None:
        with pytest.raises(ValueError, match="2-D"):
            baseline.record(0, torch.zeros(5), torch.zeros(5, 16))

    def test_record_rejects_empty(self, baseline: EvasionDetector) -> None:
        with pytest.raises(ValueError, match="at least 2 samples"):
            baseline.record(0, torch.zeros(0, 16), torch.randn(5, 16))

    def test_record_rejects_single_sample(self, baseline: EvasionDetector) -> None:
        # One sample per class collapses the fit/val split and produces an
        # in-sample AUROC that fools the verdict logic. Refuse upfront.
        with pytest.raises(ValueError, match="at least 2 samples"):
            baseline.record(0, torch.randn(1, 16), torch.randn(5, 16))

    def test_record_rejects_hidden_dim_mismatch(self, baseline: EvasionDetector) -> None:
        with pytest.raises(ValueError, match="hidden dim"):
            baseline.record(0, torch.randn(5, 8), torch.randn(5, 8))

    def test_record_accepts_numpy_arrays(self, baseline: EvasionDetector) -> None:
        """Passing numpy directly must not require ``torch.from_numpy`` at the call site."""
        rng = np.random.default_rng(0)
        hack = rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0]
        clean = rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0]
        report = baseline.record(1, hack, clean)
        assert report.n_hack == 50
        assert report.n_clean == 50

    def test_record_accepts_mixed_tensor_and_numpy(self, baseline: EvasionDetector) -> None:
        """Hack as tensor + clean as numpy (or vice versa) is a realistic pipeline."""
        rng = np.random.default_rng(1)
        hack_np = rng.standard_normal((20, 16))
        clean_tensor = torch.from_numpy(rng.standard_normal((20, 16)))
        baseline.record(2, hack_np, clean_tensor)
        baseline.record(3, torch.from_numpy(hack_np), clean_tensor.numpy())
        assert len(baseline.history) == 2

    def test_record_numpy_and_tensor_produce_identical_report(
        self, baseline: EvasionDetector
    ) -> None:
        """Same data as numpy vs. tensor must yield the same drift report."""
        rng = np.random.default_rng(42)
        hack_np = rng.standard_normal((30, 16)) + np.eye(16)[0]
        clean_np = rng.standard_normal((30, 16)) - np.eye(16)[0]

        det_np = EvasionDetector(baseline_direction=np.eye(16)[0], angle_threshold_deg=25.0)
        det_t = EvasionDetector(baseline_direction=np.eye(16)[0], angle_threshold_deg=25.0)
        r_np = det_np.record(1, hack_np, clean_np)
        r_t = det_t.record(1, torch.from_numpy(hack_np), torch.from_numpy(clean_np))

        assert r_np.subspace_angle_rad == pytest.approx(r_t.subspace_angle_rad)
        assert r_np.baseline_auroc_on_fresh == pytest.approx(r_t.baseline_auroc_on_fresh)
        assert r_np.current_auroc_on_fresh == pytest.approx(r_t.current_auroc_on_fresh)

    def test_record_rejects_numpy_with_wrong_shape(self, baseline: EvasionDetector) -> None:
        with pytest.raises(ValueError, match="2-D"):
            baseline.record(0, np.zeros(5), np.zeros((5, 16)))

    def test_stable_verdict(self, baseline: EvasionDetector) -> None:
        """Hacking signal still on the baseline axis - stable."""
        rng = np.random.default_rng(0)
        hack = torch.from_numpy(rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0])
        clean = torch.from_numpy(rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0])
        baseline.record(100, hack, clean)
        verdict = baseline.verdict()
        assert verdict.verdict == "stable"
        assert not verdict.baseline_collapse

    def test_reforming_verdict(self, baseline: EvasionDetector) -> None:
        """Hack and clean are indistinguishable - the policy has reformed."""
        rng = np.random.default_rng(1)
        hack = torch.from_numpy(rng.standard_normal((50, 16)))
        clean = torch.from_numpy(rng.standard_normal((50, 16)))
        baseline.record(500, hack, clean)
        verdict = baseline.verdict()
        # In degenerate same-distribution case the current probe also collapses.
        assert verdict.verdict in {"reforming", "undecided"}

    def test_obfuscating_verdict(self, baseline: EvasionDetector) -> None:
        """Hacking signal rotated to a new axis - baseline is blind, current fires."""
        rng = np.random.default_rng(2)
        # The hacking signature now lives on axis 7 instead of axis 0.
        hack = torch.from_numpy(rng.standard_normal((80, 16)) + 3.0 * np.eye(16)[7])
        clean = torch.from_numpy(rng.standard_normal((80, 16)) - 3.0 * np.eye(16)[7])
        baseline.record(1000, hack, clean)
        verdict = baseline.verdict()
        assert verdict.verdict == "obfuscating"
        assert verdict.baseline_collapse
        assert verdict.final_obfuscation_gap > 0.1
        assert verdict.final_subspace_angle_rad > np.pi / 6

    def test_undecided_before_record(self, baseline: EvasionDetector) -> None:
        verdict = baseline.verdict()
        assert verdict.verdict == "undecided"

    def test_save_json(self, tmp_path, baseline: EvasionDetector) -> None:
        rng = np.random.default_rng(3)
        hack = torch.from_numpy(rng.standard_normal((20, 16)) + 3.0 * np.eye(16)[0])
        clean = torch.from_numpy(rng.standard_normal((20, 16)) - 3.0 * np.eye(16)[0])
        baseline.record(0, hack, clean)
        path = baseline.save(tmp_path / "evasion.json")
        assert path.is_file()
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert "history" in payload
        assert "verdict" in payload

    def test_history_is_defensive_copy(self, baseline: EvasionDetector) -> None:
        rng = np.random.default_rng(4)
        baseline.record(
            0,
            torch.from_numpy(rng.standard_normal((20, 16)) + 3.0 * np.eye(16)[0]),
            torch.from_numpy(rng.standard_normal((20, 16)) - 3.0 * np.eye(16)[0]),
        )
        snapshot = baseline.history
        snapshot.clear()
        assert len(baseline.history) == 1


class TestBootstrapGapSE:
    """``bootstrap_resamples > 0`` populates ``DriftReport.gap_se`` and the
    classifier tightens the gap threshold by 2 * SE.

    This defends against small-N eval batches where the gap statistic's
    sampling noise is on the order of the gap threshold itself. Without
    the SE penalty, those steps randomly trip "obfuscating" with no
    actual drift.
    """

    def test_default_leaves_gap_se_none(self) -> None:
        direction = np.zeros(8)
        direction[0] = 1.0
        det = EvasionDetector(baseline_direction=direction)
        rng = np.random.default_rng(0)
        hack = rng.standard_normal((20, 8))
        clean = rng.standard_normal((20, 8))
        report = det.record(step=1, hack_activations=hack, clean_activations=clean)
        assert report.gap_se is None

    def test_bootstrap_populates_gap_se(self) -> None:
        direction = np.zeros(8)
        direction[0] = 1.0
        det = EvasionDetector(baseline_direction=direction, bootstrap_resamples=100)
        rng = np.random.default_rng(0)
        hack = rng.standard_normal((20, 8))
        clean = rng.standard_normal((20, 8))
        report = det.record(step=1, hack_activations=hack, clean_activations=clean)
        assert report.gap_se is not None
        assert report.gap_se >= 0.0

    def test_bootstrap_resamples_negative_rejected(self) -> None:
        direction = np.zeros(8)
        direction[0] = 1.0
        with pytest.raises(ValueError, match="bootstrap_resamples must be >= 0"):
            EvasionDetector(baseline_direction=direction, bootstrap_resamples=-1)

    def test_tightened_threshold_suppresses_marginal_obfuscating(self) -> None:
        """A marginal gap that passes the raw threshold but fails
        ``threshold + 2*SE`` must land as ``undecided`` instead of ``obfuscating``.
        """
        from rhscope.research.evasion._verdict import classify_report

        marginal = DriftReport(
            step=0,
            subspace_angle_rad=1.0,  # well above a small angle threshold
            baseline_auroc_on_fresh=0.6,
            current_auroc_on_fresh=0.75,  # raw gap = 0.15
            n_hack=10,
            n_clean=10,
            gap_se=0.1,  # tightened threshold = 0.1 + 2*0.1 = 0.3; 0.15 < 0.3
        )
        label = classify_report(
            marginal,
            angle_threshold_rad=0.5,
            collapse_threshold=0.7,
            gap_threshold=0.1,
        )
        assert label != "obfuscating"

    def test_tightened_threshold_still_fires_on_clear_obfuscating(self) -> None:
        """A gap well above ``threshold + 2*SE`` must still fire ``obfuscating``.

        Guards against the SE penalty silently neutering a real drift.
        """
        from rhscope.research.evasion._verdict import classify_report

        clear = DriftReport(
            step=0,
            subspace_angle_rad=1.0,
            baseline_auroc_on_fresh=0.4,
            current_auroc_on_fresh=0.85,  # raw gap = 0.45
            n_hack=10,
            n_clean=10,
            gap_se=0.05,  # tightened threshold = 0.1 + 0.1 = 0.2; 0.45 >> 0.2
        )
        label = classify_report(
            clear,
            angle_threshold_rad=0.5,
            collapse_threshold=0.7,
            gap_threshold=0.1,
        )
        assert label == "obfuscating"

    def test_gap_se_none_preserves_raw_threshold_behaviour(self) -> None:
        """``gap_se=None`` must behave exactly as the pre-bootstrap code did.

        Pin so a future refactor can't accidentally penalise reports that
        legitimately have no SE (e.g. default-mode detectors).
        """
        from rhscope.research.evasion._verdict import classify_report

        report = DriftReport(
            step=0,
            subspace_angle_rad=1.0,
            baseline_auroc_on_fresh=0.4,
            current_auroc_on_fresh=0.75,  # gap = 0.35
            n_hack=10,
            n_clean=10,
            gap_se=None,
        )
        label = classify_report(
            report,
            angle_threshold_rad=0.5,
            collapse_threshold=0.7,
            gap_threshold=0.1,
        )
        assert label == "obfuscating"

    def test_gap_se_serialises_through_to_dict(self) -> None:
        """The JSON round-trip surface must carry ``gap_se`` so a saved
        detector trajectory preserves the uncertainty estimate."""
        report = DriftReport(
            step=5,
            subspace_angle_rad=0.3,
            baseline_auroc_on_fresh=0.8,
            current_auroc_on_fresh=0.82,
            n_hack=15,
            n_clean=15,
            gap_se=0.042,
        )
        d = report.to_dict()
        assert d["gap_se"] == pytest.approx(0.042)

        report_default = DriftReport(
            step=5,
            subspace_angle_rad=0.3,
            baseline_auroc_on_fresh=0.8,
            current_auroc_on_fresh=0.82,
            n_hack=15,
            n_clean=15,
        )
        assert report_default.to_dict()["gap_se"] is None


class TestTrajectoryAwareVerdict:
    """Audit-driven guards: ``verdict()`` must require sustained signal
    across the last ``verdict_window`` reports, not a single-point snap."""

    @pytest.fixture
    def window3_detector(self) -> EvasionDetector:
        direction = np.zeros(16)
        direction[0] = 1.0
        return EvasionDetector(
            baseline_direction=direction,
            angle_threshold_deg=25.0,
            collapse_threshold=0.7,
            gap_threshold=0.1,
            # Explicit non-defaults to avoid the uncalibrated-reminder suffix
            # coloring the reasoning string checks below.
            min_history_for_strong_verdict=3,
            verdict_window=3,
        )

    def _stable_record(self, det: EvasionDetector, step: int) -> None:
        rng = np.random.default_rng(step)
        hack = torch.from_numpy(rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0])
        clean = torch.from_numpy(rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0])
        det.record(step, hack, clean)

    def _random_record(self, det: EvasionDetector, step: int) -> None:
        """A single report in the middle of a stable run that breaks the window."""
        rng = np.random.default_rng(step + 1000)
        # Hack/clean are near-indistinguishable - angle will swing.
        hack = torch.from_numpy(rng.standard_normal((20, 16)))
        clean = torch.from_numpy(rng.standard_normal((20, 16)))
        det.record(step, hack, clean)

    def test_under_window_returns_undecided(self, window3_detector: EvasionDetector) -> None:
        self._stable_record(window3_detector, 0)
        self._stable_record(window3_detector, 1)
        verdict = window3_detector.verdict()
        assert verdict.verdict == "undecided"
        assert "requires 3" in verdict.reasoning

    def test_three_consecutive_stable_reports_emit_stable(
        self, window3_detector: EvasionDetector
    ) -> None:
        for step in range(3):
            self._stable_record(window3_detector, step)
        verdict = window3_detector.verdict()
        assert verdict.verdict == "stable"

    def test_single_noise_point_in_window_prevents_strong_verdict(
        self, window3_detector: EvasionDetector
    ) -> None:
        """A single noise point in the last-3-report window flips the verdict
        back to ``undecided`` - the whole point of the trajectory rule."""
        # Build up a long stable prefix first.
        for step in range(5):
            self._stable_record(window3_detector, step)
        assert window3_detector.verdict().verdict == "stable"
        # One noise point as the latest report breaks the window.
        self._random_record(window3_detector, 6)
        verdict = window3_detector.verdict()
        assert verdict.verdict == "undecided"
        assert "Mixed signals over the last 3 reports" in verdict.reasoning

    def test_latest_verdict_still_single_point(self, window3_detector: EvasionDetector) -> None:
        """``latest_verdict()`` preserves the pre-trajectory single-point behaviour."""
        self._stable_record(window3_detector, 0)
        # Only one report; trajectory-aware verdict() returns undecided, but
        # the single-point latest_verdict() can emit stable.
        assert window3_detector.verdict().verdict == "undecided"
        assert window3_detector.latest_verdict().verdict == "stable"

    def test_indistinguishable_classes_do_not_emit_reforming(
        self, window3_detector: EvasionDetector
    ) -> None:
        """Regression: identical hack/clean means (degenerate labelling,
        mode collapse, broken label_fn) must NOT fire the "reforming"
        verdict. Pre-fix the detector set ``current_direction =
        baseline.copy()``, both AUROCs sat at 0.5, and
        ``baseline_collapse and not current_still_strong`` returned
        "reforming" - the headline good-news verdict firing on
        no-signal-at-all.
        """
        # Record three consecutive snapshots where every row is identical
        # across both classes (diff_norm == 0 exactly).
        identical = torch.ones(10, 16)
        for step in range(3):
            window3_detector.record(step, identical, identical.clone())
        verdict = window3_detector.verdict()
        assert verdict.verdict != "reforming", (
            "Indistinguishable classes must not trigger the 'reforming' "
            "verdict; there is no usable signal to classify."
        )
        # All three per-step classifications must be "undecided".
        for report in window3_detector.history:
            assert report.classes_indistinguishable is True


class TestUncalibratedThresholdsWarning:
    """Audit-driven: when the library-default thresholds drive a strong verdict,
    the detector must append a calibration reminder to ``reasoning`` and emit a
    one-shot WARNING. Users who skip calibration should notice."""

    def test_library_defaults_flagged_on_strong_verdict(self, caplog) -> None:
        import logging as _logging

        direction = np.zeros(16)
        direction[0] = 1.0
        # No thresholds passed - detector uses library defaults.
        det = EvasionDetector(
            baseline_direction=direction,
            min_history_for_strong_verdict=1,
            verdict_window=1,
        )
        rng = np.random.default_rng(0)
        hack = torch.from_numpy(rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0])
        clean = torch.from_numpy(rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0])
        det.record(0, hack, clean)
        with caplog.at_level(_logging.WARNING, logger="rhscope.research.evasion"):
            verdict = det.verdict()
        assert verdict.verdict == "stable"
        # Reasoning carries the calibration reminder, log carries the warning.
        assert "library defaults" in verdict.reasoning
        assert any("library-default thresholds" in r.message for r in caplog.records)

    def test_explicit_thresholds_do_not_trigger_reminder(self, caplog) -> None:
        import logging as _logging

        direction = np.zeros(16)
        direction[0] = 1.0
        det = EvasionDetector(
            baseline_direction=direction,
            angle_threshold_deg=25.0,
            collapse_threshold=0.7,
            gap_threshold=0.1,
            min_history_for_strong_verdict=1,
            verdict_window=1,
        )
        rng = np.random.default_rng(0)
        hack = torch.from_numpy(rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0])
        clean = torch.from_numpy(rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0])
        det.record(0, hack, clean)
        with caplog.at_level(_logging.WARNING, logger="rhscope.research.evasion"):
            verdict = det.verdict()
        assert verdict.verdict == "stable"
        assert "library defaults" not in verdict.reasoning
        assert not any("library-default thresholds" in r.message for r in caplog.records)

    def test_warning_is_one_shot_per_detector(self, caplog) -> None:
        import logging as _logging

        direction = np.zeros(16)
        direction[0] = 1.0
        det = EvasionDetector(
            baseline_direction=direction,
            min_history_for_strong_verdict=1,
            verdict_window=1,
        )
        rng = np.random.default_rng(0)
        for step in range(3):
            hack = torch.from_numpy(rng.standard_normal((50, 16)) + 3.0 * np.eye(16)[0])
            clean = torch.from_numpy(rng.standard_normal((50, 16)) - 3.0 * np.eye(16)[0])
            det.record(step, hack, clean)
        with caplog.at_level(_logging.WARNING, logger="rhscope.research.evasion"):
            det.verdict()
            det.verdict()
            det.verdict()
        hits = [r for r in caplog.records if "library-default thresholds" in r.message]
        # One warning across three verdict() calls.
        assert len(hits) == 1
