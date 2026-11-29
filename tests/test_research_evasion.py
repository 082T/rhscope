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
        return EvasionDetector(baseline_direction=direction, angle_threshold_deg=25.0)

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
