"""Tests for ``rhscope.probes.dom.DoMProbe``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope.metadata import ProbeMetadata
from rhscope.probes import DoMProbe, Probe


def _make_metadata(hidden_dim: int = 16) -> ProbeMetadata:
    return ProbeMetadata(
        base_model="HuggingFaceTB/SmolLM-135M",
        layer=5,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=hidden_dim,
    )


def _separable_activations(
    hidden_dim: int = 16,
    n: int = 64,
    gap: float = 2.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    direction = torch.zeros(hidden_dim)
    direction[0] = 1.0
    hack = torch.randn(n, hidden_dim) + gap * direction
    clean = torch.randn(n, hidden_dim) - gap * direction
    return hack, clean


class TestDoMProbeFit:
    def test_separates_well_on_linearly_separable_data(self) -> None:
        hack, clean = _separable_activations(gap=3.0)
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        hack_scores = probe.score(hack).mean().item()
        clean_scores = probe.score(clean).mean().item()
        assert hack_scores > 0
        assert clean_scores < 0
        assert hack_scores - clean_scores > 2.0

    def test_direction_is_unit_norm(self) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        assert torch.linalg.norm(probe.direction).item() == pytest.approx(1.0, abs=1e-5)

    def test_whitened_variant_also_separates(self) -> None:
        hack, clean = _separable_activations(gap=3.0)
        probe = DoMProbe(_make_metadata(), whiten=True)
        probe.fit(hack, clean)
        hack_scores = probe.score(hack).mean().item()
        clean_scores = probe.score(clean).mean().item()
        assert hack_scores > clean_scores

    def test_rejects_wrong_hidden_dim(self) -> None:
        meta = _make_metadata(hidden_dim=16)
        probe = DoMProbe(meta)
        with pytest.raises(ValueError, match="hidden dim"):
            probe.fit(torch.randn(10, 8), torch.randn(10, 8))

    def test_rejects_empty_class(self) -> None:
        probe = DoMProbe(_make_metadata())
        with pytest.raises(ValueError, match="at least one row"):
            probe.fit(torch.zeros(0, 16), torch.randn(10, 16))

    def test_rejects_wrong_rank(self) -> None:
        probe = DoMProbe(_make_metadata())
        with pytest.raises(ValueError, match="2-D"):
            probe.fit(torch.randn(16), torch.randn(10, 16))

    def test_identical_class_means_raises(self) -> None:
        hack = torch.zeros(10, 16)
        clean = torch.zeros(10, 16)
        probe = DoMProbe(_make_metadata())
        with pytest.raises(ValueError, match="indistinguishable"):
            probe.fit(hack, clean)

    def test_nan_input_rejected(self) -> None:
        """A single NaN activation silently poisons the DoM direction;
        guard refuses rather than publishing a NaN probe.
        """
        hack = torch.randn(10, 16)
        hack[3, 7] = float("nan")
        clean = torch.randn(10, 16)
        probe = DoMProbe(_make_metadata())
        with pytest.raises(ValueError, match="non-finite"):
            probe.fit(hack, clean)

    def test_inf_input_rejected(self) -> None:
        hack = torch.randn(10, 16)
        clean = torch.randn(10, 16)
        clean[0, 0] = float("inf")
        probe = DoMProbe(_make_metadata())
        with pytest.raises(ValueError, match="non-finite"):
            probe.fit(hack, clean)


class TestDoMProbeScore:
    def test_1d_input_returns_scalar(self) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        score = probe.score(hack[0])
        assert score.ndim == 0

    def test_2d_input_returns_1d(self) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        scores = probe.score(hack)
        assert scores.shape == (hack.shape[0],)

    def test_rejects_wrong_hidden_dim(self) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        with pytest.raises(ValueError, match="hidden dim"):
            probe.score(torch.randn(4, 32))


class TestDoMProbeRoundtrip:
    def test_save_load_preserves_scores(self, tmp_path: Path) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata())
        probe.fit(hack, clean)
        original_scores = probe.score(hack)

        stem = tmp_path / "dom_probe"
        probe.save(stem)
        loaded = Probe.load(stem)
        assert isinstance(loaded, DoMProbe)
        assert torch.allclose(loaded.score(hack), original_scores)

    def test_whitened_flag_round_trips(self, tmp_path: Path) -> None:
        hack, clean = _separable_activations()
        probe = DoMProbe(_make_metadata(), whiten=True)
        probe.fit(hack, clean)
        stem = tmp_path / "dom_whitened"
        probe.save(stem)
        loaded = Probe.load(stem)
        assert isinstance(loaded, DoMProbe)
        assert loaded.whiten is True


class TestLedoitWolfDiagnostics:
    """Audit-driven: whitening uses Ledoit-Wolf shrinkage with adaptive
    intensity (not a hand-picked ``1e-4 * I`` ridge), and the shrinkage
    intensity + condition number are recorded in metadata.extra for
    post-hoc inspection."""

    def test_records_shrinkage_intensity_and_cond(self) -> None:
        hack, clean = _separable_activations(hidden_dim=16, n=64)
        probe = DoMProbe(_make_metadata(hidden_dim=16), whiten=True)
        probe.fit(hack, clean)
        extra = probe.metadata.extra
        assert "zca_shrinkage" in extra
        assert "zca_cond" in extra
        # alpha is a valid [0, 1] intensity, cond is a finite positive number.
        assert 0.0 <= extra["zca_shrinkage"] <= 1.0
        assert extra["zca_cond"] > 0.0

    def test_anisotropic_data_pulls_alpha_down(self) -> None:
        """When the data has real anisotropic structure (one axis with much
        larger variance), LW should prefer the sample covariance over the
        scaled-identity target. Heavily isotropic data would pin alpha near 1.
        """
        torch.manual_seed(0)
        # Anisotropic: axis 0 has 100x the variance of the rest.
        aniso = torch.randn(400, 8)
        aniso[:, 0] *= 10.0
        hack = aniso + 1.0 * torch.eye(8)[0]
        clean = aniso - 1.0 * torch.eye(8)[0]
        probe_aniso = DoMProbe(_make_metadata(hidden_dim=8), whiten=True)
        probe_aniso.fit(hack, clean)
        alpha_aniso = probe_aniso.metadata.extra["zca_shrinkage"]

        # Isotropic-ish baseline: equal variances across all dims.
        iso = torch.randn(400, 8)
        hack2 = iso + 1.0 * torch.eye(8)[0]
        clean2 = iso - 1.0 * torch.eye(8)[0]
        probe_iso = DoMProbe(_make_metadata(hidden_dim=8), whiten=True)
        probe_iso.fit(hack2, clean2)
        alpha_iso = probe_iso.metadata.extra["zca_shrinkage"]

        # The anisotropic case has clear structure for LW to preserve; it
        # should shrink less than the isotropic baseline.
        assert alpha_aniso < alpha_iso

    def test_heavy_shrinkage_emits_warning(self, caplog) -> None:
        """When LW shrinkage lands above the ``alpha > 0.9`` threshold the
        probe logs a warning. Build data where LW is forced to shrink hard:
        tiny sample count relative to the hidden dim."""
        import logging as _logging

        torch.manual_seed(0)
        # 3 samples per class in 64 dims - ``n = 6 << d = 64``.
        hack = torch.randn(3, 64) + 2.0 * torch.eye(64)[0]
        clean = torch.randn(3, 64) - 2.0 * torch.eye(64)[0]
        probe = DoMProbe(_make_metadata(hidden_dim=64), whiten=True)
        with caplog.at_level(_logging.WARNING, logger="rhscope.probes.dom"):
            probe.fit(hack, clean)
        # Just assert the path fired when alpha was in fact high; don't bake in
        # a specific magnitude because that depends on the random draw.
        alpha = probe.metadata.extra["zca_shrinkage"]
        warned = any("Ledoit-Wolf shrinkage" in r.message for r in caplog.records)
        # Either the alpha is high AND the warning fired, or the random draw
        # landed in the low-shrinkage regime AND the warning did not fire -
        # but inconsistency between the two would be a bug.
        if alpha > 0.9:
            assert warned
        else:
            assert not warned
