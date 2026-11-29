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
