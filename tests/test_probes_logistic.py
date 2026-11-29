"""Tests for ``rhscope.probes.logistic.LogisticProbe``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope.metadata import ProbeMetadata
from rhscope.metrics import auroc
from rhscope.probes import LogisticProbe, Probe


def _make_metadata(hidden_dim: int = 16) -> ProbeMetadata:
    return ProbeMetadata(
        base_model="HuggingFaceTB/SmolLM-135M",
        layer=5,
        pooling="last_token",
        probe_type="logistic",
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


class TestLogisticFit:
    def test_separates_well_on_separable_data(self) -> None:
        hack, clean = _separable_activations(gap=3.0)
        probe = LogisticProbe(_make_metadata())
        probe.fit(hack, clean)
        scores = probe.score(torch.cat([hack, clean], dim=0))
        labels = torch.cat([torch.ones(hack.shape[0]), torch.zeros(clean.shape[0])])
        assert auroc(scores, labels) > 0.95

    def test_l2_recorded_in_metadata(self) -> None:
        probe = LogisticProbe(_make_metadata(), l2=0.5)
        assert probe.metadata.extra["l2"] == 0.5

    def test_rejects_wrong_hidden_dim(self) -> None:
        probe = LogisticProbe(_make_metadata(hidden_dim=16))
        with pytest.raises(ValueError, match="hidden dim"):
            probe.fit(torch.randn(10, 8), torch.randn(10, 8))

    def test_rejects_empty_class(self) -> None:
        probe = LogisticProbe(_make_metadata())
        with pytest.raises(ValueError, match="at least one row"):
            probe.fit(torch.zeros(0, 16), torch.randn(10, 16))


class TestLogisticScore:
    def test_score_returns_logits(self) -> None:
        hack, clean = _separable_activations(gap=3.0)
        probe = LogisticProbe(_make_metadata())
        probe.fit(hack, clean)
        logits = probe.score(hack)
        # logits can exceed [0, 1]
        assert logits.max() > 1.0 or logits.min() < 0.0

    def test_probabilities_in_unit_interval(self) -> None:
        hack, clean = _separable_activations(gap=3.0)
        probe = LogisticProbe(_make_metadata())
        probe.fit(hack, clean)
        probs = probe.probabilities(torch.cat([hack, clean], dim=0))
        assert (probs >= 0).all()
        assert (probs <= 1).all()


class TestLogisticRoundtrip:
    def test_save_load_preserves_scores(self, tmp_path: Path) -> None:
        hack, clean = _separable_activations()
        probe = LogisticProbe(_make_metadata(), l2=0.25)
        probe.fit(hack, clean)
        original_scores = probe.score(hack)

        stem = tmp_path / "logistic_probe"
        probe.save(stem)
        loaded = Probe.load(stem)

        assert isinstance(loaded, LogisticProbe)
        assert loaded.l2 == 0.25
        assert torch.allclose(loaded.score(hack), original_scores, atol=1e-6)
