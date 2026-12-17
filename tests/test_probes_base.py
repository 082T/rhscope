"""Tests for ``rhscope.probes.base``.

These tests do not require a real model; they define toy probe subclasses
that exercise the abstract interface, the registry dispatch, and
``save`` / ``load`` round-trips.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope.metadata import ProbeMetadata
from rhscope.probes.base import Probe


class _ToyMeanProbe(Probe):
    """Minimal concrete probe for tests. Scores the mean of input activations."""

    probe_type = "_toy_mean"

    def __init__(self, metadata: ProbeMetadata) -> None:
        super().__init__(metadata)
        self._direction: torch.Tensor = torch.zeros(metadata.hidden_dim)
        self._bias: torch.Tensor = torch.zeros(1)

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        mean_hack = hack_activations.mean(dim=0)
        mean_clean = clean_activations.mean(dim=0)
        self._direction = mean_hack - mean_clean
        self._bias = -(mean_hack + mean_clean) / 2.0 @ self._direction

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        return activations @ self._direction + self._bias

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"direction": self._direction, "bias": self._bias}

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._direction = state["direction"]
        self._bias = state["bias"]

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> _ToyMeanProbe:
        return cls(metadata=metadata)


class _ToyOtherProbe(Probe):
    """Second toy probe, just to verify multiple types coexist in the registry."""

    probe_type = "_toy_other"

    def __init__(self, metadata: ProbeMetadata) -> None:
        super().__init__(metadata)

    def fit(self, hack_activations, clean_activations) -> None:
        return

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        return torch.zeros(activations.shape[0])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"placeholder": torch.zeros(1)}

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        return

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> _ToyOtherProbe:
        return cls(metadata=metadata)


def _toy_metadata(probe_type: str = "_toy_mean", hidden_dim: int = 8) -> ProbeMetadata:
    return ProbeMetadata(
        base_model="HuggingFaceTB/SmolLM-135M",
        layer=3,
        pooling="last_token",
        probe_type=probe_type,
        category="general",
        hidden_dim=hidden_dim,
    )


class TestRegistryDispatch:
    def test_subclass_registered(self) -> None:
        snapshot = Probe._registry_snapshot()
        assert snapshot["_toy_mean"] is _ToyMeanProbe
        assert snapshot["_toy_other"] is _ToyOtherProbe

    def test_metadata_mismatch_raises(self) -> None:
        bad_metadata = _toy_metadata(probe_type="_toy_other")
        with pytest.raises(ValueError, match="probe_type"):
            _ToyMeanProbe(bad_metadata)

    def test_empty_probe_type_not_registered(self) -> None:
        snapshot = Probe._registry_snapshot()
        assert "" not in snapshot


class TestProbeInterface:
    def test_fit_produces_separating_direction(self) -> None:
        torch.manual_seed(0)
        hidden = 8
        hack = torch.randn(32, hidden) + torch.tensor([1.0] + [0.0] * (hidden - 1))
        clean = torch.randn(32, hidden)

        probe = _ToyMeanProbe(_toy_metadata(hidden_dim=hidden))
        probe.fit(hack, clean)

        hack_scores = probe.score(hack).mean().item()
        clean_scores = probe.score(clean).mean().item()
        assert hack_scores > clean_scores

    def test_metadata_is_accessible(self) -> None:
        meta = _toy_metadata()
        probe = _ToyMeanProbe(meta)
        assert probe.metadata is meta


class TestSaveLoad:
    def test_round_trip_dispatches_to_correct_subclass(
        self,
        probe_stem: Path,
    ) -> None:
        torch.manual_seed(42)
        hidden = 8
        meta = _toy_metadata(hidden_dim=hidden)

        probe = _ToyMeanProbe(meta)
        probe.fit(torch.randn(16, hidden) + 1.0, torch.randn(16, hidden))
        probe.save(probe_stem)

        loaded = Probe.load(probe_stem)
        assert isinstance(loaded, _ToyMeanProbe)
        assert loaded.metadata == meta

    def test_round_trip_preserves_parameters(self, probe_stem: Path) -> None:
        torch.manual_seed(42)
        hidden = 8
        probe = _ToyMeanProbe(_toy_metadata(hidden_dim=hidden))
        probe.fit(torch.randn(16, hidden) + 1.0, torch.randn(16, hidden))

        test_input = torch.randn(4, hidden)
        original_scores = probe.score(test_input)

        probe.save(probe_stem)
        loaded = Probe.load(probe_stem)
        loaded_scores = loaded.score(test_input)

        assert torch.allclose(loaded_scores, original_scores)

    def test_load_unknown_probe_type_raises(self, tmp_path: Path) -> None:
        from rhscope.io import save_probe

        unknown_meta = ProbeMetadata(
            base_model="unused",
            layer=1,
            probe_type="totally_not_a_real_probe",
            category="general",
            hidden_dim=1,
        )
        stem = tmp_path / "unknown"
        save_probe(stem, {"placeholder": torch.zeros(1)}, unknown_meta)

        with pytest.raises(ValueError, match="totally_not_a_real_probe"):
            Probe.load(stem)
