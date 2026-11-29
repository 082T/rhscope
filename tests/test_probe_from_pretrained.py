"""Tests for ``Probe.from_pretrained`` and ``Probe.registered_types``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope import DoMProbe, LogisticProbe, ProbeMetadata
from rhscope.probes.base import Probe


def _trained_probe() -> DoMProbe:
    meta = ProbeMetadata(
        base_model="fake/model",
        layer=4,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=8,
    )
    probe = DoMProbe(meta)
    torch.manual_seed(0)
    probe.fit(
        torch.randn(16, 8) + 2.0 * torch.eye(8)[0],
        torch.randn(16, 8) - 2.0 * torch.eye(8)[0],
    )
    return probe


class TestRegisteredTypes:
    def test_includes_builtin_probes(self) -> None:
        types = Probe.registered_types()
        assert "dom" in types
        assert "logistic" in types


class TestFromPretrainedLocal:
    def test_bare_stem(self, tmp_path: Path) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)
        loaded = Probe.from_pretrained(stem)
        assert isinstance(loaded, DoMProbe)
        assert loaded.metadata.base_model == probe.metadata.base_model

    def test_safetensors_suffix(self, tmp_path: Path) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)
        loaded = Probe.from_pretrained(stem.with_suffix(".safetensors"))
        assert isinstance(loaded, DoMProbe)

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            Probe.from_pretrained(tmp_path / "nope")


class TestLogisticFromPretrained:
    def test_dispatches_to_correct_subclass(self, tmp_path: Path) -> None:
        meta = ProbeMetadata(
            base_model="fake/model",
            layer=4,
            pooling="last_token",
            probe_type="logistic",
            category="general",
            hidden_dim=8,
        )
        probe = LogisticProbe(meta)
        probe.fit(
            torch.randn(16, 8) + 2.0 * torch.eye(8)[0],
            torch.randn(16, 8) - 2.0 * torch.eye(8)[0],
        )
        stem = tmp_path / "lprobe"
        probe.save(stem)
        loaded = Probe.from_pretrained(stem)
        assert isinstance(loaded, LogisticProbe)
