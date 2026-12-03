"""Shared pytest fixtures.

Fixtures live here so they are discoverable by every test module without
individual imports. Keep this file small: a fixture that is only used by one
test module should live next to that module instead.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from rhscope.metadata import ProbeMetadata


@pytest.fixture(autouse=True)
def _seed_global_rngs() -> None:
    """Seed Python, NumPy, and torch at the start of every test.

    Many test helpers draw ``torch.randn`` activations without explicitly
    seeding. A conftest-wide autouse seed removes a class of flaky
    tie-break failures in probe AUROC assertions without requiring every
    helper to manage its own RNG state. The seed is fixed - tests that
    need other values can still reseed inside their body.
    """
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def sample_metadata() -> ProbeMetadata:
    """Return a minimal valid ``ProbeMetadata`` instance for round-trip tests."""
    return ProbeMetadata(
        base_model="HuggingFaceTB/SmolLM-135M",
        layer=5,
        pooling="last_token",
        probe_type="test_probe",
        category="general",
        hidden_dim=576,
        val_auroc=0.95,
        train_examples=100,
        rhscope_version="0.0.0-test",
    )


@pytest.fixture
def metadata_factory() -> Callable[..., ProbeMetadata]:
    """Return a factory that produces ``ProbeMetadata`` with overridable defaults.

    Example::

        def test_something(metadata_factory):
            meta = metadata_factory(category="code_shortcut", layer=10)
    """

    def _factory(**overrides: object) -> ProbeMetadata:
        defaults: dict[str, object] = {
            "base_model": "HuggingFaceTB/SmolLM-135M",
            "layer": 5,
            "pooling": "last_token",
            "probe_type": "test_probe",
            "category": "general",
            "hidden_dim": 576,
        }
        defaults.update(overrides)
        return ProbeMetadata(**defaults)  # type: ignore[arg-type]

    return _factory


@pytest.fixture
def sample_tensors() -> dict[str, torch.Tensor]:
    """Return a small, deterministic tensor dict suitable for save/load tests."""
    torch.manual_seed(0)
    return {
        "direction": torch.randn(576),
        "bias": torch.tensor([0.5]),
    }


@pytest.fixture
def probe_stem(tmp_path: Path) -> Path:
    """Return a ``tmp_path``-rooted stem suitable for saving a probe to."""
    return tmp_path / "probe"
