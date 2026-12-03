"""Tests for ``rhscope.probes.mlp.MLPProbe``.

Covers linear-separable sanity, non-linear separation (XOR-like signal),
save/load round-trip, and shape validation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rhscope import ProbeMetadata
from rhscope.metrics import auroc
from rhscope.probes.base import Probe
from rhscope.probes.mlp import MLPProbe


def _metadata(hidden_dim: int = 8, hidden_size: int = 16) -> ProbeMetadata:
    return ProbeMetadata(
        base_model="fake/model",
        layer=1,
        pooling="last_token",
        probe_type="mlp",
        category="code_shortcut",
        hidden_dim=hidden_dim,
        extra={"hidden_size": hidden_size},
    )


def _linear_sep_data(n: int = 80) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    hack = torch.from_numpy(rng.standard_normal((n, 8)) + 2.0 * np.eye(8)[0])
    clean = torch.from_numpy(rng.standard_normal((n, 8)) - 2.0 * np.eye(8)[0])
    return hack.float(), clean.float()


def _xor_like_data(n_per_class: int = 400) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-linear pattern: hack when x0 and x1 have the same sign.

    This is a classic XOR-shaped signal: the two classes are not linearly
    separable but are cleanly separable by any flexible classifier. Only
    the first two of the four feature dims carry signal; the rest is
    small noise.
    """
    rng = np.random.default_rng(1)
    hack_list = []
    clean_list = []
    while len(hack_list) < n_per_class or len(clean_list) < n_per_class:
        pt = rng.standard_normal(4)
        pt[:2] = np.sign(pt[:2]) * (0.8 + 0.4 * rng.random(2))  # bimodal on axes 0-1
        pt[2:] *= 0.1  # tiny noise on other dims
        is_hack = np.sign(pt[0]) == np.sign(pt[1])
        if is_hack and len(hack_list) < n_per_class:
            hack_list.append(pt)
        elif not is_hack and len(clean_list) < n_per_class:
            clean_list.append(pt)
    return (
        torch.from_numpy(np.asarray(hack_list)).float(),
        torch.from_numpy(np.asarray(clean_list)).float(),
    )


class TestMLPProbeFit:
    def test_fits_linear_separable(self) -> None:
        hack, clean = _linear_sep_data()
        probe = MLPProbe(metadata=_metadata(), max_epochs=50)
        probe.fit(hack, clean)

        hack_scores = probe.score(hack).detach().numpy()
        clean_scores = probe.score(clean).detach().numpy()
        labels = np.concatenate([np.ones(len(hack)), np.zeros(len(clean))])
        combined = np.concatenate([hack_scores, clean_scores])
        assert auroc(combined, labels) > 0.95

    def test_separates_xor(self) -> None:
        """MLP recovers the non-linear pattern that a linear probe cannot."""
        hack, clean = _xor_like_data()
        probe = MLPProbe(
            metadata=_metadata(hidden_dim=4, hidden_size=16),
            lr=5e-3,
            max_epochs=500,
            patience=80,
        )
        probe.fit(hack, clean)

        hack_scores = probe.score(hack).detach().numpy()
        clean_scores = probe.score(clean).detach().numpy()
        labels = np.concatenate([np.ones(len(hack)), np.zeros(len(clean))])
        combined = np.concatenate([hack_scores, clean_scores])
        assert auroc(combined, labels) > 0.85

    def test_fit_rejects_wrong_shape(self) -> None:
        probe = MLPProbe(metadata=_metadata())
        with pytest.raises(ValueError, match="2-D"):
            probe.fit(torch.zeros(5), torch.zeros(5, 8))

    def test_fit_rejects_empty(self) -> None:
        probe = MLPProbe(metadata=_metadata())
        with pytest.raises(ValueError, match="at least one row"):
            probe.fit(torch.zeros(0, 8), torch.zeros(5, 8))

    def test_fit_rejects_dim_mismatch(self) -> None:
        probe = MLPProbe(metadata=_metadata())
        with pytest.raises(ValueError, match="hidden dim"):
            probe.fit(torch.zeros(5, 4), torch.zeros(5, 4))


class TestMLPProbeScore:
    def test_score_accepts_1d(self) -> None:
        hack, clean = _linear_sep_data()
        probe = MLPProbe(metadata=_metadata(), max_epochs=50)
        probe.fit(hack, clean)
        scores = probe.score(hack[0])
        assert scores.ndim == 0

    def test_score_rejects_wrong_dim(self) -> None:
        probe = MLPProbe(metadata=_metadata())
        with pytest.raises(ValueError, match="hidden dim"):
            probe.score(torch.zeros(5, 4))

    def test_probabilities_in_unit_interval(self) -> None:
        hack, clean = _linear_sep_data()
        probe = MLPProbe(metadata=_metadata(), max_epochs=50)
        probe.fit(hack, clean)
        probs = probe.probabilities(hack).detach().numpy()
        assert probs.min() >= 0.0 and probs.max() <= 1.0


class TestMLPProbeRoundTrip:
    def test_safetensors_round_trip(self, tmp_path: Path) -> None:
        hack, clean = _linear_sep_data()
        probe = MLPProbe(metadata=_metadata(hidden_size=16), max_epochs=50)
        probe.fit(hack, clean)
        stem = tmp_path / "mlp-probe"
        probe.save(stem)
        loaded = Probe.load(stem)

        assert isinstance(loaded, MLPProbe)
        assert loaded.hidden_size == 16
        np.testing.assert_allclose(
            probe.score(hack).detach().numpy(),
            loaded.score(hack).detach().numpy(),
            atol=1e-6,
        )


class TestMLPProbeMetadata:
    def test_hidden_size_and_l2_round_trip_in_extra(self) -> None:
        probe = MLPProbe(metadata=_metadata(hidden_size=32), l2=5e-3)
        assert probe.metadata.extra["hidden_size"] == 32
        assert probe.metadata.extra["l2"] == 5e-3

    def test_registered_in_probe_registry(self) -> None:
        from rhscope.probes.base import Probe

        assert "mlp" in Probe.registered_types()


class TestSeedReproducibility:
    """Regression: ``MLPProbe`` previously hardcoded its RNG seed to 0 at
    ``fit`` time, ignoring any ``seed`` kwarg. Now accepts a ``seed`` kwarg
    threaded through from ``train_probe``."""

    def test_same_seed_produces_identical_weights(self) -> None:
        hack, clean = _linear_sep_data()
        a = MLPProbe(metadata=_metadata(), seed=42)
        a.fit(hack, clean)
        b = MLPProbe(metadata=_metadata(), seed=42)
        b.fit(hack, clean)
        # Weights should be bit-identical because every stochastic source
        # (init, batch shuffling) draws from the same seed.
        torch.testing.assert_close(a.state_dict()["w1"], b.state_dict()["w1"])
        torch.testing.assert_close(a.state_dict()["w2"], b.state_dict()["w2"])

    def test_seed_persisted_to_metadata_extra(self) -> None:
        """Round 4 fix: save+load+refit must reproduce the original seed,
        not silently fall back to 0. Seed is now written into metadata.extra."""
        probe = MLPProbe(metadata=_metadata(), seed=777)
        assert probe._metadata.extra.get("seed") == 777

        # A probe reconstructed from the same metadata (no explicit seed)
        # should pick the seed up from metadata.extra.
        reloaded = MLPProbe(metadata=probe._metadata)
        assert reloaded._seed == 777

    def test_different_seeds_produce_different_weights(self) -> None:
        hack, clean = _linear_sep_data()
        a = MLPProbe(metadata=_metadata(), seed=0)
        a.fit(hack, clean)
        b = MLPProbe(metadata=_metadata(), seed=123)
        b.fit(hack, clean)
        # At least one weight tensor should differ.
        w1_equal = torch.allclose(a.state_dict()["w1"], b.state_dict()["w1"])
        w2_equal = torch.allclose(a.state_dict()["w2"], b.state_dict()["w2"])
        assert not (w1_equal and w2_equal), (
            "different seeds produced identical weights - seed is not being threaded"
        )


class TestDivergenceDetection:
    def test_nan_holdout_loss_raises_rather_than_publishing_diverged_weights(self) -> None:
        """If every epoch produces NaN holdout loss, raise RuntimeError
        rather than silently returning the final (diverged) weights.
        """
        import torch.optim

        hack, clean = _linear_sep_data()
        probe = MLPProbe(metadata=_metadata(), seed=0)

        original_step = torch.optim.Adam.step

        def _nan_step(self: torch.optim.Adam, *args: object, **kwargs: object) -> None:  # type: ignore[no-untyped-def]
            original_step(self, *args, **kwargs)
            for group in self.param_groups:
                for p in group["params"]:
                    with torch.no_grad():
                        p.fill_(float("nan"))

        try:
            torch.optim.Adam.step = _nan_step  # type: ignore[assignment,method-assign]
            with pytest.raises(RuntimeError, match="diverged"):
                probe.fit(hack, clean)
        finally:
            torch.optim.Adam.step = original_step  # type: ignore[method-assign]

    def test_nan_input_rejected_at_fit_entry(self) -> None:
        """Input-boundary NaN is caught with an actionable message
        before training starts - the "training diverged" path is for
        bad hyperparameters, not for bad inputs.
        """
        hack, clean = _linear_sep_data()
        hack[0, 0] = float("nan")
        probe = MLPProbe(metadata=_metadata(), seed=0)
        with pytest.raises(ValueError, match="non-finite"):
            probe.fit(hack, clean)
