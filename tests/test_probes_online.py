"""Tests for ``rhscope.probes.online.OnlineProbe``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rhscope.probes import DoMProbe, OnlineProbe, Probe
from rhscope.research import subspace_angle


def _probe(hidden_dim: int = 8) -> OnlineProbe:
    return OnlineProbe.empty(
        base_model="fake/model",
        hidden_dim=hidden_dim,
        layer=1,
    )


class TestConstruction:
    def test_empty_factory_sets_metadata(self) -> None:
        probe = OnlineProbe.empty(base_model="org/m", hidden_dim=4, layer=5)
        assert probe.metadata.base_model == "org/m"
        assert probe.metadata.hidden_dim == 4
        assert probe.metadata.layer == 5
        assert probe.metadata.probe_type == "online_dom"

    def test_initial_state(self) -> None:
        probe = _probe()
        assert probe.n_hack == 0
        assert probe.n_clean == 0
        assert not probe.is_fit

    def test_direction_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError, match="partial_fit"):
            _ = _probe().direction

    def test_score_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError, match="partial_fit"):
            _probe().score(torch.zeros(1, 8))


class TestPartialFit:
    def test_accepts_numpy_and_torch(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        probe.partial_fit(np.ones((3, 4)), torch.zeros(3, 4))
        assert probe.n_hack == 3
        assert probe.n_clean == 3

    def test_updates_running_counts(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        probe.partial_fit(np.ones((5, 4)), np.zeros((3, 4)))
        probe.partial_fit(np.ones((2, 4)) * 3, np.zeros((7, 4)))
        assert probe.n_hack == 7
        assert probe.n_clean == 10

    def test_running_mean_matches_batch(self) -> None:
        rng = np.random.default_rng(0)
        hack = rng.standard_normal((200, 8))
        clean = rng.standard_normal((200, 8)) - 3.0
        probe = OnlineProbe.empty(base_model="f", hidden_dim=8)
        for i in range(0, 200, 20):
            probe.partial_fit(hack[i : i + 20], clean[i : i + 20])
        np.testing.assert_allclose(probe.mean_hack.numpy(), hack.mean(axis=0), atol=1e-10)
        np.testing.assert_allclose(probe.mean_clean.numpy(), clean.mean(axis=0), atol=1e-10)

    def test_none_argument_is_noop(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        probe.partial_fit(None, np.zeros((5, 4)))
        assert probe.n_hack == 0 and probe.n_clean == 5

    def test_empty_batch_is_noop(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        probe.partial_fit(np.zeros((0, 4)), np.zeros((0, 4)))
        assert probe.n_hack == 0 and probe.n_clean == 0

    def test_rejects_dim_mismatch(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        with pytest.raises(ValueError, match="hidden dim"):
            probe.partial_fit(np.zeros((2, 3)), None)

    def test_rejects_1d_input_with_valueerror(self) -> None:
        """Regression: 1-D activations (shape ``(hidden_dim,)``) must
        raise a user-friendly ``ValueError``, matching the DoM / logistic /
        MLP probes - not an opaque ``IndexError`` from ``arr.shape[1]``.
        """
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        with pytest.raises(ValueError, match="2-D"):
            probe.partial_fit(np.ones(4), None)
        with pytest.raises(ValueError, match="2-D"):
            probe.partial_fit(None, torch.zeros(4))

    def test_nan_input_rejected(self) -> None:
        """A NaN row poisons the running mean permanently; reject at
        the ingest boundary so the caller sees the bad batch, not a
        silently-corrupted snapshot an hour later.
        """
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        bad = np.ones((3, 4))
        bad[1, 2] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            probe.partial_fit(bad, None)
        # Running state must be untouched by a rejected batch.
        assert probe.n_hack == 0


class TestFit:
    def test_fit_resets_then_partial_fits(self) -> None:
        probe = OnlineProbe.empty(base_model="f", hidden_dim=4)
        probe.partial_fit(np.ones((5, 4)), np.zeros((5, 4)))
        probe.fit(torch.ones(2, 4) * 3.0, torch.zeros(2, 4))
        assert probe.n_hack == 2
        assert probe.n_clean == 2
        np.testing.assert_allclose(probe.mean_hack.numpy(), [3.0, 3.0, 3.0, 3.0])


class TestDirectionAndScore:
    def test_direction_is_unit_norm(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            np.array([[2.0, 0.0, 0.0, 0.0]] * 10),
            np.array([[-2.0, 0.0, 0.0, 0.0]] * 10),
        )
        np.testing.assert_allclose(torch.linalg.norm(probe.direction).item(), 1.0, atol=1e-10)

    def test_direction_equals_dom_on_same_data(self) -> None:
        rng = np.random.default_rng(1)
        hack = rng.standard_normal((100, 16)) + 1.5 * np.eye(16)[0]
        clean = rng.standard_normal((100, 16)) - 1.5 * np.eye(16)[0]
        probe = OnlineProbe.empty(base_model="f", hidden_dim=16)
        probe.partial_fit(hack, clean)

        diff = hack.mean(axis=0) - clean.mean(axis=0)
        batch_direction = diff / np.linalg.norm(diff)
        np.testing.assert_allclose(probe.direction.numpy(), batch_direction, atol=1e-10)

    def test_score_returns_torch_tensor(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            np.array([[3.0, 0.0, 0.0, 0.0]] * 20),
            np.array([[-3.0, 0.0, 0.0, 0.0]] * 20),
        )
        scores = probe.score(torch.tensor([[5.0, 0.0, 0.0, 0.0]]))
        assert isinstance(scores, torch.Tensor)
        assert scores.shape == (1,)

    def test_score_separates_classes(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            torch.tensor([[3.0, 0.0, 0.0, 0.0]] * 20),
            torch.tensor([[-3.0, 0.0, 0.0, 0.0]] * 20),
        )
        hack_score = probe.score(torch.tensor([[5.0, 0.0, 0.0, 0.0]]))[0]
        clean_score = probe.score(torch.tensor([[-5.0, 0.0, 0.0, 0.0]]))[0]
        assert hack_score.item() > 0
        assert clean_score.item() < 0

    def test_score_accepts_1d_input(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5),
            torch.tensor([[-1.0, 0.0, 0.0, 0.0]] * 5),
        )
        scalar = probe.score(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert scalar.ndim == 0


class TestReset:
    def test_reset_clears_state(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(np.ones((5, 4)), np.zeros((5, 4)))
        probe.reset()
        assert probe.n_hack == 0 and probe.n_clean == 0
        assert not probe.is_fit


class TestSnapshot:
    def test_snapshot_returns_dom_probe(self) -> None:
        probe = OnlineProbe.empty(base_model="fake/model", hidden_dim=8, layer=5)
        probe.partial_fit(
            np.ones((10, 8)) + np.eye(8)[0],
            np.zeros((10, 8)) - np.eye(8)[0],
        )
        snapshot = probe.snapshot()
        assert isinstance(snapshot, DoMProbe)
        assert snapshot.metadata.base_model == "fake/model"
        assert snapshot.metadata.layer == 5
        assert snapshot.metadata.hidden_dim == 8
        assert snapshot.metadata.train_examples == 20
        assert snapshot.metadata.extra.get("online_snapshot") is True

    def test_snapshot_direction_matches(self) -> None:
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            np.array([[2.0, 0.0, 0.0, 0.0]] * 10),
            np.array([[-2.0, 0.0, 0.0, 0.0]] * 10),
        )
        snapshot = probe.snapshot()
        online_dir = probe.direction.numpy()
        snap_dir = snapshot.direction.detach().cpu().numpy().reshape(-1)
        angle = subspace_angle(online_dir, snap_dir)
        assert angle < 1e-5

    def test_snapshot_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError, match="unfit"):
            _probe().snapshot()

    def test_snapshot_extras_round_trip_through_typed_schema(self) -> None:
        """Regression: snapshot injects ``online_snapshot=True`` into
        ``metadata.extra``; the resulting DoM probe must still validate
        against :class:`DoMExtras` (which forbids unknown keys).
        """
        probe = _probe(hidden_dim=4)
        probe.partial_fit(
            np.ones((5, 4)) + np.eye(4)[0],
            np.zeros((5, 4)) - np.eye(4)[0],
        )
        snapshot = probe.snapshot()
        extras = snapshot.extras()
        assert extras.online_snapshot is True
        assert extras.whiten is False


class TestSnapshotScoreConsistency:
    """Regression tests for the Round 2 fix that aligned OnlineProbe.score
    with OnlineProbe.snapshot().score via a shared midpoint bias.
    """

    def test_online_and_snapshot_produce_identical_scores(self) -> None:
        rng = np.random.default_rng(42)
        hack = rng.standard_normal((20, 8)) + 3.0 * np.eye(8)[0]
        clean = rng.standard_normal((20, 8)) - 3.0 * np.eye(8)[0]
        probe = _probe(hidden_dim=8)
        probe.partial_fit(hack, clean)
        snap = probe.snapshot()

        new_inputs = torch.from_numpy(rng.standard_normal((5, 8)) + 2.0 * np.eye(8)[0]).to(
            torch.float32
        )
        online_scores = probe.score(new_inputs).numpy()
        snapshot_scores = snap.score(new_inputs).numpy()

        np.testing.assert_allclose(online_scores, snapshot_scores, rtol=1e-5, atol=1e-5)

    def test_midpoint_bias_zeros_at_class_midpoint(self) -> None:
        """Projection of the midpoint of class means should score ~0 via the bias."""
        probe = _probe(hidden_dim=8)
        hack = np.ones((10, 8)) * 2.0
        clean = np.ones((10, 8)) * -2.0
        probe.partial_fit(hack, clean)
        midpoint = torch.zeros(8, dtype=torch.float32)
        score = probe.score(midpoint).item()
        assert abs(score) < 1e-4

    def test_1d_input_matches_snapshot(self) -> None:
        """Snapshot parity must hold for 1-D input as well as 2-D batch - a
        bug in the ``squeeze`` branch of either path would slip the 2-D test."""
        rng = np.random.default_rng(7)
        hack = rng.standard_normal((15, 8)) + 3.0 * np.eye(8)[0]
        clean = rng.standard_normal((15, 8)) - 3.0 * np.eye(8)[0]
        probe = _probe(hidden_dim=8)
        probe.partial_fit(hack, clean)
        snap = probe.snapshot()

        one_d = torch.from_numpy(rng.standard_normal(8)).to(torch.float32)
        online_score = probe.score(one_d).item()
        snapshot_score = snap.score(one_d).item()
        assert online_score == pytest.approx(snapshot_score, abs=1e-5)


class TestPersistence:
    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        probe = OnlineProbe.empty(base_model="fake/model", hidden_dim=4, layer=2)
        probe.partial_fit(np.ones((5, 4)) * 2.0, np.zeros((5, 4)) - 2.0)
        stem = tmp_path / "online-probe"
        probe.save(stem)

        loaded = Probe.load(stem)
        assert isinstance(loaded, OnlineProbe)
        assert loaded.n_hack == 5
        assert loaded.n_clean == 5
        np.testing.assert_allclose(loaded.mean_hack.numpy(), [2.0, 2.0, 2.0, 2.0])
        np.testing.assert_allclose(loaded.direction.numpy(), probe.direction.numpy())

    def test_registered_in_probe_registry(self) -> None:
        assert "online_dom" in Probe.registered_types()


class TestStreamingVsBatch:
    def test_direction_rotation_detectable(self) -> None:
        """Small simulation of evasion: hack mean rotates mid-run, direction follows."""
        rng = np.random.default_rng(2)
        probe = _probe(hidden_dim=8)

        hack_1 = rng.standard_normal((40, 8)) + 3.0 * np.eye(8)[0]
        clean_1 = rng.standard_normal((40, 8)) - 3.0 * np.eye(8)[0]
        probe.partial_fit(hack_1, clean_1)
        baseline_direction = probe.direction.numpy().copy()

        hack_2 = rng.standard_normal((400, 8)) + 3.0 * np.eye(8)[3]
        clean_2 = rng.standard_normal((400, 8)) - 3.0 * np.eye(8)[3]
        probe.partial_fit(hack_2, clean_2)
        drifted_direction = probe.direction.numpy()

        angle = subspace_angle(baseline_direction, drifted_direction)
        assert angle > 0.3  # ~17 degrees minimum
