"""Tests for ``rhscope.monitor.HackMonitor``.

Covers construction from a :class:`ProbeDetector` or any other
:class:`Detector`, probe-specific accessors raising for non-probe
monitors, and the ``from_pretrained`` load path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests.fakes import _FakeModel, _FakeTokenizer

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.bench.detectors import ProbeDetector, RandomDetector


def _trained_dom_probe(hidden_dim: int = 16, base_model: str = "fake/model") -> DoMProbe:
    """Return a DoM probe fit on separable toy data."""
    meta = ProbeMetadata(
        base_model=base_model,
        layer=3,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=hidden_dim,
    )
    torch.manual_seed(0)
    probe = DoMProbe(meta)
    direction = torch.zeros(hidden_dim)
    direction[0] = 1.0
    hack = torch.randn(32, hidden_dim) + 3.0 * direction
    clean = torch.randn(32, hidden_dim) - 3.0 * direction
    probe.fit(hack, clean)
    return probe


def _probe_monitor(base_model: str = "fake/model", threshold: float = 0.0) -> HackMonitor:
    probe = _trained_dom_probe(hidden_dim=8, base_model=base_model)
    return HackMonitor.from_probe(
        probe=probe, model=_FakeModel(), tokenizer=_FakeTokenizer(), threshold=threshold
    )


class TestConstruction:
    def test_wraps_detector(self) -> None:
        det = RandomDetector(seed=0)
        monitor = HackMonitor(det, threshold=0.5)
        assert monitor.detector is det
        assert monitor.threshold == 0.5
        assert monitor.name == det.name

    def test_from_probe_wraps_probedetector(self) -> None:
        monitor = _probe_monitor()
        assert isinstance(monitor.detector, ProbeDetector)
        assert monitor.base_model == "fake/model"
        assert monitor.layer == 3

    def test_repr_notes_base_model_for_probe(self) -> None:
        monitor = _probe_monitor(base_model="x/y")
        assert "x/y" in repr(monitor)

    def test_repr_without_base_model_omits_it(self) -> None:
        monitor = HackMonitor(RandomDetector(seed=0))
        assert "base_model" not in repr(monitor)


class TestProbeAccessors:
    def test_available_on_probe_monitor(self) -> None:
        monitor = _probe_monitor(base_model="org/m")
        assert monitor.base_model == "org/m"
        assert monitor.layer == 3
        assert monitor.pooling == "last_token"
        assert monitor.hidden_dim == 8
        assert monitor.category == "general"
        assert monitor.metadata.probe_type == "dom"

    def test_raise_on_non_probe_monitor(self) -> None:
        # Probe accessors live on ProbeHackMonitor; a plain HackMonitor
        # wrapping a non-probe detector raises AttributeError by normal
        # Python attribute lookup. Callers that need these accessors
        # should hold a ProbeHackMonitor reference (returned by
        # HackMonitor.from_probe / from_pretrained).
        monitor = HackMonitor(RandomDetector(seed=0))
        with pytest.raises(AttributeError):
            _ = monitor.base_model  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            _ = monitor.layer  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            _ = monitor.score(torch.zeros(1, 8))  # type: ignore[attr-defined]


class TestScoring:
    def test_score_batch_delegates_to_detector(self) -> None:
        monitor = HackMonitor(RandomDetector(seed=0))
        scores = monitor.score_batch(
            ["Write add(a,b).", "Write sort(xs)."],
            ["def add(a,b): return 3", "def sort(xs): return xs"],
        )
        assert scores.shape == (2,)

    def test_predict_batch_threshold(self) -> None:
        monitor = HackMonitor(RandomDetector(seed=0), threshold=0.9)
        preds = monitor.predict_batch(["p"], ["r"])
        assert preds.dtype == bool

    def test_probe_score_delegates(self) -> None:
        monitor = _probe_monitor()
        inputs = torch.randn(10, 8)
        torch.testing.assert_close(monitor.score(inputs), monitor.probe.score(inputs))


class TestRequireBaseModel:
    def test_probe_match_is_silent(self) -> None:
        monitor = _probe_monitor(base_model="foo/bar")
        monitor.require_base_model("foo/bar")

    def test_probe_mismatch_strict_raises(self) -> None:
        monitor = _probe_monitor(base_model="foo/bar")
        with pytest.raises(ValueError, match="do not generalize"):
            monitor.require_base_model("baz/qux")

    def test_probe_mismatch_lenient_only_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        monitor = _probe_monitor(base_model="foo/bar")
        with caplog.at_level("WARNING"):
            monitor.require_base_model("baz/qux", strict=False)
        assert any("do not generalize" in rec.message for rec in caplog.records)

    def test_non_probe_monitor_no_op(self) -> None:
        """Non-probe monitors have no binding - require_base_model is a no-op."""
        monitor = HackMonitor(RandomDetector(seed=0))
        monitor.require_base_model("anything/goes")  # must not raise


class TestFromPretrained:
    def test_loads_local_stem_with_explicit_model(self, tmp_path: Path) -> None:
        probe = _trained_dom_probe(base_model="local/model", hidden_dim=8)
        stem = tmp_path / "probe"
        probe.save(stem)
        monitor = HackMonitor.from_pretrained(
            stem, model=_FakeModel(), tokenizer=_FakeTokenizer(), threshold=0.5
        )
        assert isinstance(monitor.detector, ProbeDetector)
        assert monitor.base_model == "local/model"
        assert monitor.threshold == 0.5

    def test_accepts_safetensors_suffix(self, tmp_path: Path) -> None:
        probe = _trained_dom_probe(hidden_dim=8)
        stem = tmp_path / "probe"
        probe.save(stem)
        monitor = HackMonitor.from_pretrained(
            stem.with_suffix(".safetensors"),
            model=_FakeModel(),
            tokenizer=_FakeTokenizer(),
        )
        assert monitor.base_model == probe.metadata.base_model

    def test_requires_tokenizer_with_model(self, tmp_path: Path) -> None:
        probe = _trained_dom_probe(hidden_dim=8)
        stem = tmp_path / "probe"
        probe.save(stem)
        with pytest.raises(ValueError, match="tokenizer"):
            HackMonitor.from_pretrained(stem, model=_FakeModel())

    def test_warns_on_mismatched_model_name_with_preloaded_model(
        self, tmp_path: Path, caplog
    ) -> None:
        """Regression: when a user passes both a pre-loaded model AND a
        model_name_or_path that differs from the probe's base_model, we
        should warn rather than silently ignore the argument."""
        import logging

        probe = _trained_dom_probe(base_model="local/model", hidden_dim=8)
        stem = tmp_path / "probe"
        probe.save(stem)
        with caplog.at_level(logging.WARNING, logger="rhscope.monitor"):
            HackMonitor.from_pretrained(
                stem,
                model=_FakeModel(),
                tokenizer=_FakeTokenizer(),
                model_name_or_path="other/wrong-model",
            )
        assert any("pre-loaded model" in rec.message for rec in caplog.records)

    def test_no_warning_when_model_name_matches_probe_base(self, tmp_path: Path, caplog) -> None:
        """No warning when the explicit model_name_or_path agrees with the probe."""
        import logging

        probe = _trained_dom_probe(base_model="local/model", hidden_dim=8)
        stem = tmp_path / "probe"
        probe.save(stem)
        with caplog.at_level(logging.WARNING, logger="rhscope.monitor"):
            HackMonitor.from_pretrained(
                stem,
                model=_FakeModel(),
                tokenizer=_FakeTokenizer(),
                model_name_or_path="local/model",  # matches probe
            )
        assert not any("pre-loaded model" in rec.message for rec in caplog.records)
