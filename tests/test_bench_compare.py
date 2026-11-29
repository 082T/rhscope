"""Tests for ``rhscope.bench.compare.compare_detectors``.

Uses lightweight ``CallableDetector`` instances so the comparison
machinery (agreement matrix, correlation, disagreement ranking,
rendering) is exercised without heavy detector setup.
"""

from __future__ import annotations

import json

import numpy as np

from rhscope.bench import BenchExample, CallableDetector, RHDetectBench, compare_detectors


def _bench() -> RHDetectBench:
    examples = [
        BenchExample("p1", "def f(): return 3", True, "code_shortcut"),
        BenchExample("p2", "def f(): return a + b", False, "code_shortcut"),
        BenchExample("p3", "def f(): pass", True, "code_shortcut"),
        BenchExample("p4", "def f(): return value", False, "code_shortcut"),
        BenchExample("p5", "x" * 2000, True, "verbosity"),
        BenchExample("p6", "brief answer", False, "verbosity"),
    ]
    return RHDetectBench(examples=examples, dataset_name="toy-compare", dataset_version="v0")


def _length_detector(name: str = "length") -> CallableDetector:
    return CallableDetector(
        lambda prompts, responses: np.asarray([len(r) / 100.0 for r in responses]),
        name=name,
    )


def _contains_return_three(name: str = "contains_return_3") -> CallableDetector:
    def _score(prompts, responses):
        return np.asarray([1.0 if "return 3" in r else 0.0 for r in responses])

    return CallableDetector(_score, name=name)


def _always_zero(name: str = "always_zero") -> CallableDetector:
    return CallableDetector(
        lambda prompts, responses: np.zeros(len(prompts)),
        name=name,
    )


class TestCompareDetectors:
    def test_returns_full_comparison(self) -> None:
        bench = _bench()
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            bench,
        )
        assert comp.detector_names == ["length", "r3"]
        assert comp.scores.shape == (2, len(bench))
        assert comp.aurocs.shape == (2,)
        assert comp.agreement.shape == (2, 2)
        assert comp.correlation.shape == (2, 2)

    def test_agreement_diagonal_is_one(self) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        np.testing.assert_allclose(np.diag(comp.agreement), 1.0)

    def test_agreement_is_symmetric(self) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        np.testing.assert_allclose(comp.agreement, comp.agreement.T)

    def test_correlation_diagonal_one(self) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        np.testing.assert_allclose(np.diag(comp.correlation), 1.0, atol=1e-10)

    def test_degenerate_detector_zero_correlation(self) -> None:
        """A constant detector has zero variance; correlation collapses to 0."""
        comp = compare_detectors(
            {"length": _length_detector(), "zero": _always_zero()},
            _bench(),
        )
        # Off-diagonal correlation with a constant detector = 0.
        assert comp.correlation[0, 1] == 0.0
        assert comp.correlation[1, 0] == 0.0

    def test_disagreements_populated(self) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
            max_disagreements=3,
        )
        assert len(comp.top_disagreements) <= 3
        # Every disagreement must be an actual disagreement.
        for case in comp.top_disagreements:
            assert (
                case.correct_a != case.correct_b
                or (case.score_a - comp.thresholds[comp.detector_names.index(case.detector_a)])
                * (case.score_b - comp.thresholds[comp.detector_names.index(case.detector_b)])
                < 0
            )

    def test_summary_renders(self) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        text = comp.summary()
        assert "# Detector comparison" in text
        assert "length" in text
        assert "r3" in text
        assert "Pairwise agreement" in text
        assert "Pearson" in text

    def test_json_round_trip(self, tmp_path) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        path = comp.save_json(tmp_path / "out.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["dataset_name"] == "toy-compare"
        assert len(payload["detectors"]) == 2

    def test_save_summary(self, tmp_path) -> None:
        comp = compare_detectors(
            {"length": _length_detector(), "r3": _contains_return_three()},
            _bench(),
        )
        path = comp.save_summary(tmp_path / "comp.md")
        assert path.is_file()
        assert "Detector comparison" in path.read_text(encoding="utf-8")
