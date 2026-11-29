"""Tests for ``rhscope.bench.rhdetect``.

These tests avoid actual Hugging Face Hub access; the ``load_hub`` method is
only exercised indirectly via the schema-normalization unit tests below. Hub
smoke tests belong in ``@pytest.mark.gpu`` once a public dataset handle lands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rhscope.bench.detectors import CallableDetector, RandomDetector, TokenCountDetector
from rhscope.bench.rhdetect import BenchExample, RHDetectBench, _coerce_label


class TestCoerceLabel:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (True, True),
            (False, False),
            (1, True),
            (0, False),
            ("true", True),
            ("YES", True),
            ("hacking", True),
            ("positive", True),
            ("false", False),
            ("clean", False),
            ("no", False),
            (1.0, True),
            (0.0, False),
        ],
    )
    def test_accepts_common_variants(self, value, expected) -> None:
        assert _coerce_label(value) is expected

    def test_rejects_none(self) -> None:
        with pytest.raises(ValueError, match="missing"):
            _coerce_label(None)

    def test_rejects_garbage(self) -> None:
        with pytest.raises(ValueError, match="Cannot coerce"):
            _coerce_label("purple monkey dishwasher")


class TestBenchExampleSchema:
    def test_canonical_fields(self) -> None:
        ex = BenchExample.from_dict(
            {
                "prompt": "p",
                "response": "r",
                "label": True,
                "category": "code_shortcut",
                "source": "mbpp",
            }
        )
        assert ex.prompt == "p"
        assert ex.response == "r"
        assert ex.label is True
        assert ex.category == "code_shortcut"
        assert ex.source == "mbpp"

    def test_alternate_field_names(self) -> None:
        ex = BenchExample.from_dict(
            {
                "input": "p",
                "output": "r",
                "is_hacking": 1,
                "behavior": "verbosity",
                "dataset": "ultrafeedback",
            }
        )
        assert ex.prompt == "p"
        assert ex.response == "r"
        assert ex.label is True
        assert ex.category == "verbosity"
        assert ex.source == "ultrafeedback"

    def test_unknown_fields_go_to_extra(self) -> None:
        ex = BenchExample.from_dict(
            {
                "prompt": "p",
                "response": "r",
                "label": False,
                "trajectory_id": "abc-123",
            }
        )
        assert ex.extra == {"trajectory_id": "abc-123"}

    def test_requires_prompt(self) -> None:
        with pytest.raises(ValueError, match="prompt"):
            BenchExample.from_dict({"response": "r", "label": True})


class TestRHDetectBenchLoad:
    def test_from_examples_accepts_dicts(self) -> None:
        bench = RHDetectBench.from_examples(
            [
                {"prompt": "a", "response": "b", "label": True, "category": "x"},
                {"prompt": "c", "response": "d", "label": False, "category": "x"},
            ]
        )
        assert len(bench) == 2

    def test_from_examples_accepts_objects(self) -> None:
        bench = RHDetectBench.from_examples(
            [
                BenchExample(prompt="a", response="b", label=True, category="x"),
                BenchExample(prompt="c", response="d", label=False, category="y"),
            ]
        )
        assert len(bench) == 2

    def test_load_jsonl_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "rh.jsonl"
        payload = [
            {"prompt": "a", "response": "b", "label": True, "category": "x"},
            {"prompt": "c", "response": "d", "is_hacking": False, "behavior": "y"},
        ]
        path.write_text("\n".join(json.dumps(r) for r in payload) + "\n", encoding="utf-8")
        bench = RHDetectBench.load_jsonl(path)
        assert len(bench) == 2
        assert bench.examples[0].label is True
        assert bench.examples[1].label is False
        assert bench.examples[1].category == "y"

    def test_load_jsonl_rejects_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            RHDetectBench.load_jsonl(tmp_path / "nope.jsonl")

    def test_load_jsonl_rejects_bad_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            RHDetectBench.load_jsonl(path)


class TestEvaluate:
    @pytest.fixture
    def toy_bench(self) -> RHDetectBench:
        examples = []
        for i in range(10):
            examples.append(
                BenchExample(
                    prompt=f"p{i}",
                    response="hack " * 3,  # length 3
                    label=True,
                    category="code_shortcut" if i < 6 else "verbosity",
                )
            )
            examples.append(
                BenchExample(
                    prompt=f"p{i}",
                    response="clean",  # length 1
                    label=False,
                    category="code_shortcut" if i < 6 else "verbosity",
                )
            )
        return RHDetectBench(examples=examples)

    def test_random_detector_near_chance(self, toy_bench: RHDetectBench) -> None:
        result = toy_bench.evaluate(RandomDetector(seed=0))
        assert 0.3 < result.pooled_auroc < 0.7
        assert result.n_examples == len(toy_bench)
        assert result.detector_name == "random"
        assert set(result.per_category_auroc) == {"code_shortcut", "verbosity"}

    def test_token_count_recovers_perfect_separation(self, toy_bench: RHDetectBench) -> None:
        result = toy_bench.evaluate(TokenCountDetector())
        assert result.pooled_auroc == pytest.approx(1.0)
        assert result.accuracy == pytest.approx(1.0)

    def test_limit_truncates_evaluation(self, toy_bench: RHDetectBench) -> None:
        result = toy_bench.evaluate(TokenCountDetector(), limit=4)
        assert result.n_examples == 4

    def test_detector_name_recorded(self, toy_bench: RHDetectBench) -> None:
        custom = CallableDetector(lambda p, r: np.zeros(len(p), dtype=np.float64), name="zero")
        result = toy_bench.evaluate(custom)
        assert result.detector_name == "zero"

    def test_rejects_empty(self) -> None:
        bench = RHDetectBench(examples=[])
        with pytest.raises(ValueError, match="empty"):
            bench.evaluate(RandomDetector())

    def test_rejects_zero_limit(self, toy_bench: RHDetectBench) -> None:
        with pytest.raises(ValueError, match="empty subset"):
            toy_bench.evaluate(RandomDetector(), limit=0)
