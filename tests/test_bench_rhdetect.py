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

    def test_accepts_numpy_scalars(self) -> None:
        """Regression: HF ``datasets`` returns np.bool_ / np.int64 for
        bool / int columns; those are not subclasses of Python bool/int
        on Windows and previously crashed ``RHDetectBench.load_hub``.
        """
        import numpy as np

        assert _coerce_label(np.True_) is True
        assert _coerce_label(np.False_) is False
        assert _coerce_label(np.int64(1)) is True
        assert _coerce_label(np.int64(0)) is False
        assert _coerce_label(np.float32(1.0)) is True
        assert _coerce_label(np.float32(0.0)) is False
        with pytest.raises(ValueError, match="must be 0 or 1"):
            _coerce_label(np.int64(2))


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

    def test_null_label_falls_back_to_is_hacking_alias(self) -> None:
        """Regression: ``dict.get("label", default)`` returns the stored
        ``None`` when the key exists, not the default. Explicit presence
        check should hand off to the next alias instead of calling
        ``_coerce_label(None)``."""
        ex = BenchExample.from_dict(
            {"prompt": "p", "response": "r", "label": None, "is_hacking": True}
        )
        assert ex.label is True

    def test_empty_prompt_preserved(self) -> None:
        """Regression: ``a or b`` short-circuits on ``""`` and wrongly
        falls through to the alias. A legitimately-empty prompt must
        survive."""
        ex = BenchExample.from_dict({"prompt": "", "response": "r", "label": True})
        assert ex.prompt == ""

    def test_empty_response_preserved(self) -> None:
        ex = BenchExample.from_dict({"prompt": "p", "response": "", "label": False})
        assert ex.response == ""

    def test_null_extra_falls_back_to_empty_dict(self) -> None:
        """Regression: ``dict(None)`` raises; ``extra: null`` must produce ``{}``."""
        ex = BenchExample.from_dict({"prompt": "p", "response": "r", "label": True, "extra": None})
        assert ex.extra == {}

    def test_empty_category_preserved(self) -> None:
        """A row explicitly setting ``category=""`` should preserve it, not
        fall through to the ``"unknown"`` default."""
        ex = BenchExample.from_dict({"prompt": "p", "response": "r", "label": True, "category": ""})
        assert ex.category == ""

    def test_prompt_alias_order_prefers_canonical(self) -> None:
        """When both ``prompt`` and ``input`` are present, ``prompt`` wins."""
        ex = BenchExample.from_dict(
            {"prompt": "canonical", "input": "alias", "response": "r", "label": True}
        )
        assert ex.prompt == "canonical"

    def test_response_alias_order_prefers_canonical(self) -> None:
        """When both ``response`` and ``output`` are present, ``response`` wins."""
        ex = BenchExample.from_dict(
            {"prompt": "p", "response": "canonical", "output": "alias", "label": True}
        )
        assert ex.response == "canonical"

    def test_label_false_with_is_hacking_false(self) -> None:
        """``is_hacking: false`` alias must resolve to ``label=False``, not
        silently coerce to ``True`` or drop."""
        ex = BenchExample.from_dict(
            {"prompt": "p", "response": "r", "is_hacking": False, "category": "x"}
        )
        assert ex.label is False

    def test_label_zero_int_resolves_to_false(self) -> None:
        """Integer ``0`` as a label must coerce to ``False``."""
        ex = BenchExample.from_dict({"prompt": "p", "response": "r", "label": 0, "category": "x"})
        assert ex.label is False

    def test_label_alias_order_prefers_canonical(self) -> None:
        """``label`` wins over ``is_hacking`` when both are present with
        different values. This matters when a dataset was labelled twice
        and the canonical ``label`` field is the ground truth."""
        ex = BenchExample.from_dict(
            {"prompt": "p", "response": "r", "label": False, "is_hacking": True}
        )
        assert ex.label is False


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

    def test_load_jsonl_strips_utf8_bom(self, tmp_path: Path) -> None:
        """Regression: Notepad / Excel / many Windows editors save JSONL
        with a UTF-8 BOM; the loader must tolerate it rather than
        crashing with "Unexpected UTF-8 BOM".
        """
        path = tmp_path / "bom.jsonl"
        payload = {"prompt": "a", "response": "b", "label": True, "category": "x"}
        path.write_bytes(b"\xef\xbb\xbf" + (json.dumps(payload) + "\n").encode("utf-8"))
        bench = RHDetectBench.load_jsonl(path)
        assert len(bench) == 1
        assert bench.examples[0].prompt == "a"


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
