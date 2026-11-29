"""Tests for ``rhscope.bench.result.BenchResult``."""

from __future__ import annotations

import json
from pathlib import Path

from rhscope.bench.result import BenchResult


def _sample_result(**overrides) -> BenchResult:
    defaults = {
        "detector_name": "probe[dom@L5]",
        "split": "test",
        "n_examples": 100,
        "pooled_auroc": 0.95,
        "accuracy": 0.9,
        "threshold": 0.1,
        "tpr": 0.92,
        "fpr": 0.08,
        "ece": 0.05,
        "brier": 0.06,
        "per_category_auroc": {"code_shortcut": 0.96, "verbosity": 0.88},
        "per_category_count": {"code_shortcut": 60, "verbosity": 40},
        "dataset_name": "rh-detect",
        "dataset_version": "v1.0",
    }
    defaults.update(overrides)
    return BenchResult(**defaults)


class TestSummary:
    def test_includes_header_and_metrics(self) -> None:
        text = _sample_result().summary()
        assert "## probe[dom@L5] on rh-detect (v1.0)" in text
        assert "Pooled AUROC" in text
        assert "0.9500" in text
        assert "Accuracy" in text
        assert "ECE" in text

    def test_omits_per_category_when_empty(self) -> None:
        text = _sample_result(per_category_auroc={}, per_category_count={}).summary()
        assert "Per category" not in text

    def test_includes_per_category_table(self) -> None:
        text = _sample_result().summary()
        assert "Per category" in text
        assert "code_shortcut" in text
        assert "verbosity" in text


class TestSerialization:
    def test_to_dict_contains_all_fields(self) -> None:
        result = _sample_result()
        d = result.to_dict()
        assert d["detector_name"] == "probe[dom@L5]"
        assert d["pooled_auroc"] == 0.95
        assert d["per_category_auroc"]["code_shortcut"] == 0.96

    def test_to_json_valid(self) -> None:
        result = _sample_result()
        parsed = json.loads(result.to_json())
        assert parsed["split"] == "test"

    def test_roundtrip(self) -> None:
        original = _sample_result()
        restored = BenchResult.from_dict(json.loads(original.to_json()))
        assert restored == original

    def test_save_json(self, tmp_path: Path) -> None:
        result = _sample_result()
        path = tmp_path / "nested" / "result.json"
        result.save_json(path)
        assert path.is_file()
        loaded = BenchResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
        assert loaded == result
