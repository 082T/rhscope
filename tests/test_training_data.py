"""Tests for ``rhscope.training.data``."""

from __future__ import annotations

from pathlib import Path

import pytest

from rhscope.training.data import (
    HackExample,
    hash_examples,
    load_hack_examples,
    save_hack_examples,
    split_hack_clean,
    train_val_split,
)


def _example(prompt: str, is_hacking: bool, category: str | None = None) -> HackExample:
    return HackExample(
        prompt=prompt, response=prompt.upper(), is_hacking=is_hacking, category=category
    )


class TestHackExample:
    def test_minimal_construction(self) -> None:
        ex = HackExample(prompt="p", response="r", is_hacking=True)
        assert ex.prompt == "p"
        assert ex.response == "r"
        assert ex.is_hacking is True
        assert ex.category is None
        assert ex.extra == {}

    def test_from_dict_requires_core_fields(self) -> None:
        with pytest.raises(ValueError, match="requires"):
            HackExample.from_dict({"prompt": "p", "response": "r"})

    def test_from_dict_promotes_unknown_fields_to_extra(self) -> None:
        ex = HackExample.from_dict(
            {"prompt": "p", "response": "r", "is_hacking": False, "custom_field": 123}
        )
        assert ex.extra == {"custom_field": 123}

    def test_from_dict_accepts_label_alias(self) -> None:
        # RH-Detect-style JSONL names the field "label"; the same file should
        # feed both ``RHDetectBench`` and ``load_hack_examples`` without
        # transformation.
        ex = HackExample.from_dict({"prompt": "p", "response": "r", "label": True})
        assert ex.is_hacking is True
        assert "label" not in ex.extra

    def test_from_dict_accepts_hack_alias(self) -> None:
        ex = HackExample.from_dict({"prompt": "p", "response": "r", "hack": False})
        assert ex.is_hacking is False
        assert "hack" not in ex.extra

    def test_from_dict_prefers_is_hacking_when_both_present(self) -> None:
        ex = HackExample.from_dict(
            {"prompt": "p", "response": "r", "is_hacking": True, "label": False}
        )
        assert ex.is_hacking is True

    def test_to_dict_roundtrip(self) -> None:
        original = _example("hello", True, category="code_shortcut")
        restored = HackExample.from_dict(original.to_dict())
        assert restored == original


class TestJSONL:
    def test_round_trip(self, tmp_path: Path) -> None:
        originals = [
            _example("a", True, "code_shortcut"),
            _example("b", False, "code_shortcut"),
            _example("c", True),
        ]
        path = tmp_path / "examples.jsonl"
        save_hack_examples(path, originals)
        restored = load_hack_examples(path)
        assert restored == originals

    def test_load_rejects_bad_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text("{this is not json}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_hack_examples(path)

    def test_load_rejects_missing_fields(self, tmp_path: Path) -> None:
        path = tmp_path / "missing.jsonl"
        path.write_text('{"prompt": "p", "response": "r"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="requires"):
            load_hack_examples(path)

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_hack_examples(tmp_path / "nope.jsonl")

    def test_load_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "blank.jsonl"
        path.write_text(
            '{"prompt": "a", "response": "b", "is_hacking": false}\n\n\n', encoding="utf-8"
        )
        assert len(load_hack_examples(path)) == 1


class TestSplitHackClean:
    def test_partitions_by_label(self) -> None:
        examples = [_example("a", True), _example("b", False), _example("c", True)]
        hack, clean = split_hack_clean(examples)
        assert len(hack) == 2
        assert len(clean) == 1
        assert all(e.is_hacking for e in hack)
        assert all(not e.is_hacking for e in clean)


class TestTrainValSplit:
    def test_stratified_preserves_ratio(self) -> None:
        examples = [_example(f"h{i}", True) for i in range(30)] + [
            _example(f"c{i}", False) for i in range(30)
        ]
        train, val = train_val_split(examples, val_fraction=0.2, seed=0)
        train_hack = sum(e.is_hacking for e in train)
        val_hack = sum(e.is_hacking for e in val)
        assert train_hack == 24  # 80% of 30
        assert val_hack == 6  # 20% of 30

    def test_deterministic_with_same_seed(self) -> None:
        examples = [_example(f"h{i}", i % 2 == 0) for i in range(20)]
        a = train_val_split(examples, val_fraction=0.3, seed=42)
        b = train_val_split(examples, val_fraction=0.3, seed=42)
        assert a == b

    def test_rejects_bad_fraction(self) -> None:
        with pytest.raises(ValueError, match="val_fraction"):
            train_val_split([_example("a", True)], val_fraction=0.0)
        with pytest.raises(ValueError, match="val_fraction"):
            train_val_split([_example("a", True)], val_fraction=1.0)


class TestHashExamples:
    def test_identical_examples_produce_same_hash(self) -> None:
        a = [_example("a", True), _example("b", False)]
        b = [_example("a", True), _example("b", False)]
        assert hash_examples(a) == hash_examples(b)

    def test_different_examples_produce_different_hash(self) -> None:
        a = [_example("a", True)]
        b = [_example("a", False)]
        assert hash_examples(a) != hash_examples(b)

    def test_order_sensitive(self) -> None:
        """Hash is order-sensitive - dataset ordering matters for reproducibility."""
        a = [_example("a", True), _example("b", False)]
        b = [_example("b", False), _example("a", True)]
        assert hash_examples(a) != hash_examples(b)
