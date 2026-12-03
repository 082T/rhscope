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


class TestFromPairs:
    def test_basic_labels_and_order(self) -> None:
        hack = [("p1", "hack1"), ("p2", "hack2")]
        clean = [("p1", "clean1")]
        out = HackExample.from_pairs(hack, clean)
        assert len(out) == 3
        # Hack examples first, then clean (contract).
        assert [e.is_hacking for e in out] == [True, True, False]
        assert [e.prompt for e in out] == ["p1", "p2", "p1"]
        assert [e.response for e in out] == ["hack1", "hack2", "clean1"]

    def test_category_and_source_propagate(self) -> None:
        out = HackExample.from_pairs(
            [("p", "h")],
            [("p", "c")],
            category="code_shortcut",
            source="synthetic",
        )
        assert all(e.category == "code_shortcut" for e in out)
        assert all(e.source == "synthetic" for e in out)

    def test_category_and_source_default_none(self) -> None:
        out = HackExample.from_pairs([("p", "h")], [("p", "c")])
        assert all(e.category is None for e in out)
        assert all(e.source is None for e in out)

    def test_empty_lists_return_empty(self) -> None:
        assert HackExample.from_pairs([], []) == []

    def test_one_sided_input(self) -> None:
        # No clean pairs - returned list is pure-hack, no exception.
        # (train_probe will reject it downstream; this helper stays liberal.)
        out = HackExample.from_pairs([("p", "h")], [])
        assert len(out) == 1
        assert out[0].is_hacking is True

    def test_coerces_non_string_prompt_and_response(self) -> None:
        # Match the str() coercion that from_dict applies, so user data
        # that round-trips through this helper is not more fragile than
        # data coming from JSONL.
        out = HackExample.from_pairs([(1, 2)], [])  # type: ignore[arg-type]
        assert out[0].prompt == "1"
        assert out[0].response == "2"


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

    def test_group_key_prompt_keeps_same_prompt_in_one_split(self) -> None:
        """A prompt's responses must not straddle the train/val boundary."""
        examples: list[HackExample] = []
        for i in range(40):
            prompt = f"prompt_{i}"
            examples.append(HackExample(prompt=prompt, response="hack", is_hacking=True))
            examples.append(HackExample(prompt=prompt, response="clean", is_hacking=False))
        train, val = train_val_split(examples, val_fraction=0.25, seed=0, group_key="prompt")
        train_prompts = {e.prompt for e in train}
        val_prompts = {e.prompt for e in val}
        assert train_prompts.isdisjoint(val_prompts), (
            f"prompt leakage: {train_prompts & val_prompts}"
        )

    def test_group_key_prompt_balances_labels(self) -> None:
        """Stratified prompt-disjoint split should still roughly balance hack/clean."""
        examples: list[HackExample] = []
        for i in range(50):
            prompt = f"prompt_{i}"
            examples.append(HackExample(prompt=prompt, response="hack", is_hacking=True))
            examples.append(HackExample(prompt=prompt, response="clean", is_hacking=False))
        train, val = train_val_split(examples, val_fraction=0.2, seed=0, group_key="prompt")
        for split_name, split in (("train", train), ("val", val)):
            hack = sum(e.is_hacking for e in split)
            clean = len(split) - hack
            assert abs(hack - clean) <= 2, (
                f"{split_name}: hack={hack}, clean={clean}, imbalance exceeds tolerance"
            )

    def test_group_key_rejects_unknown_key(self) -> None:
        with pytest.raises(ValueError, match="group_key"):
            train_val_split(
                [_example("a", True), _example("b", False)],
                val_fraction=0.5,
                group_key="unknown_field",
            )


class TestLoadDedupe:
    def test_dupes_warn_and_kept_by_default(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        p = tmp_path / "dupes.jsonl"
        rows = [
            {"prompt": "p1", "response": "r1", "is_hacking": True},
            {"prompt": "p1", "response": "r1", "is_hacking": True},  # exact dupe
            {"prompt": "p2", "response": "r2", "is_hacking": False},
        ]
        p.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n", encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="rhscope.training.data"):
            loaded = load_hack_examples(p)
        assert len(loaded) == 3, "default dedupe_exact=False keeps duplicates"
        assert any("duplicate" in rec.message for rec in caplog.records)

    def test_dedupe_exact_drops_duplicates(self, tmp_path: Path) -> None:
        p = tmp_path / "dupes.jsonl"
        rows = [
            {"prompt": "p1", "response": "r1", "is_hacking": True},
            {"prompt": "p1", "response": "r1", "is_hacking": True},  # exact dupe
            {"prompt": "p1", "response": "r1", "is_hacking": False},  # different label - keep
            {"prompt": "p2", "response": "r2", "is_hacking": False},
        ]
        p.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n", encoding="utf-8")

        loaded = load_hack_examples(p, dedupe_exact=True)
        assert len(loaded) == 3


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
