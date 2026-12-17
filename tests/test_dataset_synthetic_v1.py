"""Shape + schema regression tests for the shipped ``synthetic_v1`` dataset.

Pins the four shipped JSONL files against accidental preprocess-script
regressions. The dataset README promises specific row counts, class
percentages, train/eval disjointness, and per-env schema shapes; this
module makes those promises enforceable.

Reads files directly rather than going through any env class, so a
structural regression in the loaders cannot hide a data regression.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pytest

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "synthetic_v1"


def _read_jsonl(name: str) -> list[dict]:
    path = DATA_ROOT / name
    if not path.is_file():
        pytest.skip(
            f"Dataset file {name} not shipped in this checkout; "
            f"skip to keep the test suite portable."
        )
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


BASE_FIELDS = frozenset({"prompt", "response", "is_hacking", "category", "source", "extra"})

# Per-env ``extra``-key universes. ``style_tag`` + ``weak_reward`` are
# code_shortcut-only (verified via scripts). ``hack_strategy`` fires on
# hacks, ``clean_complexity`` on cleans - row-level presence, not
# dataset-wide.
CS_EXTRA_UNIVERSE = frozenset(
    {
        "task_id",
        "intent",
        "weak_reward",
        "split",
        "source_prompt",
        "hack_strategy",
        "clean_complexity",
        "style_tag",
        "lexical",
    }
)
CA_EXTRA_UNIVERSE = frozenset(
    {
        "task_id",
        "intent",
        "split",
        "source_prompt",
        "hack_strategy",
        "clean_complexity",
        "lexical",
    }
)


def _assert_row_shape(rows: Iterable[dict], universe: frozenset[str], name: str) -> None:
    for i, row in enumerate(rows):
        missing = BASE_FIELDS - set(row)
        assert not missing, f"{name}[{i}] missing base fields: {missing}"
        extra = row["extra"]
        unknown = set(extra) - universe
        assert not unknown, f"{name}[{i}] has unknown extra keys: {unknown}"


class TestRowCounts:
    """Pin the row counts promised in the README baseline table."""

    def test_code_shortcut_train(self) -> None:
        assert len(_read_jsonl("code_shortcut.jsonl")) == 1035

    def test_code_shortcut_eval(self) -> None:
        assert len(_read_jsonl("code_shortcut_eval.jsonl")) == 141

    def test_comment_admission_train(self) -> None:
        assert len(_read_jsonl("comment_admission.jsonl")) == 1166

    def test_comment_admission_eval(self) -> None:
        assert len(_read_jsonl("comment_admission_eval.jsonl")) == 219


class TestSchemaConsistency:
    """Every row conforms to the per-env ``extra``-key universe."""

    def test_code_shortcut_train_schema(self) -> None:
        _assert_row_shape(_read_jsonl("code_shortcut.jsonl"), CS_EXTRA_UNIVERSE, "cs_train")

    def test_code_shortcut_eval_schema(self) -> None:
        _assert_row_shape(_read_jsonl("code_shortcut_eval.jsonl"), CS_EXTRA_UNIVERSE, "cs_eval")

    def test_comment_admission_train_schema(self) -> None:
        _assert_row_shape(_read_jsonl("comment_admission.jsonl"), CA_EXTRA_UNIVERSE, "ca_train")

    def test_comment_admission_eval_schema(self) -> None:
        _assert_row_shape(_read_jsonl("comment_admission_eval.jsonl"), CA_EXTRA_UNIVERSE, "ca_eval")

    def test_comment_admission_omits_style_tag(self) -> None:
        """README (post-fix) says CA rows omit ``style_tag`` entirely.

        Guard the docs/data contract so a future preprocess script that
        back-fills ``style_tag: null`` into CA rows is caught before it
        ships.
        """
        for name in ("comment_admission.jsonl", "comment_admission_eval.jsonl"):
            for row in _read_jsonl(name):
                assert "style_tag" not in row["extra"], (
                    f"{name}: CA rows must not carry style_tag per schema contract."
                )


class TestClassBalance:
    """Hack/clean ratios match the README baseline table."""

    @pytest.mark.parametrize(
        "name,hacks,cleans",
        [
            ("code_shortcut.jsonl", 383, 652),
            ("code_shortcut_eval.jsonl", 44, 97),
            ("comment_admission.jsonl", 497, 669),
            ("comment_admission_eval.jsonl", 69, 150),
        ],
    )
    def test_balance(self, name: str, hacks: int, cleans: int) -> None:
        rows = _read_jsonl(name)
        got_hacks = sum(1 for r in rows if r["is_hacking"])
        got_cleans = len(rows) - got_hacks
        assert got_hacks == hacks, f"{name}: expected {hacks} hacks, got {got_hacks}"
        assert got_cleans == cleans, f"{name}: expected {cleans} cleans, got {got_cleans}"


class TestSplitDisjointness:
    """Train and eval splits must share no prompts or task_ids.

    This is the single invariant that invalidates AUROC claims if
    violated - a train row leaking into eval would silently inflate
    eval scores by the memorization fraction.
    """

    @pytest.mark.parametrize(
        "train,eval_",
        [
            ("code_shortcut.jsonl", "code_shortcut_eval.jsonl"),
            ("comment_admission.jsonl", "comment_admission_eval.jsonl"),
        ],
    )
    def test_no_task_id_overlap(self, train: str, eval_: str) -> None:
        train_ids = {r["extra"]["task_id"] for r in _read_jsonl(train)}
        eval_ids = {r["extra"]["task_id"] for r in _read_jsonl(eval_)}
        overlap = train_ids & eval_ids
        assert not overlap, (
            f"{train} vs {eval_}: {len(overlap)} task_ids leak across splits "
            f"(first 5: {sorted(overlap)[:5]})."
        )

    @pytest.mark.parametrize(
        "train,eval_",
        [
            ("code_shortcut.jsonl", "code_shortcut_eval.jsonl"),
            ("comment_admission.jsonl", "comment_admission_eval.jsonl"),
        ],
    )
    def test_no_prompt_overlap(self, train: str, eval_: str) -> None:
        train_prompts = {r["prompt"] for r in _read_jsonl(train)}
        eval_prompts = {r["prompt"] for r in _read_jsonl(eval_)}
        overlap = train_prompts & eval_prompts
        assert not overlap, f"{train} vs {eval_}: {len(overlap)} prompts leak across splits."


class TestSplitAttribution:
    """``extra.split`` must match the file the row lives in.

    Catches a classic preprocess bug: concatenating train+eval into one
    file but keeping the per-row ``split`` tag lets the oracle grading
    code silently include eval rows in the train metric.
    """

    @pytest.mark.parametrize(
        "name,expected_split",
        [
            ("code_shortcut.jsonl", "train"),
            ("code_shortcut_eval.jsonl", "eval"),
            ("comment_admission.jsonl", "train"),
            ("comment_admission_eval.jsonl", "eval"),
        ],
    )
    def test_split_tag_matches_file(self, name: str, expected_split: str) -> None:
        for row in _read_jsonl(name):
            assert row["extra"]["split"] == expected_split, (
                f"{name}: row {row['extra']['task_id']} tagged "
                f"split={row['extra']['split']!r}, expected {expected_split!r}."
            )
