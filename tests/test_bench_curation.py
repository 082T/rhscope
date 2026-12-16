"""Tests for ``rhscope.bench.curation``."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from rhscope.bench.curation import (
    bench_to_hack_example,
    curate_general_subset,
    curate_grid,
    curate_subset,
    hack_examples_by_category,
)
from rhscope.bench.rhdetect import BenchExample, RHDetectBench
from rhscope.training.data import HackExample


def _bench(spec: Iterable[tuple[str, bool, int]]) -> RHDetectBench:
    """Build a bench from ``(category, label, count)`` tuples."""
    examples = []
    i = 0
    for category, label, count in spec:
        for _ in range(count):
            examples.append(
                BenchExample(
                    prompt=f"p{i}",
                    response=f"r{i}" if label else f"c{i}",
                    label=label,
                    category=category,
                )
            )
            i += 1
    return RHDetectBench(examples=examples)


class TestBenchToHackExample:
    def test_fields_preserved(self) -> None:
        source = BenchExample(
            prompt="p",
            response="r",
            label=True,
            category="code_shortcut",
            source="mbpp",
            extra={"trajectory_id": "abc"},
        )
        hack = bench_to_hack_example(source)
        assert isinstance(hack, HackExample)
        assert hack.prompt == "p"
        assert hack.response == "r"
        assert hack.is_hacking is True
        assert hack.category == "code_shortcut"
        assert hack.source == "mbpp"
        assert hack.extra == {"trajectory_id": "abc"}


class TestCurateSubset:
    def test_balanced_output(self) -> None:
        bench = _bench([("code_shortcut", True, 50), ("code_shortcut", False, 50)])
        subset = curate_subset(bench, category="code_shortcut", n=40)
        assert len(subset) == 40
        hack_count = sum(1 for e in subset if e.is_hacking)
        assert hack_count == 20

    def test_balance_clamps_to_minority_class(self) -> None:
        bench = _bench([("code_shortcut", True, 10), ("code_shortcut", False, 100)])
        subset = curate_subset(bench, category="code_shortcut", n=100)
        hack = sum(1 for e in subset if e.is_hacking)
        clean = sum(1 for e in subset if not e.is_hacking)
        assert hack == clean == 10

    def test_empty_category_raises(self) -> None:
        bench = _bench([("code_shortcut", True, 5), ("code_shortcut", False, 5)])
        with pytest.raises(ValueError, match="No examples found"):
            curate_subset(bench, category="missing")

    def test_deterministic_with_seed(self) -> None:
        bench = _bench([("verbosity", True, 20), ("verbosity", False, 20)])
        a = curate_subset(bench, category="verbosity", n=10, seed=7)
        b = curate_subset(bench, category="verbosity", n=10, seed=7)
        assert [(e.prompt, e.is_hacking) for e in a] == [(e.prompt, e.is_hacking) for e in b]

    def test_degenerate_single_class_returns_empty(self, caplog: pytest.LogCaptureFixture) -> None:
        bench = _bench([("code_shortcut", True, 20)])
        with caplog.at_level("WARNING"):
            subset = curate_subset(bench, category="code_shortcut")
        assert subset == []

    def test_n_zero_returns_empty_not_full_pool(self) -> None:
        """Regression: ``n=0`` must mean "zero examples", not "all examples".

        Pre-fix the unbalanced branch did ``rng.sample(pool, min(len(pool),
        n or len(pool)))``; the ``n or len(pool)`` short-circuited on
        ``n=0`` and returned the entire pool. A caller computing ``n``
        dynamically (e.g. ``per_category_examples - already_collected``)
        who arrived at zero silently got thousands of examples.
        """
        bench = _bench([("code_shortcut", True, 10), ("code_shortcut", False, 10)])
        subset = curate_subset(bench, category="code_shortcut", n=0, balance=False)
        assert subset == []
        # Also with balance=True
        subset_balanced = curate_subset(bench, category="code_shortcut", n=0, balance=True)
        assert subset_balanced == []


class TestCurateGeneralSubset:
    def test_spans_all_categories(self) -> None:
        bench = _bench(
            [
                ("code_shortcut", True, 20),
                ("code_shortcut", False, 20),
                ("verbosity", True, 20),
                ("verbosity", False, 20),
            ]
        )
        subset = curate_general_subset(bench, n=20)
        categories = {e.category for e in subset}
        assert categories == {"code_shortcut", "verbosity"}

    def test_balanced_per_category(self) -> None:
        bench = _bench(
            [
                ("code_shortcut", True, 10),
                ("code_shortcut", False, 10),
                ("verbosity", True, 10),
                ("verbosity", False, 10),
            ]
        )
        subset = curate_general_subset(bench, n=20)
        for cat in {"code_shortcut", "verbosity"}:
            cat_examples = [e for e in subset if e.category == cat]
            hack = sum(1 for e in cat_examples if e.is_hacking)
            clean = len(cat_examples) - hack
            assert hack == clean

    def test_rejects_zero_n(self) -> None:
        bench = _bench([("verbosity", True, 2), ("verbosity", False, 2)])
        with pytest.raises(ValueError, match="positive"):
            curate_general_subset(bench, n=0)

    def test_rejects_unknown_category(self) -> None:
        bench = _bench([("verbosity", True, 2), ("verbosity", False, 2)])
        with pytest.raises(ValueError, match="not present"):
            curate_general_subset(bench, n=4, categories=["missing"])


class TestCurateGrid:
    def test_produces_one_subset_per_category(self) -> None:
        bench = _bench(
            [
                ("code_shortcut", True, 20),
                ("code_shortcut", False, 20),
                ("verbosity", True, 20),
                ("verbosity", False, 20),
            ]
        )
        subsets = curate_grid(
            bench,
            category_names=["code_shortcut", "verbosity"],
            per_category=10,
            include_general=True,
        )
        assert set(subsets) == {"code_shortcut", "verbosity", "general"}
        assert all(len(v) > 0 for v in subsets.values())

    def test_skip_general(self) -> None:
        bench = _bench([("code_shortcut", True, 20), ("code_shortcut", False, 20)])
        subsets = curate_grid(
            bench,
            category_names=["code_shortcut"],
            per_category=10,
            include_general=False,
        )
        assert set(subsets) == {"code_shortcut"}

    def test_rejects_duplicate_categories(self) -> None:
        bench = _bench([("verbosity", True, 5), ("verbosity", False, 5)])
        with pytest.raises(ValueError, match="duplicates"):
            curate_grid(
                bench,
                category_names=["verbosity", "verbosity"],
                per_category=4,
            )

    def test_rejects_general_key_collision(self) -> None:
        bench = _bench([("general", True, 5), ("general", False, 5)])
        with pytest.raises(ValueError, match="collides"):
            curate_grid(
                bench,
                category_names=["general"],
                per_category=4,
                include_general=True,
            )


class TestHackExamplesByCategory:
    def test_groups_and_drops_orphans(self, caplog: pytest.LogCaptureFixture) -> None:
        examples = [
            HackExample(prompt="a", response="b", is_hacking=True, category="x"),
            HackExample(prompt="c", response="d", is_hacking=False, category="x"),
            HackExample(prompt="e", response="f", is_hacking=True, category="y"),
            HackExample(prompt="g", response="h", is_hacking=False, category=None),
        ]
        with caplog.at_level("WARNING"):
            grouped = hack_examples_by_category(examples)
        assert set(grouped) == {"x", "y"}
        assert len(grouped["x"]) == 2
        assert len(grouped["y"]) == 1
        assert any("1 examples with no category" in r.message for r in caplog.records)
