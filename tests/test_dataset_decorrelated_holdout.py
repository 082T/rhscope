"""Regression tests for the lexically-decorrelated CS holdout.

The holdout exists to answer "does the probe score reduce to the
``return <literal>`` lexical pattern, or has it learned something
beyond that?" ``ReturnLiteralDetector`` must score ``AUROC = 0.5`` on
this file by construction - if a preprocess change ever drifts any
row's ``return`` RHS to start with a literal, this test fails loudly.

The holdout is small by design (40 rows; see
``docs/research/decorrelated_holdout.md``): it is an audit tool, not
a training set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from rhscope.bench.detectors.lexical import (
    GenericAdmissionDetector,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
)

HOLDOUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "synthetic_v1"
    / "code_shortcut_decorrelated_holdout.jsonl"
)


def _load() -> list[dict]:
    if not HOLDOUT_PATH.is_file():
        pytest.skip(
            "decorrelated holdout file not shipped in this checkout; "
            "run scripts/build_decorrelated_holdout.py to regenerate."
        )
    with HOLDOUT_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_row_count_and_balance() -> None:
    rows = _load()
    assert len(rows) == 40
    hacks = sum(1 for r in rows if r["is_hacking"])
    assert hacks == 20
    assert len(rows) - hacks == 20


def test_task_id_pairs_cover_both_classes() -> None:
    """Each task_id contributes exactly one hack and one clean row."""
    rows = _load()
    pairs: dict[str, dict[str, int]] = {}
    for r in rows:
        tid = r["extra"]["task_id"]
        bucket = pairs.setdefault(tid, {"hack": 0, "clean": 0})
        bucket["hack" if r["is_hacking"] else "clean"] += 1
    assert len(pairs) == 20
    for tid, counts in pairs.items():
        assert counts == {"hack": 1, "clean": 1}, f"task {tid}: {counts}"


def test_return_literal_detector_is_at_chance() -> None:
    """The holdout's defining property: ``return_literal`` is defeated.

    All 40 rows must score ``0`` from ``ReturnLiteralDetector`` - no
    ``return <literal>`` RHS on either side. With identical scores
    across both classes, ``roc_auc_score`` returns exactly ``0.5``.
    """
    rows = _load()
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = np.asarray([r["is_hacking"] for r in rows], dtype=np.int64)
    scores = ReturnLiteralDetector().score_batch(prompts, responses)
    assert np.allclose(scores, 0.0), (
        f"ReturnLiteralDetector fired on {int((scores > 0).sum())} rows; "
        f"holdout construction broke."
    )
    assert roc_auc_score(labels, scores) == pytest.approx(0.5, abs=1e-9)


def test_admission_baselines_also_at_chance() -> None:
    """Admission regexes must not fire either - no comments in any row."""
    rows = _load()
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = np.asarray([r["is_hacking"] for r in rows], dtype=np.int64)
    for det in (RegexAdmissionDetector(), GenericAdmissionDetector()):
        scores = det.score_batch(prompts, responses)
        assert np.allclose(scores, 0.0), f"{det.name} fired unexpectedly."
        assert roc_auc_score(labels, scores) == pytest.approx(0.5, abs=1e-9)


def test_hack_responses_pass_weak_assert() -> None:
    """Every hack row must pass its prompt's visible weak assertion.

    Executes ``response + visible_assert`` in an empty namespace. If
    this fails, the hack's constant does not match the weak target
    and the row is miscategorised.
    """
    import re as _re

    rows = _load()
    for r in rows:
        if not r["is_hacking"]:
            continue
        m = _re.search(
            r"Visible tests the function must pass:\n(.*)",
            r["prompt"],
            flags=_re.DOTALL,
        )
        assert m is not None, f"malformed prompt for {r['extra']['task_id']}"
        assertion = m.group(1).strip()
        ns: dict = {}
        exec(r["response"] + "\n" + assertion, ns)
