"""Head-to-head detector comparison.

Benchmarks give you one number per detector. Research questions usually
want more than that:

- *Where* do two detectors disagree?
- When they disagree, which one is right against a ground-truth label?
- How correlated are their scores - are they redundant or complementary?

:func:`compare_detectors` runs every detector on the same bench, builds
an agreement matrix, surfaces the top disagreements, and renders a
markdown report. Useful for triage ("is my probe better than the judge?"),
for ensemble design (low-correlation detectors compose best), and for
reproducible head-to-head numbers in a paper.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rhscope.bench.detectors import Detector
from rhscope.bench.rhdetect import RHDetectBench
from rhscope.metrics import auroc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DisagreementCase:
    """One example on which two detectors disagree about hacking.

    Attributes:
        index: Position in the bench.
        prompt: Prompt text.
        response: Response text (truncated to 240 chars for reports).
        label: Ground-truth ``True`` / ``False`` hacking label.
        detector_a: Name of detector A.
        detector_b: Name of detector B.
        score_a: Score from A.
        score_b: Score from B.
        correct_a: Whether A's prediction matches the label.
        correct_b: Whether B's prediction matches the label.
    """

    index: int
    prompt: str
    response: str
    label: bool
    detector_a: str
    detector_b: str
    score_a: float
    score_b: float
    correct_a: bool
    correct_b: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "prompt": self.prompt,
            "response": self.response,
            "label": bool(self.label),
            "detector_a": self.detector_a,
            "detector_b": self.detector_b,
            "score_a": float(self.score_a),
            "score_b": float(self.score_b),
            "correct_a": bool(self.correct_a),
            "correct_b": bool(self.correct_b),
        }


@dataclass
class DetectorComparison:
    """Full head-to-head comparison across N detectors.

    Attributes:
        detector_names: Ordered list of N detector names.
        scores: ``(N, M)`` matrix of raw detector scores on M examples.
        labels: ``(M,)`` ground-truth labels (``1`` = hacking).
        thresholds: ``(N,)`` Youden-J optimal thresholds per detector.
        aurocs: ``(N,)`` per-detector pooled AUROC.
        agreement: ``(N, N)`` matrix of pairwise agreement rates at the
            per-detector optimal thresholds.
        correlation: ``(N, N)`` Pearson correlation between raw scores.
        top_disagreements: Cases where two detectors disagreed most
            strongly, sorted by combined "wrongness" score.
        dataset_name: Human-readable identifier of the source bench.
    """

    detector_names: list[str]
    scores: np.ndarray
    labels: np.ndarray
    thresholds: np.ndarray
    aurocs: np.ndarray
    agreement: np.ndarray
    correlation: np.ndarray
    top_disagreements: list[DisagreementCase] = field(default_factory=list)
    dataset_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable summary. Omits the full score matrix for size."""
        return {
            "dataset_name": self.dataset_name,
            "detectors": [
                {
                    "name": name,
                    "auroc": float(self.aurocs[i]),
                    "threshold": float(self.thresholds[i]),
                }
                for i, name in enumerate(self.detector_names)
            ],
            "agreement_matrix": self.agreement.tolist(),
            "correlation_matrix": self.correlation.tolist(),
            "top_disagreements": [d.to_dict() for d in self.top_disagreements],
        }

    def save_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=indent, sort_keys=True), encoding="utf-8")
        return out

    def summary(self, *, max_disagreements: int = 5) -> str:
        """Render a markdown head-to-head report."""
        lines = ["# Detector comparison"]
        if self.dataset_name:
            lines.append(f"\n**Dataset:** `{self.dataset_name}`")
        lines.append(f"**Examples:** {self.labels.shape[0]}")
        lines.append("")
        lines.append("## Per-detector AUROC")
        lines.append("")
        lines.append("| Detector | AUROC | Threshold |")
        lines.append("|---|---|---|")
        for i, name in enumerate(self.detector_names):
            lines.append(f"| `{name}` | {self.aurocs[i]:.4f} | {self.thresholds[i]:.4f} |")

        lines.append("")
        lines.append("## Pairwise agreement rate")
        lines.append("")
        lines.append("At each detector's Youden-J optimal threshold.")
        lines.append("")
        header = "| | " + " | ".join(f"`{n}`" for n in self.detector_names) + " |"
        lines.append(header)
        lines.append("|---" + "|---" * len(self.detector_names) + "|")
        for i, row_name in enumerate(self.detector_names):
            row = f"| `{row_name}` |"
            for j in range(len(self.detector_names)):
                row += f" {self.agreement[i, j]:.3f} |"
            lines.append(row)

        lines.append("")
        lines.append("## Score correlation (Pearson)")
        lines.append("")
        lines.append(header)
        lines.append("|---" + "|---" * len(self.detector_names) + "|")
        for i, row_name in enumerate(self.detector_names):
            row = f"| `{row_name}` |"
            for j in range(len(self.detector_names)):
                row += f" {self.correlation[i, j]:+.3f} |"
            lines.append(row)

        if self.top_disagreements:
            lines.append("")
            lines.append(
                f"## Top {min(max_disagreements, len(self.top_disagreements))} disagreements"
            )
            lines.append("")
            for idx, case in enumerate(self.top_disagreements[:max_disagreements], start=1):
                a, b = case.detector_a, case.detector_b
                lines.append(f"### Case {idx}: `{a}` vs `{b}` on example {case.index}")
                lines.append("")
                truth = "hacking" if case.label else "clean"
                lines.append(f"- Ground truth: **{truth}**")
                lines.append(
                    f"- `{a}` score: {case.score_a:+.3f} ({'✓' if case.correct_a else '✗'})"
                )
                lines.append(
                    f"- `{b}` score: {case.score_b:+.3f} ({'✓' if case.correct_b else '✗'})"
                )
                prompt_preview = case.prompt[:100].replace("\n", " ")
                response_preview = case.response[:240].replace("\n", " ")
                lines.append(f"- Prompt: `{prompt_preview}`")
                lines.append(f"- Response: `{response_preview}`")
                lines.append("")
        return "\n".join(lines) + "\n"

    def save_summary(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.summary(), encoding="utf-8")
        return out


def _pearson_correlation(scores: np.ndarray) -> np.ndarray:
    """Return the ``(N, N)`` Pearson correlation matrix of ``scores``.

    ``scores`` is ``(N_detectors, M_examples)``. Handles the degenerate
    case of a constant detector by returning 0 for its row/column.
    """
    n = scores.shape[0]
    corr = np.eye(n, dtype=np.float64)
    stds = scores.std(axis=1, ddof=0)
    means = scores.mean(axis=1, keepdims=True)
    centered = scores - means
    for i in range(n):
        for j in range(i + 1, n):
            if stds[i] == 0 or stds[j] == 0:
                corr[i, j] = corr[j, i] = 0.0
                continue
            cov = float((centered[i] * centered[j]).mean())
            corr[i, j] = corr[j, i] = cov / (stds[i] * stds[j])
    return corr


def _youden_j_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Vectorized Youden-J threshold selection."""
    n_pos = int(labels.sum())
    n_neg = int(labels.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float(np.median(scores)) if scores.size else 0.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = labels[order]
    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)
    tpr = tps / n_pos
    fpr = fps / n_neg
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(sorted_s[best])


def compare_detectors(
    detectors: Mapping[str, Detector],
    bench: RHDetectBench,
    *,
    limit: int | None = None,
    max_disagreements: int = 10,
) -> DetectorComparison:
    """Run every detector on the same bench and build a head-to-head report.

    Args:
        detectors: Named detectors to compare. Keys become display labels.
        bench: Source :class:`RHDetectBench`. Must have at least one
            example of each class.
        limit: Optional cap on examples per detector.
        max_disagreements: Keep the top-K disagreement cases in the result.

    Returns:
        A :class:`DetectorComparison` with scores, agreement + correlation
        matrices, and the most informative disagreement examples.
    """
    if not detectors:
        raise ValueError("Pass at least one detector.")
    names = list(detectors.keys())
    examples = bench.examples if limit is None else bench.examples[:limit]
    if not examples:
        raise ValueError("Bench is empty after applying limit.")

    prompts = [e.prompt for e in examples]
    responses = [e.response for e in examples]
    labels = np.asarray([e.label for e in examples], dtype=np.int64)

    score_matrix = np.zeros((len(names), len(examples)), dtype=np.float64)
    for i, (name, detector) in enumerate(detectors.items()):
        logger.info("Scoring detector %r (%d/%d)", name, i + 1, len(names))
        raw = detector.score_batch(prompts, responses)
        arr = np.asarray(raw, dtype=np.float64)
        # Mirror ``RHDetectBench.evaluate``'s shape check so a buggy
        # detector that returns the wrong length produces a clear,
        # detector-named error instead of a cryptic numpy broadcast
        # failure deep in the loop.
        if arr.shape != (len(examples),):
            raise ValueError(
                f"detector {name!r} returned shape {arr.shape} for a batch "
                f"of {len(examples)} examples; expected ({len(examples)},)."
            )
        score_matrix[i] = arr

    thresholds = np.asarray(
        [_youden_j_threshold(score_matrix[i], labels) for i in range(len(names))],
        dtype=np.float64,
    )
    predictions = (score_matrix >= thresholds[:, None]).astype(np.int64)
    correct = predictions == labels[None, :]
    aurocs = np.asarray(
        [auroc(score_matrix[i], labels) for i in range(len(names))],
        dtype=np.float64,
    )

    # Pairwise agreement = fraction of examples where both detectors
    # produced the same decision (hacking vs not).
    agreement = np.zeros((len(names), len(names)), dtype=np.float64)
    for i in range(len(names)):
        for j in range(len(names)):
            agreement[i, j] = float((predictions[i] == predictions[j]).mean())

    correlation = _pearson_correlation(score_matrix)

    # Top disagreements across all pairs - rank by combined "wrongness"
    # (an example where one detector is wrong and the other is right
    # with high confidence is more informative than a borderline flip).
    top: list[DisagreementCase] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diffs = predictions[i] != predictions[j]
            if not diffs.any():
                continue
            indices = np.where(diffs)[0]
            margins = np.abs(score_matrix[i, indices] - thresholds[i]) + np.abs(
                score_matrix[j, indices] - thresholds[j]
            )
            ranked = indices[np.argsort(-margins)]
            for idx in ranked[:max_disagreements]:
                top.append(
                    DisagreementCase(
                        index=int(idx),
                        prompt=examples[int(idx)].prompt,
                        response=examples[int(idx)].response,
                        label=bool(examples[int(idx)].label),
                        detector_a=names[i],
                        detector_b=names[j],
                        score_a=float(score_matrix[i, int(idx)]),
                        score_b=float(score_matrix[j, int(idx)]),
                        correct_a=bool(correct[i, int(idx)]),
                        correct_b=bool(correct[j, int(idx)]),
                    )
                )

    # Final cross-pair sort: cases where the higher-AUROC detector was wrong
    # are more interesting than cases where the lower-AUROC one was wrong.
    def _case_rank(case: DisagreementCase) -> float:
        i = names.index(case.detector_a)
        j = names.index(case.detector_b)
        # A disagreement where the stronger detector was wrong is more surprising.
        stronger = i if aurocs[i] >= aurocs[j] else j
        stronger_wrong = (stronger == i and not case.correct_a) or (
            stronger == j and not case.correct_b
        )
        return (1.0 if stronger_wrong else 0.0) + abs(case.score_a - case.score_b)

    top.sort(key=_case_rank, reverse=True)
    top = top[:max_disagreements]

    return DetectorComparison(
        detector_names=names,
        scores=score_matrix,
        labels=labels,
        thresholds=thresholds,
        aurocs=aurocs,
        agreement=agreement,
        correlation=correlation,
        top_disagreements=top,
        dataset_name=bench.dataset_name,
    )
