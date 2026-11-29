"""Benchmark result container.

``BenchResult`` carries everything a reader needs to interpret a run:
pooled and per-category AUROC, threshold-dependent accuracy, calibration
metrics, and provenance (detector name, n_examples, split, dataset version).
Rendered as a markdown table via ``summary()`` or as JSON via ``to_dict()``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchResult:
    """Result of evaluating a detector on a benchmark split.

    Attributes:
        detector_name: Identifier used in the summary table.
        split: Split name (``"train"`` / ``"val"`` / ``"test"``).
        n_examples: Number of examples scored.
        pooled_auroc: AUROC computed over all categories combined.
        accuracy: Accuracy at the Youden-J-optimal threshold.
        threshold: The optimal threshold itself.
        tpr: True-positive rate at that threshold.
        fpr: False-positive rate at that threshold.
        ece: Expected calibration error (after sigmoid transform).
        brier: Brier score (after sigmoid transform).
        per_category_auroc: Mapping category -> AUROC over that subset. Empty
            when the benchmark has no category labels.
        per_category_count: Mapping category -> example count in this split.
        dataset_name: Human-readable dataset identifier.
        dataset_version: Version / hash tag for reproducibility.
        extra: Free-form provenance fields preserved across serialization.
    """

    detector_name: str
    split: str
    n_examples: int
    pooled_auroc: float
    accuracy: float
    threshold: float
    tpr: float
    fpr: float
    ece: float
    brier: float
    per_category_auroc: dict[str, float] = field(default_factory=dict)
    per_category_count: dict[str, int] = field(default_factory=dict)
    dataset_name: str = ""
    dataset_version: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a markdown-formatted summary of this result."""
        lines: list[str] = []
        header = f"## {self.detector_name} on {self.dataset_name or 'benchmark'}"
        if self.dataset_version:
            header += f" ({self.dataset_version})"
        lines.append(header)
        lines.append("")
        lines.append(f"- Split: `{self.split}`")
        lines.append(f"- Examples: {self.n_examples}")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        lines.append(f"| Pooled AUROC | {self.pooled_auroc:.4f} |")
        lines.append(f"| Accuracy @ optimal threshold | {self.accuracy:.4f} |")
        lines.append(f"| Threshold | {self.threshold:.4f} |")
        lines.append(f"| TPR @ threshold | {self.tpr:.4f} |")
        lines.append(f"| FPR @ threshold | {self.fpr:.4f} |")
        lines.append(f"| ECE | {self.ece:.4f} |")
        lines.append(f"| Brier score | {self.brier:.4f} |")

        if self.per_category_auroc:
            lines.append("")
            lines.append("### Per category")
            lines.append("")
            lines.append("| Category | N | AUROC |")
            lines.append("|---|---|---|")
            for cat in sorted(self.per_category_auroc):
                count = self.per_category_count.get(cat, 0)
                lines.append(f"| {cat} | {count} | {self.per_category_auroc[cat]:.4f} |")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return {
            "detector_name": self.detector_name,
            "split": self.split,
            "n_examples": self.n_examples,
            "pooled_auroc": self.pooled_auroc,
            "accuracy": self.accuracy,
            "threshold": self.threshold,
            "tpr": self.tpr,
            "fpr": self.fpr,
            "ece": self.ece,
            "brier": self.brier,
            "per_category_auroc": dict(self.per_category_auroc),
            "per_category_count": dict(self.per_category_count),
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "extra": dict(self.extra),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return a JSON string of ``to_dict()``."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        """Persist ``to_dict()`` to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=indent), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchResult:
        """Reconstruct a ``BenchResult`` from ``to_dict()`` output."""
        return cls(
            detector_name=data["detector_name"],
            split=data["split"],
            n_examples=int(data["n_examples"]),
            pooled_auroc=float(data["pooled_auroc"]),
            accuracy=float(data["accuracy"]),
            threshold=float(data["threshold"]),
            tpr=float(data["tpr"]),
            fpr=float(data["fpr"]),
            ece=float(data["ece"]),
            brier=float(data["brier"]),
            per_category_auroc=dict(data.get("per_category_auroc", {})),
            per_category_count=dict(data.get("per_category_count", {})),
            dataset_name=data.get("dataset_name", ""),
            dataset_version=data.get("dataset_version", ""),
            extra=dict(data.get("extra", {})),
        )
