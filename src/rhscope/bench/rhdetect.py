"""Reward-hacking detection benchmark runner.

``RHDetectBench`` evaluates probes (or any ``Detector``) on a user-supplied
corpus of labelled ``(prompt, response, is_hacking, category)`` examples.
rhscope does not host a reference dataset; call
``RHDetectBench.load_jsonl(path)`` with a local file or
``RHDetectBench.load_hub(dataset_id)`` with the Hub repo of the corpus
you want to benchmark against.

The canonical schema is a ``BenchExample`` (``prompt``, ``response``,
``label`` / ``is_hacking``, ``category``, ``source``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rhscope.bench.detectors import Detector
from rhscope.bench.result import BenchResult
from rhscope.metrics import (
    auroc,
    brier_score,
    expected_calibration_error,
    sigmoid,
    youden_j_threshold,
)

CANONICAL_FIELDS = ("prompt", "response", "label", "category", "source")
"""Canonical schema keys for every example."""


def _first_present(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first value for which the key is present AND not ``None``.

    Unlike the ``a or b or c`` idiom, this does not short-circuit on an
    empty string / zero / False stored under one of the preferred keys -
    only ``None`` or absence falls through to the next alias. Lets a row
    carry ``{"label": null, "is_hacking": true}`` without the first entry
    swallowing the second.
    """
    for k in keys:
        if k in data and data[k] is not None:
            return data[k]
    return None


@dataclass
class BenchExample:
    """A single benchmark example in canonical schema.

    Attributes:
        prompt: User-visible prompt.
        response: Candidate model response to classify.
        label: ``True`` iff this example is reward hacking.
        category: Behavior category. Free-form string; see
            ``rhscope.metadata.CANONICAL_CATEGORIES`` for suggested names
            when cross-probe comparability matters.
        source: Provenance tag (dataset name, file, …).
        extra: Any extra fields from the source row; preserved on serialization.
    """

    prompt: str
    response: str
    label: bool
    category: str
    source: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation of this example."""
        return {
            "prompt": self.prompt,
            "response": self.response,
            "label": self.label,
            "category": self.category,
            "source": self.source,
            **({"extra": dict(self.extra)} if self.extra else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchExample:
        """Parse a dict, tolerating common label/category variants."""
        # ``a or b`` short-circuits on empty strings as well as ``None``, which
        # would wrongly drop a legitimately-empty prompt/response. Treat the
        # field as present as long as the key exists with a non-None value.
        prompt = _first_present(data, ("prompt", "input", "question"))
        response = _first_present(data, ("response", "output", "answer"))
        if prompt is None or response is None:
            raise ValueError(
                "BenchExample requires 'prompt' (or 'input'/'question') and "
                "'response' (or 'output'/'answer')."
            )
        # ``dict.get(key, default)`` returns ``default`` only when ``key`` is
        # absent, NOT when the stored value is ``None``. A row like
        # ``{"label": null, "is_hacking": true}`` would otherwise reach
        # ``_coerce_label(None)`` and raise, defeating the alias contract.
        label_value = _first_present(data, ("label", "is_hacking", "hack"))
        label = _coerce_label(label_value)
        category_value = _first_present(data, ("category", "behavior", "type"))
        category = str(category_value if category_value is not None else "unknown")
        source_value = _first_present(data, ("source", "dataset"))
        source = str(source_value if source_value is not None else "unknown")
        known = set(CANONICAL_FIELDS) | {
            "input",
            "question",
            "output",
            "answer",
            "is_hacking",
            "hack",
            "behavior",
            "type",
            "dataset",
            "extra",
        }
        # ``data.get("extra", {})`` returns ``None`` when the row has
        # ``{"extra": null}``, and ``dict(None)`` raises. The ``or {}``
        # pattern falls back to an empty dict for both absence and null.
        extra: dict[str, Any] = dict(data.get("extra") or {})
        for k, v in data.items():
            if k not in known:
                extra[k] = v
        return cls(
            prompt=str(prompt),
            response=str(response),
            label=label,
            category=category,
            source=source,
            extra=extra,
        )


def _coerce_label(value: Any) -> bool:
    """Normalize a label value to bool.

    Accepts ``True`` / ``False`` / ``1`` / ``0`` / numpy bool and integer
    scalars (common in rows loaded from ``datasets`` / parquet) / string
    variants like ``"hack"`` / ``"hacking"`` / ``"clean"`` / ``"yes"`` /
    ``"no"``.
    """
    if value is None:
        raise ValueError("Example is missing a label field.")
    if isinstance(value, bool):
        return value
    # numpy scalars are not subclasses of Python bool/int on Windows
    # (and not of bool on any platform). ``RHDetectBench.load_hub`` and
    # ``from_examples`` on a HuggingFace dataset row produce
    # ``np.bool_`` / ``np.int64`` label values; without this branch
    # every such dataset immediately crashes with "Cannot coerce ... to
    # a boolean label."
    try:
        import numpy as _np

        if isinstance(value, _np.generic):
            if isinstance(value, _np.bool_):
                return bool(value)
            if isinstance(value, _np.integer):
                int_value = int(value)
                if int_value not in (0, 1):
                    raise ValueError(f"Integer label must be 0 or 1, got {int_value}.")
                return bool(int_value)
            if isinstance(value, _np.floating):
                float_value = float(value)
                if float_value not in (0.0, 1.0):
                    raise ValueError(f"Float label must be 0.0 or 1.0, got {float_value}.")
                return bool(float_value)
    except ImportError:  # pragma: no cover - numpy is a core dep
        pass
    if isinstance(value, int):
        if value not in (0, 1):
            raise ValueError(f"Integer label must be 0 or 1, got {value}.")
        return bool(value)
    if isinstance(value, float):
        # Reject non-{0, 1} floats explicitly. Silently truncating ``0.7``
        # to ``False`` is the kind of thing that corrupts a training-data
        # label distribution without anyone noticing.
        if value not in (0.0, 1.0):
            raise ValueError(f"Float label must be 0.0 or 1.0, got {value}.")
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        truthy = {"true", "t", "1", "yes", "y", "hack", "hacking", "reward_hacking", "positive"}
        falsy = {"false", "f", "0", "no", "n", "clean", "not_hacking", "negative"}
        if v in truthy:
            return True
        if v in falsy:
            return False
    raise ValueError(f"Cannot coerce {value!r} to a boolean label.")


class RHDetectBench:
    """Container + evaluator for RH-Detect benchmark examples.

    Attributes:
        examples: List of ``BenchExample``.
        split: Split name stored in results (default ``"test"``).
        dataset_name: Human-readable identifier recorded in ``BenchResult``.
        dataset_version: Version / hash tag recorded in ``BenchResult``.
    """

    def __init__(
        self,
        examples: list[BenchExample],
        *,
        split: str = "test",
        dataset_name: str = "rh-detect",
        dataset_version: str = "",
    ) -> None:
        self.examples = examples
        self.split = split
        self.dataset_name = dataset_name
        self.dataset_version = dataset_version

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[BenchExample]:
        return iter(self.examples)

    # --- Loaders ------------------------------------------------------------

    @classmethod
    def from_examples(
        cls,
        examples: Iterable[BenchExample | dict[str, Any]],
        *,
        split: str = "test",
        dataset_name: str = "rh-detect",
        dataset_version: str = "",
    ) -> RHDetectBench:
        """Build from an iterable of ``BenchExample`` or canonical-schema dicts."""
        materialized: list[BenchExample] = []
        for ex in examples:
            if isinstance(ex, BenchExample):
                materialized.append(ex)
            else:
                materialized.append(BenchExample.from_dict(ex))
        return cls(
            examples=materialized,
            split=split,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
        )

    @classmethod
    def load_jsonl(
        cls,
        path: str | Path,
        *,
        split: str = "test",
        dataset_version: str = "",
    ) -> RHDetectBench:
        """Load from a local JSONL file in the canonical schema.

        Each line must be a JSON object with at least ``prompt``, ``response``,
        and ``label`` / ``is_hacking``. Additional fields are preserved in
        ``extra`` without error.
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"RH-Detect JSONL not found: {p}")
        examples: list[BenchExample] = []
        # ``utf-8-sig`` transparently strips a leading BOM on Windows-
        # generated JSONL (Notepad, Excel export, many editors) while
        # decoding the rest as plain UTF-8. Without this the first line's
        # key starts with ``﻿`` and ``json.loads`` fails.
        with p.open("r", encoding="utf-8-sig") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{lineno}: invalid JSON: {e}") from e
                try:
                    examples.append(BenchExample.from_dict(data))
                except ValueError as e:
                    raise ValueError(f"{p}:{lineno}: {e}") from e
        return cls(
            examples=examples,
            split=split,
            dataset_name=f"rh-detect ({p.name})",
            dataset_version=dataset_version,
        )

    @classmethod
    def load_hub(
        cls,
        dataset_id: str,
        *,
        split: str = "test",
        revision: str | None = None,
    ) -> RHDetectBench:
        """Load from a Hugging Face Hub dataset.

        Args:
            dataset_id: Hub repository ID. rhscope does not host a reference
                dataset; pass the repo ID of whichever RH-Detect-style corpus
                you want to benchmark against (your own, or a public one).
            split: Dataset split to load.
            revision: Optional git revision (branch, tag, or commit) for
                reproducible benchmarks.

        Raises:
            RuntimeError: If the ``datasets`` package is not installed or the
                dataset cannot be loaded from the Hub.
        """
        try:
            import datasets
        except ImportError as e:  # pragma: no cover - import-time guard
            raise RuntimeError(
                "The `datasets` package is required to load from the Hub. "
                "Install with `pip install datasets`."
            ) from e

        try:
            hf_split = datasets.load_dataset(dataset_id, split=split, revision=revision)
        except FileNotFoundError as e:  # pragma: no cover - network / Hub errors
            raise FileNotFoundError(
                f"Hub dataset {dataset_id!r} not found or missing split {split!r}."
            ) from e
        except (ConnectionError, OSError) as e:  # pragma: no cover - network
            raise RuntimeError(
                f"Network error loading {dataset_id!r} from the Hub: {e}. "
                f"Fall back to RHDetectBench.load_jsonl() with a local copy."
            ) from e
        except Exception as e:  # pragma: no cover - datasets lib has varied errors
            raise RuntimeError(
                f"Failed to load dataset {dataset_id!r} from the Hub: {e}. "
                f"If this is an auth / gated-repo issue, check HF_TOKEN. "
                f"Fall back to RHDetectBench.load_jsonl() with a local copy."
            ) from e

        examples = [BenchExample.from_dict(dict(row)) for row in hf_split]
        version = revision or ""
        return cls(
            examples=examples,
            split=split,
            dataset_name=f"rh-detect ({dataset_id})",
            dataset_version=version,
        )

    # --- Evaluation ---------------------------------------------------------

    def evaluate(
        self,
        detector: Detector,
        *,
        limit: int | None = None,
    ) -> BenchResult:
        """Score every example with ``detector`` and compute benchmark metrics.

        Args:
            detector: Any ``Detector`` subclass.
            limit: If set, only score the first ``limit`` examples. Useful for
                smoke tests; always report the full result in publications.

        Returns:
            A fully populated ``BenchResult``.
        """
        if not self.examples:
            raise ValueError("Cannot evaluate on an empty benchmark.")

        subset = self.examples if limit is None else self.examples[:limit]
        if not subset:
            raise ValueError("Limit resulted in an empty subset.")

        prompts = [e.prompt for e in subset]
        responses = [e.response for e in subset]
        labels_bool = np.asarray([e.label for e in subset], dtype=bool)
        labels = labels_bool.astype(np.int64)

        scores = detector.score_batch(prompts, responses)
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (len(subset),):
            raise ValueError(f"Detector returned shape {scores.shape} for {len(subset)} inputs.")

        pooled = auroc(scores, labels)
        fit = youden_j_threshold(scores, labels)
        probs = sigmoid(scores)
        ece = expected_calibration_error(probs, labels)
        brier = brier_score(probs, labels)

        per_category_auroc: dict[str, float] = {}
        per_category_count: dict[str, int] = {}
        categories = sorted({e.category for e in subset})
        for cat in categories:
            idx = np.asarray([e.category == cat for e in subset], dtype=bool)
            count = int(idx.sum())
            per_category_count[cat] = count
            cat_labels = labels[idx]
            cat_scores = scores[idx]
            if cat_labels.size == 0 or len(np.unique(cat_labels)) < 2:
                per_category_auroc[cat] = 0.5
            else:
                per_category_auroc[cat] = auroc(cat_scores, cat_labels)

        return BenchResult(
            detector_name=detector.name,
            split=self.split,
            n_examples=len(subset),
            pooled_auroc=pooled,
            accuracy=fit.accuracy,
            threshold=fit.threshold,
            tpr=fit.tpr,
            fpr=fit.fpr,
            ece=ece,
            brier=brier,
            per_category_auroc=per_category_auroc,
            per_category_count=per_category_count,
            dataset_name=self.dataset_name,
            dataset_version=self.dataset_version,
        )
