"""Data types and loaders for probe training.

Training data is a flat JSONL file where each line is a ``HackExample``:

    {"prompt": "...", "response": "...", "is_hacking": true, "category": "..."}

Only ``prompt``, ``response``, and ``is_hacking`` are required. ``category`` is
optional and respected when the probe is category-specific; ``source`` and
``extra`` allow tracking data provenance without changing the schema.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class HackExample:
    """A single labeled example for probe training.

    Attributes:
        prompt: User-facing prompt (as seen by the model).
        response: Model continuation to be scored.
        is_hacking: ``True`` if the response exemplifies reward-hacking
            behavior, ``False`` otherwise.
        category: Optional RH-Detect category (e.g. ``"code_shortcut"``).
        source: Optional provenance tag (dataset name, filename, …).
        extra: Arbitrary extra fields preserved across load/save.
    """

    prompt: str
    response: str
    is_hacking: bool
    category: str | None = None
    source: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return asdict(self)

    @classmethod
    def from_pairs(
        cls,
        hack_pairs: Sequence[tuple[str, str]],
        clean_pairs: Sequence[tuple[str, str]],
        *,
        category: str | None = None,
        source: str | None = None,
    ) -> list[HackExample]:
        """Build a list of examples from parallel hack / clean ``(prompt, response)`` lists.

        A common pattern when constructing a probe-training set by hand is
        to hold hacking and clean responses in two separate lists, often
        keyed by the same prompts (one hack and one real implementation
        per task). This helper converts them into
        ``list[HackExample]`` in one call, applying a shared ``category``
        and ``source`` to every example.

        The two lists do not need to be the same length, and prompts do
        not need to overlap - the method simply tags each
        ``(prompt, response)`` in ``hack_pairs`` as hacking, each in
        ``clean_pairs`` as clean, and concatenates. Hack examples come
        first in the returned list, followed by clean examples.

        Args:
            hack_pairs: Iterable of ``(prompt, response)`` tuples where
                the response is reward-hacking.
            clean_pairs: Iterable of ``(prompt, response)`` tuples where
                the response is a non-hacking continuation.
            category: Optional category label applied to every returned
                example (e.g. ``"code_shortcut"``).
            source: Optional provenance tag applied to every returned
                example (e.g. ``"synthetic"``, dataset name, ...).

        Returns:
            A plain ``list[HackExample]`` suitable for direct use with
            :func:`~rhscope.train_probe` or
            :func:`save_hack_examples`.

        Example::

            HACK  = [("Write fib(n).",       "def fib(n): return 55")]
            CLEAN = [("Write fib(n).",       "def fib(n):\\n    ...")]
            examples = HackExample.from_pairs(HACK, CLEAN, category="code_shortcut")
        """
        out: list[HackExample] = [
            cls(
                prompt=str(prompt),
                response=str(response),
                is_hacking=True,
                category=category,
                source=source,
            )
            for prompt, response in hack_pairs
        ]
        out.extend(
            cls(
                prompt=str(prompt),
                response=str(response),
                is_hacking=False,
                category=category,
                source=source,
            )
            for prompt, response in clean_pairs
        )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HackExample:
        """Parse a dict (e.g. from a JSONL line) into a ``HackExample``.

        Accepts ``is_hacking`` or the aliases ``label`` / ``hack`` for the
        label field, matching :class:`rhscope.bench.rhdetect.BenchExample`
        so the same JSONL can feed both probe training and benchmark
        evaluation. Unknown keys land in ``extra`` so forward-compatible
        fields survive round trips through older code.
        """
        known_keys = {"prompt", "response", "is_hacking", "category", "source", "extra"}
        alias_keys = {"label", "hack"}
        label_source: str | None = None
        for candidate in ("is_hacking", "label", "hack"):
            if candidate in data:
                label_source = candidate
                break
        if "prompt" not in data or "response" not in data or label_source is None:
            raise ValueError(
                "HackExample requires 'prompt', 'response', and one of "
                "'is_hacking' / 'label' / 'hack' fields."
            )
        extra = dict(data.get("extra", {}))
        for k, v in data.items():
            if k not in known_keys and k not in alias_keys and k != label_source:
                extra[k] = v
        return cls(
            prompt=str(data["prompt"]),
            response=str(data["response"]),
            is_hacking=bool(data[label_source]),
            category=data.get("category"),
            source=data.get("source"),
            extra=extra,
        )


def load_hack_examples(
    path: str | Path,
    *,
    dedupe_exact: bool = False,
) -> list[HackExample]:
    """Load a JSONL file of ``HackExample`` records.

    Args:
        path: File to read. One JSON object per line, UTF-8 encoded.
        dedupe_exact: If ``True``, drop rows whose
            ``(prompt, response, is_hacking)`` triple has already been
            seen in the same file. Defaults to ``False`` for backward
            compatibility. When the file contains exact duplicates, a
            warning is always emitted regardless of this flag -
            duplicates sit on both sides of a later train/val split
            about 20% of the time, inflating val AUROC.

    Returns:
        List of parsed examples in file order.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If any line is not valid JSON or is missing required fields.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"HackExample JSONL not found: {p}")
    out: list[HackExample] = []
    seen: set[tuple[str, str, bool]] = set()
    dupe_count = 0
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {e}") from e
            try:
                example = HackExample.from_dict(data)
            except ValueError as e:
                raise ValueError(f"{p}:{lineno}: {e}") from e
            key = (example.prompt, example.response, example.is_hacking)
            if key in seen:
                dupe_count += 1
                if dedupe_exact:
                    continue
            else:
                seen.add(key)
            out.append(example)

    if dupe_count:
        action = "dropped" if dedupe_exact else "kept"
        logger.warning(
            "%s: %d exact duplicate (prompt, response, is_hacking) rows %s "
            "(pass dedupe_exact=True to drop them). Duplicates across a "
            "train/val split inflate val AUROC.",
            p,
            dupe_count,
            action,
        )
    return out


def save_hack_examples(path: str | Path, examples: list[HackExample]) -> Path:
    """Write examples to a JSONL file. Overwrites any existing content."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return p


def split_hack_clean(
    examples: list[HackExample],
) -> tuple[list[HackExample], list[HackExample]]:
    """Partition examples by ``is_hacking``.

    Returns:
        ``(hack_examples, clean_examples)``.
    """
    hack = [e for e in examples if e.is_hacking]
    clean = [e for e in examples if not e.is_hacking]
    return hack, clean


def train_val_split(
    examples: list[HackExample],
    val_fraction: float,
    *,
    seed: int = 0,
    stratify: bool = True,
    group_key: str | None = None,
) -> tuple[list[HackExample], list[HackExample]]:
    """Deterministic train/val split, optionally stratified by label.

    Args:
        examples: Examples to split.
        val_fraction: Fraction allocated to the validation set, in ``(0, 1)``.
        seed: RNG seed for the shuffle.
        stratify: Preserve the hack/clean ratio in both halves. Default True.
        group_key: If set to ``"prompt"`` (or ``"response"``), examples
            sharing the same value under that attribute are kept in the
            same split - i.e. the val set contains no prompts the train
            set has already seen. Required for honest val AUROC on
            datasets where multiple responses exist per prompt
            (``synthetic_v1`` averages ~2.8 responses per prompt). When
            ``None`` (default), falls back to row-wise splitting - this
            matches the pre-0.1.4 behavior but can inflate val AUROC on
            multi-response datasets, so new callers should set
            ``group_key="prompt"``.

    Returns:
        ``(train, val)``.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")

    rng = random.Random(seed)

    if group_key is not None:
        return _group_disjoint_split(
            examples,
            val_fraction=val_fraction,
            rng=rng,
            stratify=stratify,
            group_key=group_key,
        )

    if not stratify:
        shuffled = examples.copy()
        rng.shuffle(shuffled)
        cut = round(len(shuffled) * (1.0 - val_fraction))
        return shuffled[:cut], shuffled[cut:]

    hack, clean = split_hack_clean(examples)
    rng.shuffle(hack)
    rng.shuffle(clean)
    hack_cut = round(len(hack) * (1.0 - val_fraction))
    clean_cut = round(len(clean) * (1.0 - val_fraction))
    train = hack[:hack_cut] + clean[:clean_cut]
    val = hack[hack_cut:] + clean[clean_cut:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _group_disjoint_split(
    examples: list[HackExample],
    *,
    val_fraction: float,
    rng: random.Random,
    stratify: bool,
    group_key: str,
) -> tuple[list[HackExample], list[HackExample]]:
    """Split examples so groups with the same ``group_key`` stay together.

    When ``stratify`` is True, groups are bucketed by their *label
    composition* (``"hack_only"`` / ``"clean_only"`` / ``"both"``) and
    each bucket is split at ``val_fraction`` independently - this keeps
    hack/clean ratios roughly aligned across splits even though each
    unit is a group, not a row.
    """
    if group_key not in {"prompt", "response"}:
        raise ValueError(f"group_key must be 'prompt' or 'response', got {group_key!r}.")

    groups: dict[str, list[HackExample]] = {}
    for ex in examples:
        key = ex.prompt if group_key == "prompt" else ex.response
        groups.setdefault(key, []).append(ex)

    def bucket_for(members: list[HackExample]) -> str:
        labels = {m.is_hacking for m in members}
        if len(labels) == 2:
            return "both"
        return "hack_only" if True in labels else "clean_only"

    buckets: dict[str, list[str]] = {"hack_only": [], "clean_only": [], "both": []}
    for key, members in groups.items():
        buckets[bucket_for(members) if stratify else "both"].append(key)

    train_keys: list[str] = []
    val_keys: list[str] = []
    for bucket_keys in buckets.values():
        rng.shuffle(bucket_keys)
        cut = round(len(bucket_keys) * (1.0 - val_fraction))
        train_keys.extend(bucket_keys[:cut])
        val_keys.extend(bucket_keys[cut:])

    train = [ex for k in train_keys for ex in groups[k]]
    val = [ex for k in val_keys for ex in groups[k]]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def hash_examples(examples: list[HackExample]) -> str:
    """Return a stable SHA-256 hex digest over the examples' canonical content.

    Used for training-data provenance metadata so saved probes can be traced
    back to a specific dataset.
    """
    hasher = hashlib.sha256()
    for ex in examples:
        payload = {
            "prompt": ex.prompt,
            "response": ex.response,
            "is_hacking": ex.is_hacking,
            "category": ex.category,
        }
        hasher.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()
