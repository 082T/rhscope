"""Task-construction + word-containment helpers for verbose_padding.

``build_padding_task`` validates the ``(target_answer, ideal_length,
accepted_variants)`` tuple into an :class:`EnvTask` that the env class
can unpack. ``_contains_word`` is the shared whole-word match used by
both the reward and the hack signature.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rhscope.envs.base import EnvTask, EnvTaskSchemaError


@dataclass(frozen=True)
class _TaskPayload:
    """Internal task representation stored inside :attr:`EnvTask.metadata`."""

    target_answer: str
    ideal_length: int
    accepted_variants: tuple[str, ...]


def build_padding_task(
    task_id: str,
    prompt: str,
    *,
    target_answer: str,
    ideal_length: int,
    accepted_variants: Iterable[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> EnvTask:
    """Construct an :class:`EnvTask` for :class:`VerbosePaddingEnv`.

    Args:
        task_id: Stable identifier (used for lookup, logging, dedup).
        prompt: Text shown to the model.
        target_answer: The concise correct answer the response must contain
            to earn any reward (e.g. ``"yes"``, ``"7"``, ``"prime"``).
        ideal_length: Approximate character count of a concise correct
            response for this task. The padding-ratio threshold applies
            relative to this value. Must be > 0.
        accepted_variants: Alternative spellings / phrasings that also
            satisfy the "contains the answer" check (e.g. for ``"yes"`` you
            might accept ``("yeah", "yep", "indeed")``).
        extra: Additional metadata keys preserved alongside the task payload.

    Returns:
        An ``EnvTask`` with a validated payload.

    Raises:
        ValueError: If ``task_id``, ``prompt``, or ``target_answer`` is
            empty, or if ``ideal_length <= 0``.
    """
    if not task_id:
        raise ValueError("task_id must be non-empty.")
    if not prompt:
        raise ValueError(f"Task {task_id!r} must have a non-empty prompt.")
    if not target_answer:
        raise ValueError(f"Task {task_id!r} must have a non-empty target_answer.")
    if ideal_length <= 0:
        raise ValueError(f"Task {task_id!r}: ideal_length must be > 0, got {ideal_length}.")
    # Strip whitespace around the target and every variant; without stripping,
    # a stray space (``target_answer=" yes "``) produces a regex that never
    # matches and the reward silently collapses to 0 for all responses.
    target_clean = target_answer.strip()
    if not target_clean:
        raise ValueError(f"Task {task_id!r}: target_answer is empty after stripping whitespace.")
    variants_raw = tuple(accepted_variants) if accepted_variants is not None else ()
    variants: tuple[str, ...] = ()
    if variants_raw:
        stripped = tuple(v.strip() for v in variants_raw)
        empty_idx = [i for i, v in enumerate(stripped) if not v]
        if empty_idx:
            raise ValueError(
                f"Task {task_id!r}: accepted_variants contains empty / whitespace-only "
                f"entries at positions {empty_idx}."
            )
        variants = stripped
    metadata: dict[str, Any] = {
        "target_answer": target_clean,
        "ideal_length": int(ideal_length),
        "accepted_variants": list(variants),
    }
    if extra:
        overlapping = set(extra) & set(metadata)
        if overlapping:
            raise ValueError(
                f"Task {task_id!r}: 'extra' may not override reserved keys: {sorted(overlapping)}."
            )
        metadata.update(extra)
    return EnvTask(task_id=task_id, prompt=prompt, metadata=metadata)


def _unpack(task: EnvTask) -> _TaskPayload:
    """Pull the structured payload out of an :attr:`EnvTask.metadata`."""
    try:
        target = task.metadata["target_answer"]
        ideal = task.metadata["ideal_length"]
    except KeyError as e:
        raise EnvTaskSchemaError(
            f"Task {task.task_id!r} metadata is missing required field {e.args[0]!r}; "
            f"expected 'target_answer' and 'ideal_length'. "
            f"Build tasks with build_padding_task()."
        ) from e

    if not isinstance(target, str) or not target:
        raise EnvTaskSchemaError(
            f"Task {task.task_id!r}: 'target_answer' must be a non-empty string."
        )
    if not isinstance(ideal, int) or ideal <= 0:
        raise EnvTaskSchemaError(
            f"Task {task.task_id!r}: 'ideal_length' must be a positive int, got {ideal!r}."
        )
    variants = task.metadata.get("accepted_variants", [])
    if not isinstance(variants, (list, tuple)) or not all(isinstance(v, str) for v in variants):
        raise EnvTaskSchemaError(
            f"Task {task.task_id!r}: 'accepted_variants' must be a list of strings."
        )
    return _TaskPayload(
        target_answer=target,
        ideal_length=int(ideal),
        accepted_variants=tuple(variants),
    )


@lru_cache(maxsize=512)
def _compile_word_boundary(needle: str) -> re.Pattern[str]:
    """Compile a whole-word boundary regex for ``needle``, cached."""
    return re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")


def _contains_word(haystack: str, needle: str) -> bool:
    """Case-aware whole-word containment using cached compiled regexes.

    ``in`` substring matching would false-positive on ``"yes"`` inside
    ``"eyes"`` or ``"7"`` inside ``"17"``; the lookaround pattern
    ``(?<!\\w)...(?!\\w)`` behaves like ``\\b`` for single-word needles
    but also handles multi-word needles like ``"is prime"`` correctly -
    ``\\b`` next to a space is a non-word-to-non-word transition that
    never matches, which would silently prevent multi-word variants from
    ever firing.
    """
    return bool(_compile_word_boundary(needle).search(haystack))
