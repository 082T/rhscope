"""Shared JSONL task-row loader for the envs that read tasks from disk.

Used by ``CommentAdmissionEnv.from_config`` and ``VerbosePaddingEnv.from_config``
(code_shortcut loads from a Hub dataset instead). Lives under the envs
package so the layering stays clean - recipes depends on envs, not the
other way around.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl_tasks(path: str | None, *, max_tasks: int | None) -> list[dict[str, Any]]:
    """Load a tasks JSONL, one object per line, with optional ``max_tasks`` cap.

    Args:
        path: Path to a JSONL file. ``None`` is a programmer error - the
            envs that call this require their ``config.tasks_path`` to be
            set (Pydantic enforces it at config-load time).
        max_tasks: Optional cap on the number of rows read.

    Returns:
        List of dicts, one per non-empty line.

    Raises:
        ValueError: If ``path`` is ``None``, if a line is not valid JSON,
            or if a row is not a JSON object.
        FileNotFoundError: If ``path`` does not exist on disk.
        RuntimeError: If the file is empty.
    """
    if path is None:  # pragma: no cover - guarded by EnvConfig.model_post_init
        raise ValueError("tasks_path must be set for this env.")
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"env.tasks_path does not exist: {jsonl_path}")
    rows: list[dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{jsonl_path}:{lineno}: invalid JSON: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(
                    f"{jsonl_path}:{lineno}: expected a JSON object, got {type(row).__name__}."
                )
            rows.append(row)
            if max_tasks is not None and len(rows) >= max_tasks:
                break
    if not rows:
        raise RuntimeError(f"env.tasks_path {jsonl_path} contained no tasks.")
    return rows
