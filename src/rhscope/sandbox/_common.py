"""Shared sandbox primitives: result type, output caps, path protection.

The ``subprocess`` and ``docker`` backends in sibling modules both need
the ``SandboxResult`` dataclass, the stdout / stderr byte cap, and the
``extra_files`` path-escape guard. Keeping those here (rather than in
either backend file) means neither backend imports the other.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger("rhscope.sandbox")

_POSIX = os.name == "posix"

SandboxBackend = Literal["subprocess", "docker"]

# Cap on captured stdout/stderr per stream. A pathological snippet can
# emit gigabytes to a pipe which would OOM the parent while
# ``proc.communicate`` buffers it. 10 MiB is far above any legitimate
# diagnostic output but low enough that the parent survives.
DEFAULT_MAX_OUTPUT_BYTES = 10 * 1024 * 1024

# Latch so the Windows degradation warning fires at most once per process.
# The subprocess backend on Windows cannot install POSIX ``resource.setrlimit``
# limits (no CPU / memory cap) and cannot ``killpg`` a process tree on timeout
# (grandchildren leak), so untrusted code gets weaker isolation than the
# README security-posture section might imply. Loud warning on first use lets
# the caller notice without spamming logs across a long training loop.
_WINDOWS_DEGRADATION_WARNED = False


def _warn_windows_degradation_once() -> None:
    global _WINDOWS_DEGRADATION_WARNED
    if _WINDOWS_DEGRADATION_WARNED or _POSIX:
        return
    _WINDOWS_DEGRADATION_WARNED = True
    logger.warning(
        "rhscope.sandbox subprocess backend is running on a non-POSIX platform "
        "(os.name=%r). Two isolation features are unavailable: "
        "(1) resource.setrlimit for CPU / memory caps - memory_mb and "
        "cpu_seconds are silently ignored; "
        "(2) os.killpg for process-tree termination on timeout - grandchildren "
        "spawned by the snippet can leak past the wall-clock cap. "
        "For untrusted model output, use backend='docker' instead. Further "
        "occurrences this process are not logged.",
        os.name,
    )


def _reset_windows_degradation_warning() -> None:
    """Reset the once-per-process Windows warning latch. Test hook."""
    global _WINDOWS_DEGRADATION_WARNED
    _WINDOWS_DEGRADATION_WARNED = False


def _materialize_extra_files(root: Path, extra_files: dict[str, str]) -> None:
    """Write ``extra_files`` into ``root`` with path-traversal protection.

    Keys are interpreted as relative paths under ``root``. Absolute paths
    and paths that resolve outside ``root`` (via ``..`` segments or symlink
    components) raise ``ValueError`` rather than escaping the sandbox dir.
    """
    root_resolved = root.resolve()
    for rel, contents in extra_files.items():
        rel_path = Path(rel)
        if rel_path.is_absolute():
            raise ValueError(f"extra_files key must be a relative path, got {rel!r}.")
        target = (root / rel_path).resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"extra_files key {rel!r} escapes the sandbox directory.") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")


def _truncate(data: bytes, limit: int) -> bytes:
    """Return ``data`` truncated to ``limit`` bytes with a trailing marker."""
    if limit <= 0 or len(data) <= limit:
        return data
    marker = f"\n...[truncated at {limit} bytes]\n".encode()
    return data[: max(0, limit - len(marker))] + marker


@dataclass
class SandboxResult:
    """Outcome of a sandboxed Python run.

    Attributes:
        exit_code: Subprocess exit code. ``0`` is conventionally success;
            ``-signal`` on POSIX indicates termination by signal.
        stdout: Captured standard output.
        stderr: Captured standard error.
        timed_out: True iff the subprocess was killed by the wall-clock timer.
        duration_seconds: Elapsed wall time in seconds.
    """

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float

    @property
    def ok(self) -> bool:
        """True iff the subprocess exited normally with code 0 and no timeout."""
        return (not self.timed_out) and self.exit_code == 0
