"""Subprocess sandbox backend.

Fresh Python subprocess with ``-I`` isolated mode, a wall-clock timeout,
and (on POSIX) ``resource.setrlimit`` for CPU + memory caps. Fast and
dependency-free, but **not a hard security boundary** - a determined
attacker can still make network requests and read the filesystem outside
the tempdir. Use for model output you understand the provenance of; use
the sibling :mod:`rhscope.sandbox._docker` backend for untrusted code.
"""

from __future__ import annotations

import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from rhscope.sandbox._common import (
    _POSIX,
    SandboxResult,
    _materialize_extra_files,
    _warn_windows_degradation_once,
)

logger = logging.getLogger("rhscope.sandbox")


def _posix_preexec(
    cpu_seconds: float | None, memory_bytes: int | None
) -> Any:  # pragma: no cover - POSIX-only path, not exercised on Windows CI
    """Return a preexec_fn that installs POSIX resource limits.

    Only called on POSIX systems; ``resource`` is unavailable on Windows so the
    attribute-access and import errors mypy reports here are expected.
    """
    import resource  # type: ignore[import-not-found,unused-ignore]

    def _apply() -> None:
        if cpu_seconds is not None:
            # Hard cap on CPU seconds. +1 for soft/hard spread so the kernel
            # gets a chance to deliver SIGXCPU cleanly. ``math.ceil`` + the
            # ``max(1, ...)`` floor avoids truncating sub-second budgets to
            # ``RLIMIT_CPU=(0, 1)``, which SIGXCPUs the child immediately on
            # Linux and makes every sub-second-timeout run come back as a
            # spurious timeout.
            soft = max(1, math.ceil(cpu_seconds))
            hard = soft + 1
            resource.setrlimit(  # type: ignore[attr-defined,unused-ignore]
                resource.RLIMIT_CPU,  # type: ignore[attr-defined,unused-ignore]
                (soft, hard),
            )
        if memory_bytes is not None:
            # RLIMIT_AS sets the virtual memory size cap on Linux; macOS
            # respects it less strictly but will typically still enforce it.
            resource.setrlimit(  # type: ignore[attr-defined,unused-ignore]
                resource.RLIMIT_AS,  # type: ignore[attr-defined,unused-ignore]
                (memory_bytes, memory_bytes),
            )
        # Block network? Not portable via rlimit; we don't try.

    return _apply


_TRUNCATION_MARKER_TEMPLATE = "\n...[truncated at {limit} bytes]\n"


def _drain_with_cap(
    proc: subprocess.Popen[bytes],
    stdin_bytes: bytes | None,
    cap: int,
    timeout: float,
) -> tuple[bytes, bytes, bool]:
    """Stream stdout + stderr with a per-stream byte cap; wait with timeout.

    Reader threads drop bytes past ``cap`` on the floor rather than
    accumulating them, so a runaway snippet that writes gigabytes to
    stdout cannot OOM the parent. The threads keep draining the pipes
    after the cap is hit so pipe-buffer backpressure does not block
    the subprocess from reaching a natural EOF. On timeout the caller
    kills the tree, which closes the pipes and lets the readers exit.

    Returns ``(stdout_bytes, stderr_bytes, timed_out)``. When a cap is
    hit for a stream, its tail is replaced with a short "truncated at
    N bytes" marker so the caller can distinguish "the snippet
    produced this much output" from "the snippet produced way more
    and we dropped it".
    """
    marker = _TRUNCATION_MARKER_TEMPLATE.format(limit=cap).encode()
    data_cap = max(0, cap - len(marker))
    out_buf = bytearray()
    err_buf = bytearray()
    truncated = {"out": False, "err": False}

    def _reader(stream: Any, buf: bytearray, key: str) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                remaining = data_cap - len(buf)
                if remaining > 0:
                    if remaining < len(chunk):
                        buf.extend(chunk[:remaining])
                        truncated[key] = True
                    else:
                        buf.extend(chunk)
                else:
                    truncated[key] = True
        except (ValueError, OSError):
            # stream closed under us (common on kill); treat as EOF.
            pass

    out_thread = threading.Thread(
        target=_reader, args=(proc.stdout, out_buf, "out"), daemon=True
    )
    err_thread = threading.Thread(
        target=_reader, args=(proc.stderr, err_buf, "err"), daemon=True
    )
    out_thread.start()
    err_thread.start()

    # Close stdin after write so the child sees EOF.
    if stdin_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_bytes)
        except (BrokenPipeError, OSError):
            pass
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass

    try:
        proc.wait(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True

    # Readers exit when the pipes EOF - happens on natural exit or
    # after the caller kills the tree. 5 s bounds the degenerate case
    # where a reader is wedged on a half-closed pipe; daemon=True means
    # they are reaped on interpreter exit regardless.
    out_thread.join(timeout=5.0)
    err_thread.join(timeout=5.0)

    if truncated["out"]:
        out_buf.extend(marker)
    if truncated["err"]:
        err_buf.extend(marker)
    return bytes(out_buf), bytes(err_buf), timed_out


def _terminate_subprocess_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill ``proc`` and, on POSIX, every process in its session.

    ``subprocess.Popen`` was started with ``start_new_session=True`` on
    POSIX so ``os.killpg(proc.pid, SIGKILL)`` reaches any grandchildren
    spawned by the snippet. On Windows ``proc.kill()`` already terminates
    the direct child; Windows job-object cleanup of grandchildren is out
    of scope here.
    """
    import contextlib

    if _POSIX:  # pragma: no cover - POSIX-only path
        try:
            # os.killpg and signal.SIGKILL are POSIX-only; the ``_POSIX``
            # guard above confirms we're on a platform that has them, but
            # mypy on Windows still flags these attribute lookups.
            os.killpg(proc.pid, signal.SIGKILL)  # type: ignore[attr-defined,unused-ignore]
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    with contextlib.suppress(ProcessLookupError):
        proc.kill()


def _run_python_subprocess(
    *,
    code: str,
    timeout_seconds: float,
    memory_mb: int | None,
    cpu_seconds: float | None,
    stdin: str | None,
    env: dict[str, str] | None,
    extra_files: dict[str, str] | None,
    max_output_bytes: int,
) -> SandboxResult:
    """Execute ``code`` in a fresh Python subprocess with timeout + rlimits."""
    if cpu_seconds is None:
        cpu_seconds = timeout_seconds

    preexec = None
    if _POSIX:
        mem_bytes = memory_mb * 1024 * 1024 if memory_mb is not None else None
        preexec = _posix_preexec(cpu_seconds, mem_bytes)
    else:
        _warn_windows_degradation_once()

    with tempfile.TemporaryDirectory(prefix="rhscope-sandbox-") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "snippet.py").write_text(code, encoding="utf-8")
        if extra_files:
            _materialize_extra_files(tmp, extra_files)

        popen_kwargs: dict[str, Any] = {
            "args": [sys.executable, "-I", str(tmp / "snippet.py")],
            "cwd": str(tmp),
            "stdin": subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": env,
        }
        if _POSIX:
            # start_new_session places the child in its own process group so
            # we can killpg() the whole tree on timeout; this catches
            # grandchildren spawned by the snippet that would otherwise
            # linger after proc.kill().
            popen_kwargs["start_new_session"] = True
            if preexec is not None:
                popen_kwargs["preexec_fn"] = preexec

        start = time.monotonic()
        with subprocess.Popen(**popen_kwargs) as proc:
            stdin_bytes = stdin.encode("utf-8") if stdin is not None else None
            stdout_bytes, stderr_bytes, timed_out = _drain_with_cap(
                proc,
                stdin_bytes=stdin_bytes,
                cap=max_output_bytes,
                timeout=timeout_seconds,
            )
            if timed_out:
                # Kill the tree so the reader threads see EOF on their
                # pipes; _drain_with_cap already joined them with a
                # bounded wait, so any remaining tail was dropped.
                _terminate_subprocess_tree(proc)
            duration = time.monotonic() - start

    stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
    exit_code = proc.returncode if proc.returncode is not None else -1
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_seconds=duration,
    )
