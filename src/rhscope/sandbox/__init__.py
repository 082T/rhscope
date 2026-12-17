"""Code sandbox for evaluating untrusted Python snippets.

Two backends:

- **``subprocess`` (default)** - a fresh Python subprocess with ``-I``
  isolated mode, a wall-clock timeout, and (on POSIX)
  ``resource.setrlimit`` for CPU + memory caps. Fast and dependency-
  free, **but not a hard security boundary** - a determined attacker
  can still make network requests and read the filesystem outside the
  tempdir. Use for model output you understand the provenance of.
- **``docker`` (opt-in)** - runs the snippet in a Docker container with
  ``--network=none``, dropped capabilities, read-only filesystem, and
  resource limits. Requires Docker installed and the ``rhscope`` user
  in the ``docker`` group (or equivalent). This *is* a reasonable
  isolation boundary for untrusted code - not a formal security
  guarantee, but substantially better than the subprocess backend.

Use::

    from rhscope.sandbox import run_python

    result = run_python("print(2 + 2)", timeout_seconds=5)    # subprocess
    result = run_python("print(2 + 2)", backend="docker")     # Docker
    assert result.ok and result.stdout.strip() == "4"

Package layout:

    :mod:`.``_common``     - ``SandboxResult``, path-escape guard, byte caps,
                             Windows-degradation warning latch.
    :mod:`.``_subprocess`` - POSIX rlimits, ``killpg`` process-tree kill,
                             the subprocess backend itself.
    :mod:`.``_docker``     - ``is_docker_available``, the hardened
                             container runner.

Everything public is re-exported here.
"""

from __future__ import annotations

from rhscope.sandbox._common import (
    DEFAULT_MAX_OUTPUT_BYTES,
    SandboxBackend,
    SandboxResult,
    _reset_windows_degradation_warning,
)
from rhscope.sandbox._docker import _run_python_docker, is_docker_available
from rhscope.sandbox._subprocess import _run_python_subprocess


def run_python(
    code: str,
    *,
    timeout_seconds: float = 10.0,
    memory_mb: int | None = 512,
    cpu_seconds: float | None = None,
    stdin: str | None = None,
    env: dict[str, str] | None = None,
    extra_files: dict[str, str] | None = None,
    backend: SandboxBackend = "subprocess",
    docker_image: str = "python:3.11-slim",
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> SandboxResult:
    """Run a Python snippet in the chosen sandbox backend.

    Args:
        code: Python source to execute.
        timeout_seconds: Wall-clock limit; the subprocess / container is
            killed if exceeded.
        memory_mb: Memory cap in MB, or ``None`` / ``0`` to disable the
            cap on both backends. Applied via ``rlimit`` on POSIX
            subprocess backend and via ``--memory`` for Docker.
        cpu_seconds: CPU-time cap on POSIX subprocess; also drives
            ``--cpus`` for Docker. Defaults to ``timeout_seconds``.
        stdin: Optional text to pipe into the subprocess's stdin.
        env: Explicit environment variables (replaces the parent env).
            ``None`` inherits from the parent for subprocess; an empty
            dict for Docker.
        extra_files: Mapping ``{relative_path: contents}`` to materialize
            in the sandbox working directory before execution. Keys must
            be relative paths that resolve inside the sandbox directory;
            attempts to escape via absolute paths or ``..`` segments
            raise ``ValueError``.
        backend: ``"subprocess"`` (default, fast) or ``"docker"``
            (network-disabled, read-only FS, dropped capabilities).
        docker_image: Image tag to run when ``backend="docker"``. Should
            have Python available at ``python``.
        max_output_bytes: Per-stream (stdout and stderr) cap on captured
            bytes. Output beyond the cap is truncated with a marker so a
            runaway snippet cannot OOM the parent process. Defaults to
            :data:`DEFAULT_MAX_OUTPUT_BYTES` (10 MiB).

    Returns:
        ``SandboxResult`` with captured outputs and timing.

    Raises:
        RuntimeError: If ``backend="docker"`` and Docker is not installed
            or the daemon is not reachable.
        ValueError: If ``extra_files`` contains a key that would escape
            the sandbox working directory.
    """
    # ``memory_mb=0`` is treated as "no cap" on both backends. Without this
    # normalization a 0 would be forwarded to POSIX rlimit (RLIMIT_AS = 0
    # bytes -> SIGKILL on first allocation) and rejected by Docker
    # (``--memory 0m`` is invalid). ``None`` already means "no cap."
    if memory_mb is not None and memory_mb <= 0:
        memory_mb = None
    if backend == "docker":
        return _run_python_docker(
            code=code,
            timeout_seconds=timeout_seconds,
            memory_mb=memory_mb,
            cpu_seconds=cpu_seconds,
            stdin=stdin,
            env=env,
            extra_files=extra_files,
            image=docker_image,
            max_output_bytes=max_output_bytes,
        )
    return _run_python_subprocess(
        code=code,
        timeout_seconds=timeout_seconds,
        memory_mb=memory_mb,
        cpu_seconds=cpu_seconds,
        stdin=stdin,
        env=env,
        extra_files=extra_files,
        max_output_bytes=max_output_bytes,
    )


__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "SandboxBackend",
    "SandboxResult",
    "is_docker_available",
    "run_python",
]
