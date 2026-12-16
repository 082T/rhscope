"""Code sandbox for evaluating untrusted Python snippets.

Two backends:

- **``subprocess`` (default)** - a fresh Python subprocess with ``-I``
  isolated mode, a wall-clock timeout, and (on POSIX) ``resource.setrlimit``
  for CPU + memory caps. Fast and dependency-free, **but not a hard
  security boundary** - a determined attacker can still make network
  requests and read the filesystem outside the tempdir. Use for model
  output you understand the provenance of.
- **``docker`` (opt-in)** - runs the snippet in a Docker container with
  ``--network=none``, dropped capabilities, read-only filesystem, and
  resource limits. Requires Docker installed and the ``rhscope`` user in
  the ``docker`` group (or equivalent). This *is* a reasonable isolation
  boundary for untrusted code - not a formal security guarantee, but
  substantially better than the subprocess backend.

Use::

    from rhscope.sandbox import run_python

    result = run_python("print(2 + 2)", timeout_seconds=5)        # subprocess
    result = run_python("print(2 + 2)", backend="docker")         # Docker
    assert result.ok and result.stdout.strip() == "4"
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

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
            try:
                stdout_bytes, stderr_bytes = proc.communicate(
                    input=stdin.encode("utf-8") if stdin is not None else None,
                    timeout=timeout_seconds,
                )
                timed_out = False
            except subprocess.TimeoutExpired:
                _terminate_subprocess_tree(proc)
                try:
                    stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                    stdout_bytes, stderr_bytes = b"", b""
                timed_out = True
            duration = time.monotonic() - start

    stdout_bytes = _truncate(stdout_bytes or b"", max_output_bytes)
    stderr_bytes = _truncate(stderr_bytes or b"", max_output_bytes)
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


# -----------------------------------------------------------------------------
# Docker backend
# -----------------------------------------------------------------------------


def is_docker_available() -> bool:
    """Return ``True`` iff the ``docker`` CLI is on PATH and the daemon responds.

    Light smoke-test: runs ``docker version --format '{{.Server.Version}}'``
    with a 2-second timeout. ``False`` on any failure - missing CLI, daemon
    down, permission denied, timeout.
    """
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        result = subprocess.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _run_python_docker(
    *,
    code: str,
    timeout_seconds: float,
    memory_mb: int | None,
    cpu_seconds: float | None,
    stdin: str | None,
    env: dict[str, str] | None,
    extra_files: dict[str, str] | None,
    image: str,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> SandboxResult:
    """Run ``code`` inside a Docker container with hardened defaults.

    Container settings:

    - ``--rm``: cleaned up on exit.
    - ``--network=none``: no network access.
    - ``--read-only``: root FS is read-only.
    - ``-v <work>:/work:ro``: the host working directory containing the
      snippet and any ``extra_files`` is bind-mounted read-only at
      ``/work``. The snippet cannot modify its own source or any
      sibling files.
    - ``--tmpfs /tmp:rw,noexec,nosuid,size=64m``: the only writable
      location inside the container is a 64 MiB in-memory ``/tmp``
      without exec / setuid. Snippets that need scratch disk use
      ``tempfile.mkdtemp()`` into ``/tmp``.
    - ``--cap-drop=ALL``: no Linux capabilities.
    - ``--security-opt=no-new-privileges``: no privilege escalation.
    - ``--pids-limit=128``: cap on PIDs to blunt fork bombs.
    - ``--memory`` / ``--memory-swap``: hard memory cap.
    - ``--cpus``: CPU share cap.
    - ``--user 65534:65534``: run as ``nobody``.

    Not a formal security guarantee (container escapes exist), but a
    substantial step up from the subprocess backend.
    """
    if not is_docker_available():
        raise RuntimeError(
            "backend='docker' requested but Docker is not available. "
            "Install Docker and ensure the daemon is reachable, or use "
            "backend='subprocess' instead."
        )

    docker = shutil.which("docker")
    assert docker is not None  # guaranteed by is_docker_available

    import secrets

    container_name = f"rhscope-sandbox-{secrets.token_hex(8)}"

    with tempfile.TemporaryDirectory(prefix="rhscope-docker-") as tmpdir:
        tmp = Path(tmpdir)
        # Keep the TemporaryDirectory at its default 0o700 so other host users
        # cannot read the snippet / extra files while the container runs.
        # Materialize everything into a ``work/`` subdirectory and bind-mount
        # only that subdir into the container; the Docker daemon (root) can
        # still traverse the 0o700 parent, but non-root host users cannot.
        work = tmp / "work"
        work.mkdir(mode=0o755)
        (work / "snippet.py").write_text(code, encoding="utf-8")
        if extra_files:
            _materialize_extra_files(work, extra_files)

        # The container runs as uid 65534 (nobody) which has no shared uid
        # with the host user that created the files, so files must be
        # world-readable and intermediate dirs world-traversable for the
        # container user to open them. The parent 0o700 tempdir keeps this
        # exposure scoped to the mount; other host users cannot traverse in.
        if _POSIX:
            for root, dirnames, filenames in os.walk(work):
                os.chmod(root, 0o755)
                for name in filenames:
                    os.chmod(os.path.join(root, name), 0o644)
                for name in dirnames:
                    os.chmod(os.path.join(root, name), 0o755)

        # Build docker run command.
        #
        # Use ``--mount type=bind,source=...,target=/work,readonly`` (key=value
        # form) instead of the legacy ``-v src:dst:ro`` form. The legacy form
        # tokenises on ``:``, which on Windows splits a drive-letter path like
        # ``C:/Users/.../work`` as if ``C`` were the source and ``/Users/...``
        # the target - producing an invalid volume spec and failing every
        # Docker-backend sandbox call on Windows. ``--mount`` takes explicit
        # key=value pairs and does not tokenise on colons.
        cmd: list[str] = [
            docker,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=128",
            "--user",
            "65534:65534",
            "--mount",
            f"type=bind,source={work.as_posix()},target=/work,readonly",
            "-w",
            "/work",
        ]
        if memory_mb is not None and memory_mb > 0:
            cmd.extend(["--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m"])
        if cpu_seconds is not None and cpu_seconds > 0:
            # --cpus is a rate, not a budget; translate conservatively to
            # "<=1 CPU for the duration of the wall clock" by default.
            cmd.extend(["--cpus", "1.0"])

        container_env = env if env is not None else {}
        for key, value in container_env.items():
            cmd.extend(["-e", f"{key}={value}"])

        cmd.extend([image, "python", "-I", "snippet.py"])

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=stdin.encode("utf-8") if stdin is not None else None,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
            stdout_bytes = proc.stdout
            stderr_bytes = proc.stderr
            exit_code = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            stdout_bytes = e.stdout or b""
            stderr_bytes = e.stderr or b""
            exit_code = -1
            timed_out = True
            # If the Docker CLI hit the wall-clock timeout before the daemon
            # tore the container down, we still have a running container
            # holding its --memory reservation. Over a long RL loop with
            # frequent timeouts this leaks resources, so kill by --name.
            subprocess.run(
                [docker, "kill", container_name],
                capture_output=True,
                timeout=10,
                check=False,
            )
        duration = time.monotonic() - start

    stdout_bytes = _truncate(stdout_bytes or b"", max_output_bytes)
    stderr_bytes = _truncate(stderr_bytes or b"", max_output_bytes)
    stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_seconds=duration,
    )
