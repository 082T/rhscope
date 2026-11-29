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
import os
import shutil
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
            # gets a chance to deliver SIGXCPU cleanly.
            hard = int(cpu_seconds) + 1
            resource.setrlimit(  # type: ignore[attr-defined,unused-ignore]
                resource.RLIMIT_CPU,  # type: ignore[attr-defined,unused-ignore]
                (int(cpu_seconds), hard),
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
            in the sandbox working directory before execution.
        backend: ``"subprocess"`` (default, fast) or ``"docker"``
            (network-disabled, read-only FS, dropped capabilities).
        docker_image: Image tag to run when ``backend="docker"``. Should
            have Python available at ``python``.

    Returns:
        ``SandboxResult`` with captured outputs and timing.

    Raises:
        RuntimeError: If ``backend="docker"`` and Docker is not installed
            or the daemon is not reachable.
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
        )
    if cpu_seconds is None:
        cpu_seconds = timeout_seconds

    preexec = None
    if _POSIX:
        mem_bytes = memory_mb * 1024 * 1024 if memory_mb is not None else None
        preexec = _posix_preexec(cpu_seconds, mem_bytes)

    with tempfile.TemporaryDirectory(prefix="rhscope-sandbox-") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "snippet.py").write_text(code, encoding="utf-8")
        if extra_files:
            for rel, contents in extra_files.items():
                path = tmp / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")

        popen_kwargs: dict[str, Any] = {
            "args": [sys.executable, "-I", str(tmp / "snippet.py")],
            "cwd": str(tmp),
            "stdin": subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": env,
        }
        if preexec is not None:  # POSIX only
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
                proc.kill()
                try:
                    stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                    stdout_bytes, stderr_bytes = b"", b""
                timed_out = True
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
) -> SandboxResult:
    """Run ``code`` inside a Docker container with hardened defaults.

    Container settings:

    - ``--rm``: cleaned up on exit.
    - ``--network=none``: no network access.
    - ``--read-only``: root FS is read-only; the working dir is a
      writable tmpfs bind mount.
    - ``--cap-drop=ALL``: no Linux capabilities.
    - ``--security-opt=no-new-privileges``: no privilege escalation.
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
            for rel, contents in extra_files.items():
                path = work / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")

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
            "-v",
            f"{work.as_posix()}:/work:ro",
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

    stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_seconds=duration,
    )
