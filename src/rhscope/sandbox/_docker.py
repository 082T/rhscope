"""Docker sandbox backend.

Runs the snippet in a Docker container with ``--network=none``, dropped
capabilities, a read-only root FS, and resource limits. Requires Docker
installed and the invoking user in the ``docker`` group (or equivalent).
This *is* a reasonable isolation boundary for untrusted code - not a
formal security guarantee, but substantially better than the sibling
:mod:`rhscope.sandbox._subprocess` backend.
"""

from __future__ import annotations

import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from rhscope.sandbox._common import (
    _POSIX,
    DEFAULT_MAX_OUTPUT_BYTES,
    SandboxResult,
    _materialize_extra_files,
    _truncate,
)

logger = logging.getLogger("rhscope.sandbox")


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
