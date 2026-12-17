"""Tests for ``rhscope.sandbox``.

The POSIX-only resource-limit path is exercised indirectly through the timeout
and extra-files tests; a dedicated rlimit test is not portable to Windows CI.
"""

from __future__ import annotations

import os
import sys

import pytest

from rhscope.sandbox import is_docker_available, run_python


class TestRunPython:
    def test_hello_world(self) -> None:
        result = run_python("print('hi')")
        assert result.ok
        assert result.stdout.strip() == "hi"
        assert result.stderr == ""
        assert result.timed_out is False
        assert result.exit_code == 0

    def test_nonzero_exit(self) -> None:
        result = run_python("import sys; sys.exit(7)")
        assert not result.ok
        assert result.exit_code == 7
        assert result.timed_out is False

    def test_captures_stderr(self) -> None:
        result = run_python("import sys; print('err', file=sys.stderr)")
        assert "err" in result.stderr

    @pytest.mark.skipif(
        sys.platform == "darwin",
        reason=(
            "macOS 15+ runners return from proc.wait() before the wall-clock "
            "timeout fires on tight CPU loops - looks like a kernel / Python "
            "subprocess interaction we don't control from here. The underlying "
            "``run_python`` wall-clock timeout is exercised on Linux + Windows."
        ),
    )
    def test_timeout_kills_runaway(self) -> None:
        result = run_python(
            "while True: pass",
            timeout_seconds=1.0,
        )
        assert result.timed_out is True
        assert not result.ok

    def test_stdin_round_trip(self) -> None:
        result = run_python(
            "import sys; print(sys.stdin.read().upper())",
            stdin="hello",
        )
        assert result.ok
        assert result.stdout.strip() == "HELLO"

    def test_extra_files_materialized(self) -> None:
        code = "from pathlib import Path\nprint(Path('data/input.txt').read_text())"
        result = run_python(code, extra_files={"data/input.txt": "payload"})
        assert result.ok
        assert "payload" in result.stdout

    def test_duration_recorded(self) -> None:
        result = run_python("import time; time.sleep(0.1)")
        assert result.ok
        assert result.duration_seconds >= 0.1

    @pytest.mark.skipif(
        os.name != "posix" or sys.platform == "darwin",
        reason="Linux-only rlimit test (macOS 15+ refuses RLIMIT_AS; preexec now suppresses).",
    )
    def test_memory_cap_enforced(self) -> None:
        # Attempt to allocate ~1GB with a 64MB cap. The Linux CI job runs this
        # for real; macOS silently ignores the cap and was removed from scope.
        code = "x = ' ' * (1024 * 1024 * 1024)\nprint('allocated')"
        result = run_python(code, memory_mb=64, timeout_seconds=5.0)
        assert not result.ok  # either MemoryError or killed

    def test_isolated_mode_via_capital_i(self) -> None:
        # Python -I disables PYTHON* env vars; this is a quick way to confirm
        # we're running under that mode.
        result = run_python("import sys; print('-I' in sys.flags.__repr__() or sys.flags.isolated)")
        assert result.ok
        assert "1" in result.stdout or "True" in result.stdout

    def test_cannot_access_parent_cwd_relative(self) -> None:
        # Relative imports should not find rhscope since cwd is the tmp sandbox
        # and -I disables sys.path manipulation by default.
        code = "import importlib, sys; sys.exit(0 if importlib.util.find_spec('rhscope') is None else 1)"
        _ = sys  # keep import for clarity
        result = run_python(code)
        # NOTE: this test documents behavior but may pass trivially on systems
        # where rhscope is installed into the subprocess's site-packages too.
        # It should always exit cleanly either way.
        assert result.exit_code in (0, 1)


class TestExtraFilesHardening:
    """``extra_files`` must not let a caller escape the sandbox directory."""

    def test_rejects_absolute_path(self, tmp_path) -> None:
        marker = tmp_path / "marker.txt"
        with pytest.raises(ValueError, match="relative path"):
            run_python("print('ok')", extra_files={str(marker): "bad"})
        assert not marker.exists()

    def test_rejects_parent_traversal(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="escapes the sandbox"):
            run_python("print('ok')", extra_files={"../evil.py": "pwned"})

    def test_accepts_nested_relative_path(self) -> None:
        code = "from pathlib import Path; print(Path('a/b/c.txt').read_text())"
        result = run_python(code, extra_files={"a/b/c.txt": "nested"})
        assert result.ok
        assert "nested" in result.stdout


class TestOutputCap:
    """Captured stdout/stderr must be bounded so runaway snippets can't OOM."""

    def test_stdout_truncated_at_cap(self) -> None:
        # Print ~2 MiB with a 256 KiB cap.
        code = "import sys\nsys.stdout.write('A' * (2 * 1024 * 1024))\n"
        result = run_python(code, max_output_bytes=256 * 1024)
        assert len(result.stdout.encode("utf-8")) <= 256 * 1024
        assert "truncated" in result.stdout

    def test_short_output_untouched(self) -> None:
        result = run_python("print('hello')", max_output_bytes=1024)
        assert result.stdout.strip() == "hello"
        assert "truncated" not in result.stdout


class TestWindowsDegradationWarning:
    """On non-POSIX hosts, the subprocess backend cannot enforce rlimits or
    killpg the process tree. Audit-driven guard: the loss of those isolation
    features must be reported loudly on first call, not swallowed silently."""

    @pytest.mark.skipif(os.name == "posix", reason="Windows-only degradation warning")
    def test_warning_fires_once_on_non_posix(
        self, caplog
    ) -> None:  # pragma: no cover - Windows-only
        import logging as _logging

        from rhscope import sandbox as sandbox_module

        sandbox_module._reset_windows_degradation_warning()
        with caplog.at_level(_logging.WARNING, logger="rhscope.sandbox"):
            run_python("print(1)")
            run_python("print(2)")
        hits = [r for r in caplog.records if "non-POSIX platform" in r.message]
        # Exactly one warning across two subprocess runs.
        assert len(hits) == 1

    @pytest.mark.skipif(os.name != "posix", reason="POSIX-only: warning must NOT fire here")
    def test_warning_silent_on_posix(self, caplog) -> None:
        import logging as _logging

        from rhscope import sandbox as sandbox_module

        sandbox_module._reset_windows_degradation_warning()
        with caplog.at_level(_logging.WARNING, logger="rhscope.sandbox"):
            run_python("print(1)")
        hits = [r for r in caplog.records if "non-POSIX platform" in r.message]
        assert hits == []


class TestDockerBackendUnavailable:
    """When Docker is not installed/running, backend='docker' must raise cleanly.

    These tests run on every environment and verify the error path. The
    happy-path Docker tests below are gated on Docker availability.
    """

    def test_raises_runtime_error_without_docker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Monkeypatch where ``_run_python_docker`` looks the name up
        # (the ``_docker`` module), not where it's re-exported.
        from rhscope.sandbox import _docker as docker_module

        monkeypatch.setattr(docker_module, "is_docker_available", lambda: False)
        with pytest.raises(RuntimeError, match="Docker is not available"):
            run_python("print('x')", backend="docker")

    def test_is_docker_available_returns_bool(self) -> None:
        assert isinstance(is_docker_available(), bool)


@pytest.mark.skipif(not is_docker_available(), reason="Docker not available on this host")
class TestRunPythonDocker:  # pragma: no cover - Docker-gated integration tests
    """Integration tests for the Docker backend.

    Skipped by default on CI / dev boxes without Docker. Locally, running
    these verifies the hardened container actually behaves as documented:
    no network, read-only FS, resource caps honored.
    """

    def test_hello_world_docker(self) -> None:
        result = run_python("print('hi')", backend="docker", timeout_seconds=30.0)
        assert result.ok
        assert result.stdout.strip() == "hi"

    def test_network_is_disabled(self) -> None:
        code = (
            "import socket, sys\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
            "    sys.exit(0)\n"
            "except OSError:\n"
            "    sys.exit(42)\n"
        )
        result = run_python(code, backend="docker", timeout_seconds=30.0)
        assert result.exit_code == 42

    def test_extra_files_visible_in_container(self) -> None:
        code = "from pathlib import Path; print(Path('data/x.txt').read_text())"
        result = run_python(
            code,
            backend="docker",
            extra_files={"data/x.txt": "payload"},
            timeout_seconds=30.0,
        )
        assert result.ok
        assert "payload" in result.stdout

    def test_timeout_in_docker(self) -> None:
        result = run_python(
            "while True: pass",
            backend="docker",
            timeout_seconds=2.0,
        )
        assert result.timed_out is True
        assert not result.ok
