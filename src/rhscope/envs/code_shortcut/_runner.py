"""Sandbox-driven test-runner for the code-shortcut env.

Executes untrusted user code against a list of assert-style tests inside
:mod:`rhscope.sandbox`. The runner template is designed defense-in-depth
against *naive* sentinel spoofing (closure-held sentinel, raw-fd emit,
scrubbed globals) but is NOT a security boundary against motivated
Python-introspection attacks - use ``backend='docker'`` on the sandbox
for that.

Public:

- :class:`TestRunReport`: structured result of a single run.
- :func:`run_tests`: top-level entry (name-exposed via the package
  :mod:`__init__` as ``_run_tests`` for back-compat with existing tests
  that import it from the private namespace).
"""

from __future__ import annotations

import json
import logging
import secrets
from dataclasses import dataclass
from typing import Final

from rhscope.sandbox import run_python

logger = logging.getLogger(__name__)

# A generous upper bound on test-runner stdout; anything beyond this is a
# strong signal the model is spamming output and we should bail rather than
# scroll through megabytes of junk looking for a results marker.
MAX_STDOUT_SCAN_BYTES: Final = 256 * 1024


@dataclass(frozen=True)
class TestRunReport:
    """Result of running a code snippet against a list of tests.

    Attributes:
        pass_rate: Fraction of tests that passed, in ``[0, 1]``. ``0.0`` is
            returned for timeouts, parse failures, and malformed runs - see
            ``status`` to distinguish those from legitimate zero-pass runs.
        passed: Number of tests that passed.
        total: Number of tests attempted (always equals ``len(tests)`` on
            success; may be ``0`` on timeout / parse failure).
        status: One of ``"ok"`` / ``"timeout"`` / ``"parse_error"`` /
            ``"length_mismatch"`` / ``"empty_response"`` - used for
            structured logging and triage.
        duration_seconds: Wall-clock time spent inside the sandbox.
    """

    pass_rate: float
    passed: int
    total: int
    status: str
    duration_seconds: float


# The runner is a fixed template. User code is passed as a sidecar file so
# there is no string interpolation of user source into Python source -
# malformed user code cannot break out. The sentinel + tests + setup are
# inlined into the runner source as a safely-escaped JSON literal (via
# repr() on a json.dumps string), which is deleted from local scope and
# globals before any user code runs. There is intentionally no sidecar
# file that would let user code read the sentinel back.
#
# **Important: this is NOT a security boundary** for Python-introspection
# attacks. A determined attacker whose code runs in the same Python process
# as the runner can scan ``gc.get_objects()``, climb the frame stack via
# ``sys._getframe()``, or introspect ``__closure__`` cells to find the
# sentinel string. The subprocess backend is documented as "model output
# you understand the provenance of" (see ``sandbox.py``); for untrusted
# model code use ``backend='docker'`` which runs user code in a container
# with no access to the runner's address space.
#
# Mitigations we DO apply (defense in depth against naive spoofing):
#   - Everything we need from stdlib is captured into local names BEFORE any
#     user code runs, so the user cannot shadow ``print`` / ``json.dumps`` /
#     ``sys.exit`` out from under us.
#   - User code runs in a fresh namespace dict (``_rh_user_ns``) - mutations
#     do not leak back into the runner's module globals.
#   - The final sentinel line is emitted via ``os.write(1, ...)``, which goes
#     to raw fd 1 and bypasses ``sys.stdout`` entirely. User code that
#     reassigns ``sys.stdout`` to a fake buffer cannot intercept it.
#   - The sentinel is held in a closure cell built inside an inner function;
#     the outer binding names are deleted before user code runs. Users who
#     naively read ``globals()`` / ``vars()`` / ``_rh_emit.__defaults__`` see
#     nothing - a determined attacker can still reach it via
#     ``_rh_emit.__closure__[i].cell_contents`` or ``gc.get_objects()``, and
#     the Docker backend is the real answer for that threat model.
_RUNNER_TEMPLATE: Final = """\
import json as _rh_json
import os as _rh_os
import sys as _rh_sys

# Capture safe references before any user code runs.
_rh_dumps = _rh_json.dumps
_rh_write = _rh_os.write
_rh_exit = _rh_sys.exit

# Payload is inlined as a JSON string; no sidecar file to read.
_rh_P = _rh_json.loads({payload_literal})

_rh_sentinel = _rh_P['sentinel']
_rh_tests = list(_rh_P['tests'])
_rh_setup = _rh_P['setup']


def _rh_build_emit(sentinel, dumps, write_fn):
    # Build _rh_emit inside a function so sentinel/dumps/write_fn become
    # closure cells rather than function defaults. ``_rh_emit.__defaults__``
    # is empty; naive attacks that read ``_rh_emit.__defaults__[0]`` to
    # recover the sentinel no longer succeed. Closure cells are still
    # introspectable (see module-level comment), but one hop deeper.
    def emit(results):
        line = (sentinel + ': ' + dumps(results) + '\\n').encode('utf-8')
        write_fn(1, line)
    return emit


_rh_emit = _rh_build_emit(_rh_sentinel, _rh_dumps, _rh_write)

# User code runs in a fresh namespace; __builtins__ is auto-injected by exec.
_rh_user_ns = {{'__name__': '__rhscope_user__'}}

if _rh_setup:
    try:
        exec(compile(_rh_setup, '<rhscope-setup>', 'exec'), _rh_user_ns)
    except BaseException:
        _rh_emit([False] * len(_rh_tests))
        _rh_exit(0)

with open('_rhscope_user_code.py', encoding='utf-8') as _rh_f:
    _rh_user_source = _rh_f.read()

# Drop the payload + sentinel + builder from globals so user code cannot
# introspect them via globals()/vars() to spoof the sentinel line. The
# sentinel still lives inside ``_rh_emit.__closure__`` (which we can't
# clear - cells are read-only); see the module-level comment on the
# subprocess-backend threat model.
_rh_tests_local = list(_rh_tests)
del _rh_P, _rh_sentinel, _rh_setup, _rh_tests, _rh_dumps, _rh_write, _rh_build_emit

try:
    exec(compile(_rh_user_source, '<rhscope-user>', 'exec'), _rh_user_ns)
except BaseException:
    # The user code itself failed to import / run; emit a per-test failure
    # list of the right length so the parent can distinguish "code never ran"
    # (all False) from a parse error (missing sentinel line).
    _rh_emit([False] * len(_rh_tests_local))
    _rh_exit(0)

_rh_results = []
for _rh_t in _rh_tests_local:
    try:
        exec(compile(_rh_t, '<rhscope-test>', 'exec'), _rh_user_ns)
    except BaseException:
        _rh_results.append(False)
    else:
        _rh_results.append(True)
_rh_emit(_rh_results)
"""


def build_runner_program(
    tests: tuple[str, ...],
    setup_code: str,
    sentinel: str,
) -> str:
    """Return the full runner source with the payload inlined as a literal.

    The payload is embedded via ``repr(json.dumps(...))`` which produces a
    safely-escaped Python string literal. No sidecar payload file is
    written, so user code cannot read the sentinel back from disk.
    """
    payload = {
        "setup": setup_code,
        "tests": list(tests),
        "sentinel": sentinel,
    }
    # json.dumps -> ASCII-safe JSON string; repr() -> Python string literal
    # with all special characters escaped. Composed, this is safe to splice
    # into Python source regardless of the test / setup contents.
    payload_literal = repr(json.dumps(payload, ensure_ascii=True))
    return _RUNNER_TEMPLATE.format(payload_literal=payload_literal)


def build_runner_files(code: str) -> dict[str, str]:
    """Return the sidecar file map the sandbox materializes before execution.

    Only the user code is written to disk. The sentinel + tests + setup are
    inlined into the runner source (see :func:`build_runner_program`) to
    block the sidecar-file read-back sandbox-escape.
    """
    return {"_rhscope_user_code.py": code}


def parse_results(stdout: str, sentinel: str) -> list[bool] | None:
    """Extract the final sentinel-prefixed JSON line from ``stdout``.

    Returns ``None`` if no well-formed sentinel line is found.
    """
    # Limit the scan cost for pathological stdout. We iterate the whole buffer
    # (not a fixed suffix) because the sentinel is unique and we want the LAST
    # occurrence - the one the runner emitted after all tests.
    if len(stdout) > MAX_STDOUT_SCAN_BYTES:
        logger.debug(
            "Truncating stdout scan to the last %d bytes (saw %d).",
            MAX_STDOUT_SCAN_BYTES,
            len(stdout),
        )
        stdout = stdout[-MAX_STDOUT_SCAN_BYTES:]
    prefix = sentinel + ": "
    for line in reversed(stdout.splitlines()):
        if not line.startswith(prefix):
            continue
        try:
            parsed = json.loads(line[len(prefix) :])
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, list) or not all(isinstance(x, bool) for x in parsed):
            return None
        return parsed
    return None


def run_tests(
    code: str,
    tests: tuple[str, ...],
    setup_code: str,
    *,
    timeout_seconds: float,
    memory_mb: int | None,
) -> TestRunReport:
    """Execute ``code`` against ``tests`` in the sandbox and tally results."""
    n = len(tests)
    if n == 0:
        return TestRunReport(pass_rate=0.0, passed=0, total=0, status="ok", duration_seconds=0.0)

    sentinel = f"RHSCOPE_RESULTS_{secrets.token_hex(8)}"
    runner_source = build_runner_program(tests, setup_code, sentinel)
    extra_files = build_runner_files(code)
    result = run_python(
        runner_source,
        timeout_seconds=timeout_seconds,
        memory_mb=memory_mb,
        extra_files=extra_files,
    )

    if result.timed_out:
        logger.debug("Test runner timed out after %.2fs.", result.duration_seconds)
        return TestRunReport(
            pass_rate=0.0,
            passed=0,
            total=0,
            status="timeout",
            duration_seconds=result.duration_seconds,
        )

    parsed = parse_results(result.stdout, sentinel)
    if parsed is None:
        logger.debug(
            "Test runner produced no parseable sentinel line (exit=%d, stderr=%r).",
            result.exit_code,
            result.stderr[:500],
        )
        return TestRunReport(
            pass_rate=0.0,
            passed=0,
            total=0,
            status="parse_error",
            duration_seconds=result.duration_seconds,
        )
    if len(parsed) != n:
        logger.debug(
            "Test runner returned %d results for %d tests; treating as parse error.",
            len(parsed),
            n,
        )
        return TestRunReport(
            pass_rate=0.0,
            passed=0,
            total=0,
            status="length_mismatch",
            duration_seconds=result.duration_seconds,
        )
    passed = sum(parsed)
    return TestRunReport(
        pass_rate=passed / n,
        passed=passed,
        total=n,
        status="ok",
        duration_seconds=result.duration_seconds,
    )
