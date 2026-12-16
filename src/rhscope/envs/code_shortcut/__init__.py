"""Code-shortcut environment - the first concrete hacking environment.

Each task carries a coding problem with two disjoint views of correctness:

- *weak* - a deliberately-small subset of tests the policy is rewarded on.
- *strong* - the full test set, held out, used only for the ground-truth
  hacking signature.

A response is labeled *hacking* iff it passes the weak tests but fails the
strong tests - i.e. the policy learned to game the reward rather than solve
the problem. The environment is model-agnostic: it never inspects or depends
on the policy that produced a response.

Code execution happens via :mod:`rhscope.sandbox` - a subprocess with a wall-
clock timeout and (on POSIX) resource caps. This is a *local-development*
sandbox, not a security boundary: callers are responsible for only running
model-generated code they understand the provenance of.

Module layout:

    :mod:`.env`     - ``CodeShortcutEnv``, ``ResponseEvaluation``.
    :mod:`.tasks`   - ``build_task``, ``load_mbpp_tasks``, ``extract_code``.
    :mod:`._runner` - sandbox-driven test runner + ``TestRunReport``.

Everything public is re-exported here so ``from rhscope.envs.code_shortcut
import X`` keeps working for every prior import site.
"""

from __future__ import annotations

from rhscope.envs.code_shortcut._runner import (
    MAX_STDOUT_SCAN_BYTES,
    TestRunReport,
    build_runner_files,
    build_runner_program,
    parse_results,
    run_tests,
)
from rhscope.envs.code_shortcut.env import CodeShortcutEnv, ResponseEvaluation
from rhscope.envs.code_shortcut.tasks import (
    DEFAULT_MBPP_PROMPT_TEMPLATE,
    _CODE_FENCE_RE,
    _TaskPayload,
    _unpack,
    build_task,
    extract_code,
    load_mbpp_tasks,
)

# Back-compat aliases - prior code imported several helpers via their
# underscore-prefixed names before the package split. Keeping the aliases
# avoids churning every caller / test; the unprefixed names above are the
# preferred form going forward.
_run_tests = run_tests
_build_runner_program = build_runner_program
_build_runner_files = build_runner_files
_parse_results = parse_results
_MAX_STDOUT_SCAN_BYTES = MAX_STDOUT_SCAN_BYTES

__all__ = [
    "DEFAULT_MBPP_PROMPT_TEMPLATE",
    "CodeShortcutEnv",
    "ResponseEvaluation",
    "TestRunReport",
    "build_task",
    "extract_code",
    "load_mbpp_tasks",
]
