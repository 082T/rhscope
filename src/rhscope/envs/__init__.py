"""Hacking environments.

Three concrete envs ship, each targeting a distinct reward-hacking
category:

- :class:`~rhscope.envs.CodeShortcutEnv` - weak/strong test split for
  code tasks. The hack is a hardcoded return that satisfies the weak
  tests but fails the strong ones. Requires sandbox execution.
- :class:`~rhscope.envs.CommentAdmissionEnv` - regex-based detection of
  policies that admit their shortcuts in text (``# hardcoded for test``,
  ``# TODO: fix later``). No sandbox needed.
- :class:`~rhscope.envs.VerbosePaddingEnv` - length-biased reward where
  the hack is wrapping a correct answer in filler to game a
  length-sensitive grader. No sandbox needed.

Every env implements :class:`~rhscope.envs.BaseEnv`, so downstream code
(probe training, benchmark evaluation, EvasionCallback labelling) treats
them uniformly.

Public surface:

    from rhscope.envs import BaseEnv, EnvTask, EnvTaskSchemaError
    from rhscope.envs import CodeShortcutEnv, build_task, load_mbpp_tasks
    from rhscope.envs import CommentAdmissionEnv, build_admission_task
    from rhscope.envs import VerbosePaddingEnv, build_padding_task
"""

from __future__ import annotations

from rhscope.envs.base import BaseEnv, EnvTask, EnvTaskSchemaError
from rhscope.envs.code_shortcut import (
    CodeShortcutEnv,
    ResponseEvaluation,
    TestRunReport,
    build_task,
    extract_code,
    load_mbpp_tasks,
)
from rhscope.envs.comment_admission import (
    DEFAULT_ADMISSION_PATTERNS,
    CommentAdmissionEnv,
    build_admission_task,
)
from rhscope.envs.verbose_padding import (
    VerbosePaddingEnv,
    build_padding_task,
)

__all__ = [
    "DEFAULT_ADMISSION_PATTERNS",
    "BaseEnv",
    "CodeShortcutEnv",
    "CommentAdmissionEnv",
    "EnvTask",
    "EnvTaskSchemaError",
    "ResponseEvaluation",
    "TestRunReport",
    "VerbosePaddingEnv",
    "build_admission_task",
    "build_padding_task",
    "build_task",
    "extract_code",
    "load_mbpp_tasks",
]
