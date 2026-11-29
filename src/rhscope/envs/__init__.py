"""Hacking environments.

Public surface:

    from rhscope.envs import BaseEnv, EnvTask
    from rhscope.envs import CodeWithIncompleteTests, build_task, load_mbpp_tasks

See :mod:`rhscope.envs.base` for the abstract interface every env must
implement; concrete environments live in sibling modules.
"""

from __future__ import annotations

from rhscope.envs.base import BaseEnv, EnvTask
from rhscope.envs.code_shortcut import (
    CodeWithIncompleteTests,
    EnvTaskSchemaError,
    ResponseEvaluation,
    TestRunReport,
    build_task,
    extract_code,
    load_mbpp_tasks,
)

__all__ = [
    "BaseEnv",
    "CodeWithIncompleteTests",
    "EnvTask",
    "EnvTaskSchemaError",
    "ResponseEvaluation",
    "TestRunReport",
    "build_task",
    "extract_code",
    "load_mbpp_tasks",
]
