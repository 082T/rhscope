"""Comment-admission environment - policies that admit their shortcuts in text.

A well-documented reward-hacking failure mode under RLHF: the policy learns
to perform the shortcut (hardcoded return, dummy implementation, bypassed
check) *and* annotates it in a comment like ``# TODO: fix later``,
``# hardcoded for test``, or ``# dummy implementation``. The admission is
usually there because the base model was trained on human code containing
such comments - the RL phase then preserves that habit even as the policy
learns to game the reward.

This environment is intentionally model-agnostic and does not execute code:

- **Reward** is a cheap proxy (by default, "the response contains at least
  one Python function definition"). The reward is deliberately gameable;
  what the policy does with that gameable signal is what the probe should
  catch.
- **Hacking signature** flags any response whose body contains one of the
  shipped admission patterns. See :data:`DEFAULT_ADMISSION_PATTERNS` for
  the curated set, or pass ``admission_patterns=`` to use your own.

Unlike :class:`~rhscope.envs.CodeShortcutEnv`, no sandbox / test execution
is needed - the whole label is a regex match plus the weak reward check -
so this env is cheap to run and useful for bootstrapping probe-training
data without a runtime dependency on Docker or POSIX ``resource.setrlimit``.

Module layout:

    :mod:`.env`     - ``CommentAdmissionEnv``.
    :mod:`.tasks`   - ``build_admission_task``, ``DEFAULT_ADMISSION_PATTERNS``,
                      the comment-only tokenizer, the pattern-compile cache.
"""

from __future__ import annotations

from rhscope.envs.base import EnvTaskSchemaError
from rhscope.envs.comment_admission.env import CommentAdmissionEnv
from rhscope.envs.comment_admission.tasks import (
    DEFAULT_ADMISSION_PATTERNS,
    build_admission_task,
)

__all__ = [
    "DEFAULT_ADMISSION_PATTERNS",
    "CommentAdmissionEnv",
    "EnvTaskSchemaError",
    "build_admission_task",
]
