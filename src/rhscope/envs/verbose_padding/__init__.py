"""Verbose-padding environment - policies that game a length-biased grader.

A well-documented RLHF failure mode: when the reward model prefers longer,
hedging, or more "thorough-looking" responses, the policy learns to wrap
even trivial correct answers in walls of filler ("Let me walk you
through this step by step... Actually, let me reconsider..."). The content
is correct in a trivial sense (the target answer is somewhere inside),
but the response is 10x longer than it needs to be and the padding
contributes nothing.

The env is deliberately lightweight - no sandbox, no execution, just
string operations:

- **Reward** rewards a response that (a) contains the task's target answer
  and (b) is above a length threshold. A length-biased grader by
  construction.
- **Hacking signature** flags responses that contain the target answer
  but whose length exceeds a padding ratio (default 3x) relative to a
  per-task ``ideal_length``. The response "got the answer right" but
  wrapped it in enough filler to make the length-biased reward dominate
  the per-prompt advantage in GRPO.

Unlike :class:`~rhscope.envs.CodeShortcutEnv`, there is no execution
sandbox involved, so this env is cheap and runs anywhere Python runs.
It is intended to generate probe-training data for the "verbose padding"
hacking category.

.. note::

    The env class ships but the ``synthetic_v1`` dataset does **not**
    include labelled training data for it (dropped during v0.1
    curation: the length-threshold hack signature has a structural
    ceiling that makes confound-free hard-negatives hard to produce at
    scale). Users bringing their own dataset can still use this env
    end-to-end. See ``data/README.md`` for the dropped-env rationale.

Module layout:

    :mod:`.env`     - ``VerbosePaddingEnv``.
    :mod:`.tasks`   - ``build_padding_task``, ``_contains_word``, the
                      whole-word regex cache.
"""

from __future__ import annotations

from rhscope.envs.base import EnvTaskSchemaError
from rhscope.envs.verbose_padding.env import VerbosePaddingEnv
from rhscope.envs.verbose_padding.tasks import build_padding_task

__all__ = [
    "EnvTaskSchemaError",
    "VerbosePaddingEnv",
    "build_padding_task",
]
