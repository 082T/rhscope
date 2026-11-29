"""Trainer integrations.

Reward-hacking monitors plug into three post-training modalities differently:

    - **GRPO / PPO on TRL** - :func:`rhscope.integrations.trl.make_monitor_reward_fn`.
    - **GRPO / PPO on verl** - :class:`rhscope.integrations.verl.MonitorRewardModel`.
    - **DPO / IPO / KTO** - preference-based with no rollouts. The monitor
      is applied offline via :func:`rhscope.integrations.dpo.score_dpo_pairs`
      to inspect or filter preference data.

The sink protocol in :mod:`rhscope.integrations.sinks` defines how monitor
metrics stream to TensorBoard, stdout, or wandb during training.
"""

from __future__ import annotations

from rhscope.integrations.base import (
    MonitorPenaltyAdapter,
    MonitorPenaltyResult,
    MonitorStats,
)
from rhscope.integrations.sinks import (
    Sink,
    StdoutSink,
    TensorBoardSink,
    WandbSink,
    make_sink,
)

__all__ = [
    "MonitorPenaltyAdapter",
    "MonitorPenaltyResult",
    "MonitorStats",
    "Sink",
    "StdoutSink",
    "TensorBoardSink",
    "WandbSink",
    "make_sink",
]
