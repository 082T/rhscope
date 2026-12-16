"""Trainer integrations.

Reward-hacking monitors plug into three post-training modalities differently:

    - **GRPO / PPO on TRL** - :func:`make_monitor_reward_fn`.
    - **GRPO / PPO on verl** - :func:`make_verl_reward_model`.
    - **DPO / IPO / KTO** - preference-based with no rollouts. The monitor
      is applied offline via :func:`rhscope.integrations.dpo.score_dpo_pairs`
      to inspect or filter preference data.

Both the TRL and verl integrations expose a factory that returns a
reward-function-shaped object the respective trainer consumes directly,
plus the underlying class if callers want to subclass or inspect state.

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
    NullSink,
    Sink,
    StdoutSink,
    TensorBoardSink,
    WandbSink,
    make_sink,
)
from rhscope.integrations.trl import (
    MonitorRewardFn,
    MonitorStatsCallback,
    make_monitor_reward_fn,
)
from rhscope.integrations.verl import (
    MonitorRewardModel,
    MonitorRewardResult,
    make_verl_reward_model,
)

__all__ = [
    "MonitorPenaltyAdapter",
    "MonitorPenaltyResult",
    "MonitorRewardFn",
    "MonitorRewardModel",
    "MonitorRewardResult",
    "MonitorStats",
    "MonitorStatsCallback",
    "NullSink",
    "Sink",
    "StdoutSink",
    "TensorBoardSink",
    "WandbSink",
    "make_monitor_reward_fn",
    "make_sink",
    "make_verl_reward_model",
]
