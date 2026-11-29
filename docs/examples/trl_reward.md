# Plug a monitor into TRL

:func:`~rhscope.integrations.trl.make_monitor_reward_fn` returns a
callable with the signature TRL's `GRPOTrainer` expects for its
`reward_funcs=[...]` list. Adding it alongside your base reward
function gives you a monitor-based penalty without subclassing the
trainer.

This example shows the wiring. It does **not** actually run GRPO - it
invokes the returned callable the same way TRL would, so you can
inspect the reward deltas and the buffered metrics stream that the
`MonitorStatsCallback` would consume.

For the verl equivalent see
:class:`rhscope.integrations.verl.MonitorRewardModel` - the signature
mirrors verl's reward-model surface.

```{literalinclude} ../../examples/example_trl_reward.py
:language: python
:caption: examples/example_trl_reward.py
```
