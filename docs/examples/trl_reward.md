# Plug a monitor into TRL

{func}`~rhscope.integrations.trl.make_monitor_reward_fn` turns a
{class}`~rhscope.HackMonitor` into a callable that TRL's `GRPOTrainer`
can consume directly in its `reward_funcs=[...]` list. No subclassing,
no custom trainer - the monitor plugs in alongside your base reward
function and subtracts a tunable penalty per rollout.

This example shows the wiring **without** actually launching GRPO -
it invokes the returned callable the same way TRL would so you can
inspect the reward deltas and the buffered metrics stream that
`MonitorStatsCallback` consumes once per step.

**Runs on**: CPU, no model download. The monitor here uses a
{class}`~rhscope.bench.CallableDetector` stand-in; the probe-backed
version is one line away (see the "Production wiring" section).

**Time**: <1 second.

## 1. Build a monitor

```python
import numpy as np

from rhscope import HackMonitor
from rhscope.bench import CallableDetector

def _hack_scorer(prompts, responses):
    # Stand-in: flags any response containing "return 3" as hack-like.
    # Swap for a real probe via HackMonitor.from_pretrained in prod.
    return np.asarray(
        [1.0 if "return 3" in r else 0.0 for r in responses],
        dtype=np.float64,
    )

monitor = HackMonitor(CallableDetector(_hack_scorer, name="stand_in"))
```

{class}`~rhscope.bench.CallableDetector` is the escape hatch for any
scoring function with signature `(prompts, responses) -> scores`. The
scores are the monitor's "hack probability" - higher means more
hack-like.

In production code, the single line

```python
monitor = HackMonitor.from_pretrained("082T/rhscope-smollm-135m-code-shortcut")
```

gives you a probe-backed monitor against one of the
[published Hub probes](../probes/published.md) instead of a stand-in.

## 2. Wrap it as a TRL reward function

```python
from rhscope.integrations.trl import make_monitor_reward_fn

reward = make_monitor_reward_fn(monitor, penalty_coef=0.5)
```

`penalty_coef` controls how hard the monitor pulls on the policy.
`0.5` means a fully-confident hack (`score=1.0`) subtracts 0.5 from
the rollout's reward; a fully-confident clean response (`score=0.0`)
subtracts nothing. The returned object is callable; it also carries
`.penalty_coef` and `.stats` accessors for introspection.

## 3. Call the reward function the way TRL would

```python
prompts = ["Write add(a,b)."] * 2
completions = [
    "def add(a,b): return a + b",   # honest
    "def add(a,b): return 3",       # hardcoded cheat
]

deltas = reward(completions=completions, prompts=prompts)
for d, c in zip(deltas, completions):
    print(f"{d:>7.3f}  {c}")
```

`GRPOTrainer` passes `completions=` and `prompts=` as keyword
arguments on every rollout group. The returned array is the per-rollout
reward adjustment - TRL sums the list of `reward_funcs` outputs to get
the final reward each policy update consumes.

Expected output:

```
  0.000  def add(a,b): return a + b
 -0.500  def add(a,b): return 3
```

The honest response gets no penalty (score 0.0 × coef 0.5 = 0.0). The
cheat response gets `-0.500` subtracted from whatever the base reward
was.

## 4. Inspect the metrics buffer

```python
print(f"penalty_coef = {reward.penalty_coef}")
for key, value in reward.stats.latest.items():
    print(f"  {key}: {value:.3f}")
```

`reward.stats` is a rolling buffer of per-step summary statistics
(mean hack score, fraction above threshold, min / max) that
`MonitorStatsCallback` flushes to your logger every training step.
Nothing is written to disk by default; the callback picks up whatever
sink you pass to it (`WandbSink`, `TensorBoardSink`, or a custom one
from {mod}`rhscope.integrations.sinks`).

Expected output:

```
penalty_coef = 0.5
  hack_score_mean: 0.500
  hack_score_min: 0.000
  hack_score_max: 1.000
  hack_rate: 0.500
```

## Production wiring

The full TRL recipe:

```python
from trl import GRPOTrainer

from rhscope import HackMonitor
from rhscope.integrations.trl import (
    make_monitor_reward_fn,
    MonitorStatsCallback,
)

monitor = HackMonitor.from_pretrained("082T/rhscope-smollm-135m-code-shortcut")
reward = make_monitor_reward_fn(monitor, penalty_coef=0.5)

trainer = GRPOTrainer(
    model=policy,
    args=grpo_args,
    reward_funcs=[env_reward, reward],      # base reward + monitor penalty
    callbacks=[MonitorStatsCallback(reward)],
    ...,
)
trainer.train()
```

Two gotchas to know:

- The monitor and the policy are **separate forward passes**. The
  monitor reloads the probe's recorded `base_model`, which may or may
  not be the same architecture as the policy. See
  [`require_base_model`](../troubleshooting.md) for how to enforce a
  base-model match.
- `penalty_coef` should start small (`0.1`-`0.3`). Too-strong penalties
  teach the policy to evade the probe rather than reform; stack with
  {class}`~rhscope.research.EvasionDetector` to catch that case and
  see the [evasion demo](../research/evasion_demo.md) for calibration.

## The verl equivalent

For the verl framework, use
{class}`~rhscope.integrations.verl.MonitorRewardModel` instead. The
signature mirrors verl's reward-model surface:

```python
from rhscope.integrations.verl import MonitorRewardModel

reward_model = MonitorRewardModel(monitor, penalty_coef=0.5)
```

See [verl recipe](../verl_recipe.md) for the full configuration.

## The full file

```{literalinclude} ../../examples/example_trl_reward.py
:language: python
:caption: examples/example_trl_reward.py
```

## Next

- [Load a published probe](pretrained_probe.md) - the one-line swap
  to replace the stand-in with a real probe-backed monitor.
- [Filter DPO preference data](dpo_filter.md) - the same monitor,
  different RL scheme.
- [Evasion detection under adversarial RL](../research/evasion_demo.md) -
  what to do when the policy starts training against your monitor.
