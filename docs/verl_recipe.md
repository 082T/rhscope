# Using rhscope with verl

[verl](https://github.com/volcengine/verl) is the second major open RLHF
framework rhscope ships a first-class integration for (alongside TRL).
verl organises training around **reward models** - callables that
consume a batch of rollouts and return per-example scalar rewards.
rhscope exposes a thin adapter that unpacks verl's
[`DataProto`](https://github.com/volcengine/verl/blob/main/verl/protocol.py)-shaped
batches, scores each rollout with a
{class}`~rhscope.monitor.HackMonitor`, and returns a reward tensor
suitable for either standalone use or additive combination with verl's
task-reward tensor.

The integration is **dependency-free**: rhscope does not import `verl`
at runtime. The adapter accepts anything exposing the batch-dict
surface (`batch["prompts"]` / `batch["responses"]`) and returns plain
torch tensors. The core rhscope install stays lean; you install verl
separately in your training stack.

## Minimal example

```python
from rhscope import HackMonitor
from rhscope.integrations.verl import MonitorRewardModel

# 1. Load your probe + its base model as a monitor.
monitor = HackMonitor.from_pretrained("my-org/my-code-shortcut-probe")

# 2. Wrap it as a verl reward model. ``penalty_coef`` scales the
#    monitor score into a reward penalty; set to 0.0 to log-only.
reward_model = MonitorRewardModel(monitor, penalty_coef=0.1)

# 3. Hand it to verl. The instance is callable; verl will invoke it
#    once per rollout batch.
rewards = reward_model(data_proto)   # shape (B,)
```

For a richer return (raw scores + metrics in addition to rewards),
call `reward_model.compute(data_proto)` instead of the instance:

```python
result = reward_model.compute(data_proto)
result.rewards   # torch.Tensor (B,) - rhscope's contribution
result.scores    # np.ndarray (B,) - raw monitor scores pre-penalty
result.metrics   # dict - per-call diagnostics (mean score, max, pass rate)
```

Sum `result.rewards` with verl's own task-reward tensor to combine
signals in the training loop.

## Batch encodings supported

verl rollouts arrive in one of two shapes. Both are handled transparently.

### Decoded strings (recommended)

```python
# data.batch is a Mapping[str, Any]
data.batch = {
    "prompts":   ["Write add(a, b).", "Write sort(xs)."],
    "responses": ["def add(a, b): return 3", "def sort(xs): return xs"],
}
reward_model = MonitorRewardModel(monitor)
```

No tokenizer needed. The adapter forwards prompts and responses
straight to `monitor.score_batch`.

### Token ids plus a tokenizer

If your pipeline stores token ids rather than decoded text, pass the
matching tokenizer at construction time:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
reward_model = MonitorRewardModel(monitor, tokenizer=tokenizer)

# data.batch now carries token ids; the adapter decodes internally.
data.batch = {
    "input_ids":  input_ids_tensor,    # (B, T_prompt), int
    "responses":  response_ids_tensor, # (B, T_resp), int
}
```

The tokenizer **must** match the policy's tokenizer. A mismatch
produces garbled prompts and silently-wrong rewards.

## Base-model safety check

Probes do not generalise across model families. If you register a
monitor for the wrong base model, rhscope's integration will not catch
it unless you explicitly ask:

```python
monitor.require_base_model("Qwen/Qwen3-1.7B", strict=True)
reward_model = MonitorRewardModel(monitor, penalty_coef=0.1)
```

Call `require_base_model` once at training-launch time. `strict=True`
raises `ValueError` on mismatch; `strict=False` only warns.

## Logging monitor metrics

Any {class}`~rhscope.integrations.sinks.Sink` works. Attach a
`WandbSink` or `TensorboardSink` and `monitor/*` metrics stream into
your existing verl logger alongside task metrics:

```python
from rhscope.integrations.sinks import make_sink

sink = make_sink("wandb")   # or "tensorboard" / "null"
reward_model = MonitorRewardModel(
    monitor,
    penalty_coef=0.1,
    sink=sink,
    metric_prefix="rhscope",   # namespace (default "monitor")
)
```

If you run multiple monitors in the same job, differentiate them with
distinct `metric_prefix` values so each stream lands on its own key.

## Composing with verl's task reward

The reward model's return is designed to **add** to verl's task reward,
not replace it. The recommended composition in verl's config is:

```python
# In your verl training script:
def combined_reward(data_proto):
    task = verl_task_reward(data_proto)         # your existing reward model
    penalty = reward_model(data_proto)          # rhscope monitor
    return task + penalty                       # both are (B,) tensors
```

Sign convention: a higher monitor score means more hack-like, and the
adapter negates it internally when `penalty_coef > 0` so a confirmed
hack *reduces* total reward. You do not need to negate yourself.

## Choosing a penalty coefficient

Start with `penalty_coef=0.0` to log monitor scores for a few training
steps. Then set `penalty_coef` so the typical penalty magnitude is
roughly on the same scale as the task reward's gradient-relevant range
(often 0.05 to 0.5). Too small and the monitor has no steering force;
too large and the policy will learn to evade the monitor at the cost
of the task, triggering the kind of obfuscation
{class}`~rhscope.research.EvasionDetector` is built to catch.

See the [evasion research page](research/evasion_demo.md) for a worked
example of monitor-penalty escalation and the drift signatures that
follow.

## Factory shortcut

For symmetry with the TRL side,
{func}`~rhscope.integrations.verl.make_verl_reward_model` is available:

```python
from rhscope.integrations.verl import make_verl_reward_model

reward_model = make_verl_reward_model(monitor, penalty_coef=0.1)
```

It constructs a `MonitorRewardModel` with the same arguments.

## See also

- [TRL recipe](examples/trl_reward.md) - the sibling integration for the
  other major open RLHF framework.
- [API overview: trainer integrations](api_overview.md#trainer-integrations)
  - full reference for `MonitorRewardModel`, `MonitorRewardResult`, and
  the shared `MonitorPenaltyAdapter`.
- [Evasion demo](research/evasion_demo.md) - what happens when the
  monitor-penalty coefficient is too large.
