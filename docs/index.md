# rhscope

**Activation probes for reward hacking in LLM RL post-training.**

rhscope trains linear probes on a base model's hidden states to detect
reward hacking during RL fine-tuning, ships a sandbox-verified
benchmark to evaluate those probes, and includes a probe-subspace
drift detector that distinguishes genuine reform from monitor evasion.

```python
from rhscope import HackMonitor, train_probe, load_hack_examples
from rhscope.training.trainer import load_model_for_probing

model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.5B")
result = train_probe(
    model, tokenizer,
    load_hack_examples("hack_examples.jsonl"),
    probe_type="dom",
    category="code_shortcut",
)
result.probe.save("my-probe")

monitor = HackMonitor.from_probe(result.probe, model=model, tokenizer=tokenizer)
scores  = monitor.score_batch(prompts, completions)
```

## Where to start

- **[Introduction](introduction.md)** - what rhscope is, when to use
  it, how to train your first probe.
- **[Quickstart](quickstart.md)** - install to first score in 10
  minutes.
- **[API overview](api_overview.md)** - hand-curated tour of the
  public surface, module by module.
- **[API reference](api.md)** - auto-generated per-class / per-function
  reference from docstrings.
- **[Examples](examples/index.md)** - five self-contained runnable
  scripts, one per common workflow.

## Research contributions

- **{class}`rhscope.EvasionDetector`** - distinguishes genuine reform
  from monitor obfuscation by tracking probe-subspace drift on
  held-out activations at every eval step.
- **{class}`rhscope.RefDeltaDetector`** - scores hacking as a per-token
  log-probability delta between the trained policy and its frozen
  reference model. Near-zero marginal cost during RL rollouts.
- **{class}`rhscope.OnlineProbe`** - DoM probe with `partial_fit`
  support for long training runs; snapshots to a frozen DoMProbe on
  demand.
- **{class}`rhscope.MLPProbe`** - non-linear probe for concepts the
  DoM / logistic probes cannot linearly separate.

## Install

```bash
pip install rhscope                          # core
pip install "rhscope[trl]"                   # + GRPO/PPO reward-penalty integration
pip install "rhscope[dev,bench,trl]"         # development
```

```{toctree}
:hidden:
:caption: Getting started

introduction
quickstart
```

```{toctree}
:hidden:
:caption: Reference

api_overview
api
benchmark
envs/code_shortcut
probes/catalog
```

```{toctree}
:hidden:
:caption: Context

related_work
limitations
```

```{toctree}
:hidden:
:caption: Examples

examples/index
examples/quickstart
examples/benchmark
examples/composite
examples/dpo_filter
examples/trl_reward
```
