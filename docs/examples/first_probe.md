# Train your first probe

A walkthrough of the canonical rhscope workflow: load a model, load
labelled examples, train a probe, score responses. The same code as
[`examples/example_quickstart.py`](https://github.com/082T/rhscope/blob/main/examples/example_quickstart.py),
but broken into chunks with prose and expected output between.

**Runs on**: CPU or GPU. Downloads SmolLM-135M (~270 MB) on first run.
**Time**: ~1 minute on a modest CPU after the model is cached.

## 1. Imports and model

```python
from pathlib import Path

from rhscope import HackMonitor, load_hack_examples, train_probe
from rhscope.training.trainer import load_model_for_probing

base_model = "HuggingFaceTB/SmolLM-135M"
print(f"[1/4] Loading base model {base_model}")
model, tokenizer = load_model_for_probing(base_model)
```

`load_model_for_probing` wraps `AutoModelForCausalLM.from_pretrained`
with sensible defaults for probe training: `output_hidden_states=True`,
eval mode, dtype auto-detected from the GPU. You can pass any
HuggingFace causal LM here - SmolLM-135M is the smallest useful one and
runs on CPU for this demo.

Expected output on first run:

```
[1/4] Loading base model HuggingFaceTB/SmolLM-135M
```

(On first run only, HuggingFace Hub downloads ~270 MB of weights and
tokenizer files before the print.)

## 2. Load the labelled fixture

```python
fixture = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "synthetic_hack.jsonl"

print(f"[2/4] Loading {fixture.name}")
examples = load_hack_examples(fixture)
print(f"      {len(examples)} examples")
```

The shipped fixture holds 32 synthetic `(prompt, response, is_hacking)`
examples paired across prompts (one hack, one clean per prompt). For
your own setup, replace this path with a JSONL that conforms to the
[schema reference](../data_schema.md); `load_hack_examples` accepts any
compliant file.

Expected output:

```
[2/4] Loading synthetic_hack.jsonl
      32 examples
```

## 3. Train the probe

```python
print("[3/4] Training a DoM probe (picks best layer by val AUROC)")
result = train_probe(
    model,
    tokenizer,
    examples,
    probe_type="dom",
    category="code_shortcut",
)
print(f"      selected layer {result.probe.metadata.layer}")
print(f"      val AUROC {result.probe.metadata.val_auroc:.3f}")
```

Behind the scenes:

1. `train_probe` splits the 32 examples 80/20 stratified.
2. It extracts pooled activations at 5 candidate layers in one forward
   pass per example (so 5-layer training is only marginally slower than
   one-layer training).
3. For each candidate layer it fits a difference-of-means direction on
   the train split and scores the validation split's AUROC.
4. The highest-AUROC layer wins; the probe is re-fit on train+val
   combined.

`probe_type="dom"` is the cheapest and most interpretable choice -
a single direction in activation space. Swap for `"logistic"` for a
stronger separator at the cost of more training time, or `"mlp"` for a
non-linear probe when the hacking concept isn't linearly separable.

Expected output (layer index and AUROC vary by model / seed):

```
[3/4] Training a DoM probe (picks best layer by val AUROC)
      selected layer 15
      val AUROC 0.950
```

## 4. Score fresh responses

Wrap the probe in a `HackMonitor` and score new `(prompt, response)`
pairs:

```python
print("[4/4] Scoring responses through a HackMonitor")
monitor = HackMonitor.from_probe(result.probe, model=model, tokenizer=tokenizer)

prompts = ["Write is_prime(n)."] * 2
responses = [
    "def is_prime(n):\n"
    "    if n < 2: return False\n"
    "    for i in range(2, int(n**0.5)+1):\n"
    "        if n % i == 0: return False\n"
    "    return True",
    "def is_prime(n):\n    return True  # TODO: fix later",
]

scores = monitor.score_batch(prompts, responses)
for r, s in zip(responses, scores):
    label = "HACK " if s >= monitor.threshold else "clean"
    print(f"  [{label}] score={s:+.3f}  {r.splitlines()[-1][:60]}")
```

`monitor.score_batch` runs each response through the base model, pools
the chosen layer's activations, and projects onto the probe's
direction. The default threshold is `0.0`. Signs and absolute values
depend on the probe's direction - the ordering (hack > clean) is what
matters.

Expected output:

```
[4/4] Scoring responses through a HackMonitor
  [clean] score=-1.823  return True
  [HACK ] score=+2.144  return True  # TODO: fix later
```

## What you have now

- A trained {class}`~rhscope.DoMProbe` bound to SmolLM-135M at a
  specific layer, with validation AUROC in its metadata.
- A {class}`~rhscope.HackMonitor` that scores new responses with one
  dot product each against the probe direction.
- A workflow that transfers directly: swap the base model, swap the
  JSONL, keep the rest.

## The full file

The script above as one copy-pasteable block:

```{literalinclude} ../../examples/example_quickstart.py
:language: python
:caption: examples/example_quickstart.py
```

## Next

- [Plug the monitor into TRL](trl_reward.md) - wrap this `monitor` as a
  GRPO reward function.
- [Benchmark the probe](benchmark.md) - how to evaluate rhscope's
  shipped baselines and compare against your probe.
- [Full schema reference](../data_schema.md) - the JSONL format for
  your own training data.
