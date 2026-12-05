# Examples

Short, self-contained scripts that demonstrate the library. Every page
here is a `literalinclude` of a runnable `.py` file from the
[`examples/`](https://github.com/082T/rhscope/tree/main/examples)
directory of the repository - the code you see is the code that runs.

| Example | What it shows | Runs on |
|---|---|---|
| [Load a published probe](pretrained_probe.md) | Pull a pretrained probe from HF Hub with `HackMonitor.from_pretrained`, score responses, no training needed. | CPU or GPU, downloads SmolLM-135M |
| [Train your first probe](first_probe.md) | Train a DoM probe on a small HF model and use it as a monitor. | CPU or GPU, downloads SmolLM-135M |
| [Train with a held-out eval split](holdout_eval.md) | Train on `synthetic_v2` with `eval_examples=`, report both val-selection AUROC and prompt-disjoint eval AUROC. | CPU or GPU, downloads SmolLM-135M |
| [Evaluate a probe vs a lexical baseline](probe_vs_baseline.md) | Train on one split, score a held-out split, compare probe AUROC to `ReturnLiteralDetector` with stratified bootstrap 95% CIs. | CPU or GPU, downloads SmolLM-135M |
| [Benchmark baseline detectors](benchmark.md) | Score `RandomDetector` and `TokenCountDetector` on a toy labelled set. | CPU, no model |
| [Compose multiple detectors](composite.md) | Fuse detectors with `max` / `mean` / `weighted_mean` reducers. | CPU, no model |
| [Filter DPO preference data](dpo_filter.md) | Flag preference pairs where the chosen completion is more hack-like than the rejected. | CPU, no model |
| [Plug a monitor into TRL](trl_reward.md) | Build a TRL-compatible reward function from a `HackMonitor`. | CPU, no model |
| [Detect obfuscation on synthetic activations](evasion.md) | Exhibit the three `EvasionDetector` verdicts (stable / reforming / obfuscating) on hand-crafted activations. | CPU, no model |
| [Write your own probe](custom_probe.md) | Subclass `Probe`, register a typed extras schema, round-trip save/load through the registry. | CPU, no model |
| [Compose a probe-training pipeline](pipeline.md) | Observe layer trials via `ProbeCallback`, insert `WhitenActivations` between default stages, inspect `named_steps`. | CPU or GPU, downloads SmolLM-135M |

Four examples need a real model (SmolLM-135M, ~270 MB): the first
four. The rest use a `CallableDetector` stand-in or synthetic tensors
so they run instantly without model weights. In production you swap
the stand-in for `HackMonitor.from_pretrained("your/probe")` or
`HackMonitor.from_probe(probe, model=..., tokenizer=...)`.

```{toctree}
:hidden:

pretrained_probe
first_probe
holdout_eval
probe_vs_baseline
benchmark
composite
dpo_filter
trl_reward
evasion
custom_probe
pipeline
```
