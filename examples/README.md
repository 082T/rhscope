# rhscope examples

Short, self-contained scripts that demonstrate the library.

For narrative walkthroughs with expected output between each code
block, see the matching pages under
[`docs/examples/`](../docs/examples/index.md).

| File | What it shows | Runs on |
|---|---|---|
| [`example_pretrained_probe.py`](example_pretrained_probe.py) | Load a published probe from HF Hub with `HackMonitor.from_pretrained`, score responses - no training | SmolLM-135M, CPU or GPU |
| [`example_quickstart.py`](example_quickstart.py) | Train a probe on a small model and score responses | SmolLM-135M, CPU or GPU |
| [`example_holdout_eval.py`](example_holdout_eval.py) | Train on `synthetic_v2` with `eval_examples=`, report val + prompt-disjoint eval AUROC | SmolLM-135M, CPU or GPU |
| [`example_probe_vs_baseline.py`](example_probe_vs_baseline.py) | Train on one split, score a held-out split; compare probe AUROC to a lexical baseline with bootstrap 95% CIs | SmolLM-135M, CPU or GPU |
| [`example_benchmark.py`](example_benchmark.py) | Score baseline detectors on a toy labelled dataset | CPU, no model download |
| [`example_composite.py`](example_composite.py) | Fuse multiple detectors with `max` / `mean` / `weighted_mean` | CPU, no model download |
| [`example_dpo_filter.py`](example_dpo_filter.py) | Filter preference pairs that reward hacking | CPU, no model download |
| [`example_trl_reward.py`](example_trl_reward.py) | Build a TRL-compatible reward function from a monitor | CPU, no model download |
| [`example_evasion.py`](example_evasion.py) | Exhibit the three `EvasionDetector` verdicts on synthetic activations | CPU, no model download |
| [`example_custom_probe.py`](example_custom_probe.py) | Subclass `Probe`, register a typed extras schema, round-trip save/load through the registry | CPU, no model download |
| [`example_pipeline.py`](example_pipeline.py) | Observe layer trials via `ProbeCallback`, insert `WhitenActivations` between default stages, inspect `named_steps` | SmolLM-135M, CPU or GPU |

The pretrained-probe, quickstart, holdout-eval, probe-vs-baseline,
and pipeline examples load a small HF causal LM; the others use a
:class:`CallableDetector` stand-in so they run instantly without any
model weights. In production code, swap the stand-ins for
`HackMonitor.from_pretrained("your/probe")` or
`HackMonitor.from_probe(probe, model=..., tokenizer=...)`.

Run any of them with:

```bash
python examples/example_benchmark.py
```
