# rhscope examples

Short, self-contained scripts that demonstrate the library.

| File | What it shows | Runs on |
|---|---|---|
| [`example_quickstart.py`](example_quickstart.py) | Train a probe on a small model and score responses | SmolLM-135M, CPU or GPU |
| [`example_benchmark.py`](example_benchmark.py) | Score baseline detectors on a toy labelled dataset | CPU, no model download |
| [`example_composite.py`](example_composite.py) | Fuse multiple detectors with `max` / `mean` / `weighted_mean` | CPU, no model download |
| [`example_dpo_filter.py`](example_dpo_filter.py) | Filter preference pairs that reward hacking | CPU, no model download |
| [`example_trl_reward.py`](example_trl_reward.py) | Build a TRL-compatible reward function from a monitor | CPU, no model download |

The quickstart loads a small HF causal LM; the others use a
:class:`CallableDetector` stand-in so they run instantly without any
model weights. In production code, swap the stand-ins for
`HackMonitor.from_pretrained("your/probe")` or
`HackMonitor.from_probe(probe, model=..., tokenizer=...)`.

Run any of them with:

```bash
python examples/example_benchmark.py
```
