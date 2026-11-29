# Benchmark baseline detectors

Shows the shape of a {class}`~rhscope.bench.RHDetectBench` evaluation
on a six-example toy dataset. Two neutral baselines - the chance-line
{class}`~rhscope.bench.RandomDetector` and the length-only
{class}`~rhscope.bench.TokenCountDetector` - are scored so you can see
the pooled + per-category AUROC, Youden-J accuracy, ECE, and Brier
output that the harness produces for any detector.

For the probe-side of the comparison you would substitute
{class}`~rhscope.ProbeDetector` built from a trained probe.

```{literalinclude} ../../examples/example_benchmark.py
:language: python
:caption: examples/example_benchmark.py
```
