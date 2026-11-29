# Compose multiple detectors

:class:`~rhscope.CompositeDetector` fuses any number of detectors into
one, using `max` (veto ensemble), `mean`, or `weighted_mean` as the
reducer. Combine two trained probes (one per category), a probe plus
an external LLM-as-judge you wrap in :class:`~rhscope.CallableDetector`,
or a probe plus your own rule.

This example uses two in-process `CallableDetector` scorers as
stand-ins so it runs instantly without loading a model. In real use
these would be real probes or real external scorers.

```{literalinclude} ../../examples/example_composite.py
:language: python
:caption: examples/example_composite.py
```
