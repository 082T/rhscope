# Filter DPO preference data

If a preference pair has a *chosen* completion more hack-like than the
*rejected* one, DPO will push the policy toward hacking. Score the
pairs with a :class:`~rhscope.HackMonitor` and drop the flipped pairs
before training.

The example uses a :class:`~rhscope.CallableDetector` stand-in so it
runs without loading a model. In production, substitute
`HackMonitor.from_pretrained("your/probe")` or
`HackMonitor.from_probe(probe, model=..., tokenizer=...)` and the
rest of the flow is identical.

```{literalinclude} ../../examples/example_dpo_filter.py
:language: python
:caption: examples/example_dpo_filter.py
```
