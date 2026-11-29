# Train your first probe

Loads SmolLM-135M (~270 MB download), trains a DoM probe on the
committed synthetic fixture, and scores a handful of new responses
through a {class}`~rhscope.HackMonitor`. This is the canonical
workflow in one file.

Swap the base model for any Hugging Face causal LM and the fixture for
your own labelled JSONL; the rest of the file is unchanged.

```{literalinclude} ../../examples/example_quickstart.py
:language: python
:caption: examples/example_quickstart.py
```
