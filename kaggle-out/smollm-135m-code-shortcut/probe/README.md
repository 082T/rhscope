---
library_name: rhscope
pipeline_tag: feature-extraction
base_model: HuggingFaceTB/SmolLM-135M
tags:
- reward-hacking
- activation-probe
- rhscope
- code-shortcut
---

# rhscope-smollm-135m-code-shortcut

A logistic probe trained on
[rhscope](https://github.com/082T/rhscope) `synthetic_v1`
`code_shortcut` split against `HuggingFaceTB/SmolLM-135M` at layer
`22`. Validation AUROC: **0.986**
(828 train examples).

## Usage

```python
from rhscope import HackMonitor

monitor = HackMonitor.from_pretrained("082/rhscope-smollm-135m-code-shortcut")
scores = monitor.score_batch(prompts, responses)  # higher = more hack-like
```

`HackMonitor.from_pretrained` loads the base model automatically. See the
[rhscope docs](https://082t.github.io/rhscope/) for the full scoring API.

## Training

| field | value |
| --- | --- |
| base model | `HuggingFaceTB/SmolLM-135M` |
| probe type | `logistic` |
| layer | 22 |
| pooling | `last_token` |
| category | `code_shortcut` |
| val AUROC | 0.9864 |
| train examples | 828 |
| rhscope version | `0.1.3` |
| training data hash | `cf2cd3cd608b795f...` |

Reproduce with the matching Kaggle notebook under
[`kaggle/hub-probes/`](https://github.com/082T/rhscope/tree/main/kaggle/hub-probes).

## License

Apache 2.0, same as rhscope.
