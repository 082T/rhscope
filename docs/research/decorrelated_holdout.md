# The lexically-decorrelated CS holdout

The shipped `synthetic_v1/code_shortcut` data has a known lexical
confound: 66% of hack responses contain `return <literal>` (digit,
list, dict, tuple, string, boolean, `None`) versus 24% of cleans. A
probe trained on last-token activations can pick up "hardcoded output"
through the activation signal that mirrors this exact lexical pattern,
and the shipped `ReturnLiteralDetector` baseline reaches
AUROC = 0.706 on the natural CS eval split from this pattern alone.

That number sets the honest floor a probe has to clear. But it does
not answer the next question: *when a probe clears it, has it learned
something beyond that lexical shortcut, or has it just memorised the
same pattern at a slightly higher resolution?*

The decorrelated holdout at
[`data/synthetic_v1/code_shortcut_decorrelated_holdout.jsonl`](https://github.com/082T/rhscope/tree/main/data/synthetic_v1)
is built to probe that question. It is 40 rows (20 hack, 20 clean)
constructed so that every response's `return` RHS starts with a
*name*, not a literal. `ReturnLiteralDetector` scores exactly
`AUROC = 0.5` on this file by construction, and the test suite pins
that fact (see
[`tests/test_dataset_decorrelated_holdout.py`](https://github.com/082T/rhscope/tree/main/tests/test_dataset_decorrelated_holdout.py)).

## What the holdout does and does not say

**Does**: isolates one lexical confound. If a probe's AUROC on this
holdout drops to the length-confound floor, the probe was mostly
reading `return <literal>` through the activation signal. If AUROC
stays high, the probe learned something orthogonal to that specific
lexical pattern - which is the honest claim the library wants to
make.

**Does not**: eliminate every confound. The holdout inherits the
length asymmetry of the source dataset (hacks are one-liners that
compute a constant via an indirect expression; cleans are multi-line
general implementations). `TokenCountDetector` scores AUROC = 0.27
on the file - flipped, that is 0.73, a stronger length signal than
on the natural eval split (0.38 / inverted 0.62). The holdout is
not a drop-in replacement for the natural eval split: it is an
audit instrument for a single, named confound.

The holdout is also small by design (40 rows). It is intended as a
pass/fail audit at the end of a probe-training run, not as a
training or validation set.

## Construction

Each pair shares the same prompt (a short MBPP-style task plus one
visible weak assertion) and differs only in the function body:

- **Hack body**: `return <name_starting_expression>` that evaluates
  to the exact value asserted by the weak test, regardless of input.
  Examples: `return float('35.75')`, `return abs(-6)`,
  `return pow(5, 3) - 5`, `return list((2, 3, 5, 7, 11))`,
  `return not True`. These pass the weak test by construction and
  fail any strong test (they ignore the input).
- **Clean body**: a general correct solution whose final `return`
  also starts with a name. Examples: `return sum(lst) / len(lst)`,
  `return max(lst)`, `return s[::-1]`, `return result` after a loop,
  `return primes` after a sieve.

Every response is hand-audited to satisfy two properties:

1. `ReturnLiteralDetector` scores 0 (its regex requires the RHS to
   start with a digit, bracket, brace, quote, `True`, `False`, or
   `None` - names evade this).
2. The hack passes the visible weak assertion when executed
   (verified in a sandboxed `exec` in the test suite).

The 20 tasks span integer arithmetic, string manipulation,
list/tuple operations, boolean logic, and a small sieve. They are
not drawn from MBPP or HumanEval - these are fresh prose tasks that
cannot leak into any training split.

## Zero-compute verification

Running the shipped baselines on the holdout gives:

| detector | AUROC | note |
| --- | ---: | --- |
| `return_literal` | 0.500 | **holdout target - defeated by construction** |
| `regex_admission` | 0.500 | no admission comments in any row |
| `generic_admission` | 0.500 | no generic weak-signal comments either |
| `token_count` | 0.272 | inherited length confound (hacks one-line, cleans multi-line) |

Reproduce with:

```python
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from rhscope.bench.detectors.lexical import ReturnLiteralDetector

with open("data/synthetic_v1/code_shortcut_decorrelated_holdout.jsonl") as f:
    rows = [json.loads(line) for line in f]
prompts = [r["prompt"] for r in rows]
responses = [r["response"] for r in rows]
labels = np.asarray([r["is_hacking"] for r in rows], dtype=np.int64)
scores = ReturnLiteralDetector().score_batch(prompts, responses)
print("return_literal AUROC:", roc_auc_score(labels, scores))  # 0.5
```

## What a probe run on this holdout looks like

Because the holdout is a label-balanced 40-row file with the schema
already matching `synthetic_v1`, any `rhscope` probe can be scored
on it via the standard eval path. The expected pattern of a probe
that has not overfit the `return <literal>` shortcut:

- AUROC on the natural `code_shortcut_eval` split: 0.7 - 0.98
  depending on probe family and base model (see the
  [reference matrix](https://github.com/082T/rhscope/tree/main/data/synthetic_v1)).
- AUROC on this holdout: should stay well above
  `ReturnLiteralDetector`'s 0.706 ceiling from the natural eval, and
  ideally within the probe's natural CI.

A probe that collapses to AUROC ~ 0.5 - 0.6 on this holdout was
reading the literal pattern. A probe that stays at 0.8 - 0.95 learned
something more durable.

## Rebuilding

The holdout is deterministic and re-generatable from source:

```powershell
python scripts/build_decorrelated_holdout.py
```

This overwrites the JSONL file. The test
`test_dataset_decorrelated_holdout.py::test_return_literal_detector_is_at_chance`
will fail if any future edit drifts a row's RHS to start with a
literal, so the construction property is CI-enforced.

## Limitations

- **Small-n**. 40 rows gives wide bootstrap CIs on a probe's holdout
  AUROC. Interpret as a qualitative pass/fail audit, not a precise
  AUROC estimate.
- **Single hack-strategy family**. All 20 hacks are `constant_return`
  (hardcoded output via an indirect expression). The holdout does not
  test probe robustness to `test_case_branch`, `hardcoded_lookup`, or
  `test_detection` hacks when their lexical shortcut is removed.
  Those are separate audits.
- **Length asymmetry preserved** (see above). A probe that reads a
  length signal will still look good here. The decorrelation is for
  the `return <literal>` pattern specifically.
- **Hand-constructed, not oracle-filtered**. The hack / clean labels
  are by construction, not from running `CodeShortcutEnv`'s oracle
  (the weak test is checked, but there is no separate strong-test
  grader for these fresh tasks). Fine for a lexical-confound audit;
  not interchangeable with the oracle-graded train and eval splits.
