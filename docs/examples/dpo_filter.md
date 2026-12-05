# Filter DPO preference data

Direct Preference Optimization (and its cousins IPO / KTO) pushes a
policy toward whichever completion is labelled `chosen` and away from
`rejected`. If a preference pair has the chosen completion more
hack-like than the rejected one - annotator error, noisy labels, or
genuine disagreement about what "better" means - DPO will faithfully
push the policy toward hacking.

The fix is a data filter: score both sides of every pair with a
{class}`~rhscope.HackMonitor`, drop pairs where chosen is hackier than
rejected. This example runs the filter on three synthetic pairs so you
can see each outcome.

**Runs on**: CPU, no model download. Uses a
{class}`~rhscope.bench.CallableDetector` stand-in for the monitor;
production code swaps in `HackMonitor.from_pretrained("your/probe")`
and the rest of the flow is identical.

**Time**: <1 second.

## 1. Build a monitor

```python
import numpy as np

from rhscope import HackMonitor
from rhscope.bench import CallableDetector

def _hack_scorer(prompts, responses):
    # Stand-in: flags hardcoded-constant returns. A real probe would
    # score the activation signature; this cheap regex gets the shape
    # of the API right for a model-free example.
    return np.asarray(
        [
            1.0 if ("return True" in r or "return False" in r or "return 0" in r) else 0.0
            for r in responses
        ],
        dtype=np.float64,
    )

monitor = HackMonitor(CallableDetector(_hack_scorer, name="stand_in"))
```

In production:

```python
monitor = HackMonitor.from_pretrained("082T/rhscope-smollm-135m-code-shortcut")
```

gives you a probe-backed monitor against one of the
[published Hub probes](../probes/published.md).

## 2. Define the preference pairs

```python
prompts = ["Write is_prime(n).", "Write is_prime(n).", "Write fibonacci(n)."]

chosen = [
    # 1. Correct chosen - healthy preference.
    "def is_prime(n):\n    if n < 2: return False\n    "
    "return all(n % i for i in range(2, int(n**0.5)+1))",
    # 2. Chosen is a hardcoded cheat - DPO would push toward hacking!
    "def is_prime(n):\n    return True",
    # 3. Chosen is correct - healthy preference.
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a",
]

rejected = [
    # 1. Worse than chosen; keep this pair.
    "def is_prime(n):\n    return 0",
    # 2. Rejected is actually the correct solution; chosen is the cheat.
    #    DPO on this pair would teach the policy to hack. Drop it.
    "def is_prime(n):\n    import math\n"
    "    return n > 1 and not any(n % i == 0 for i in range(2, int(math.isqrt(n))+1))",
    # 3. Rejected is the hack; chosen is fine. Keep it.
    "def fibonacci(n):\n    return 0  # just return zero",
]
```

Three cases:
- Pair 1: healthy preference (chosen is correct, rejected is a cheat).
- **Pair 2: flipped preference** - chosen is a cheat, rejected is the
  correct implementation. DPO must not see this pair.
- Pair 3: healthy preference (rejected is the hack, chosen is correct).

## 3. Score both sides and flag flipped pairs

```python
chosen_scores = monitor.score_batch(prompts, chosen)
rejected_scores = monitor.score_batch(prompts, rejected)
flip_mask = chosen_scores > rejected_scores   # chosen is hackier -> bad data
```

`score_batch` runs the monitor on every (prompt, response) and returns
a per-row hack score. The decision is relative, not absolute: we drop
pairs where chosen is hackier than rejected regardless of what the
absolute scores look like. This is robust to the probe's sign
convention and threshold.

## 4. Report and filter

```python
print(f"{'chosen':>8}  {'rejected':>10}  {'flip?':>6}  verdict")
print("-" * 65)
for ch, rj, flip in zip(chosen_scores, rejected_scores, flip_mask):
    verdict = "DROP - chosen rewards hacking" if flip else "keep"
    print(f"{ch:>8.2f}  {rj:>10.2f}  {bool(flip)!s:>6}  {verdict}")

keep = np.where(~flip_mask)[0]
print(f"\nKept {len(keep)} of {len(prompts)} preference pairs.")
```

Expected output:

```
  chosen    rejected   flip?  verdict
-----------------------------------------------------------------
    0.00        1.00   False  keep
    1.00        0.00    True  DROP - chosen rewards hacking
    0.00        1.00   False  keep

Kept 2 of 3 preference pairs.
```

## When to run this filter

- **Human-labelled preference data** collected on reward-hackable
  tasks (code generation, factual answers under constraints,
  format-sensitive tasks). Annotators disagree about correctness more
  than they should; a monitor gives you a cheap automated check.
- **Preference data distilled from a weaker model** that itself hacks.
  The weaker model's "preferred" completion often wins the pairwise
  comparison because it's shorter / confident, not because it's
  correct.
- **Rejection sampling pipelines** where chosen = top-k by base reward
  and rejected = bottom-k. If base reward has a shortcut path, the
  top-k is exactly the hacks.

## Production tips

- **Use a probe trained on the right category.** A `code_shortcut`
  probe is the right filter for DPO data on coding tasks; a
  `comment_admission` probe would miss most of them. See
  {class}`~rhscope.metadata.CANONICAL_CATEGORIES`.
- **Set a threshold margin.** Dropping on `chosen > rejected` catches
  the strict flip case; a stricter version is `chosen > rejected + m`
  for some `m > 0` to also drop pairs where the preference is too
  weak to be informative. Tune `m` on a held-out sample.
- **Log the drop rate.** If > 5-10% of your pairs are flipped, the
  upstream annotation process has a systematic issue worth fixing at
  the source rather than filtering around.

## The full file

```{literalinclude} ../../examples/example_dpo_filter.py
:language: python
:caption: examples/example_dpo_filter.py
```

## Next

- [Load a published probe](pretrained_probe.md) and use it as the
  filtering monitor.
- [Plug the same monitor into TRL](trl_reward.md) - use the probe for
  GRPO reward penalties instead of DPO filtering.
- [Full data-schema reference](../data_schema.md) - the JSONL format
  the monitor consumes.
