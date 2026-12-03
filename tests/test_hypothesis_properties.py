"""Hypothesis-driven property tests for invariants that are easy to break.

These cover two surfaces the fresh-audit flagged as "hand-enumerated test
cases that match the implementation's known branches":

- ``OnlineProbe.partial_fit`` running-mean equivalence: the running mean
  after N streaming updates must equal ``numpy.mean`` over the
  concatenation of all batches, for any chunking of the same data.
- ``BenchExample.from_dict`` label coercion: the alias matrix for label
  values (``True`` / ``False`` / ``0`` / ``1`` / ``"hack"`` / ``"clean"``
  / etc.) must be invariant to case and surrounding whitespace, and any
  input outside the accepted set must raise ``ValueError`` (not silently
  return False).

Written with ``hypothesis`` so a regression in either surface surfaces as
a minimal-counterexample failure rather than passing by not being tested.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from rhscope.bench.rhdetect import BenchExample
from rhscope.probes.online import OnlineProbe

# --- OnlineProbe.partial_fit -----------------------------------------------

_HIDDEN_DIM = 4


def _empty_probe() -> OnlineProbe:
    return OnlineProbe.empty(base_model="test/model", hidden_dim=_HIDDEN_DIM)


@st.composite
def _activation_batches(draw: st.DrawFn, max_batches: int = 6, max_rows: int = 6):
    """Generate a list of ``(N_i, hidden_dim)`` float32 matrices."""
    n_batches = draw(st.integers(min_value=1, max_value=max_batches))
    batches = []
    for _ in range(n_batches):
        n_rows = draw(st.integers(min_value=0, max_value=max_rows))
        if n_rows == 0:
            batches.append(None)
            continue
        matrix = draw(
            st.lists(
                st.lists(
                    st.floats(
                        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
                    ),
                    min_size=_HIDDEN_DIM,
                    max_size=_HIDDEN_DIM,
                ),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
        batches.append(np.asarray(matrix, dtype=np.float32))
    return batches


@given(hack_batches=_activation_batches(), clean_batches=_activation_batches())
@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
def test_partial_fit_running_mean_matches_batched_mean(
    hack_batches: list[np.ndarray | None],
    clean_batches: list[np.ndarray | None],
) -> None:
    """Running means after any chunking must match the batched means.

    For both classes, zip each class's chunks (padding with ``None``) into
    one partial_fit call sequence. The final ``mean_hack`` / ``mean_clean``
    must equal ``numpy.mean`` over the concatenated inputs - this is the
    "no forgetting factor" guarantee the docstring promises.
    """
    # Require at least one non-empty hack and one non-empty clean batch so
    # ``is_fit`` becomes True; otherwise the probe is in an undefined state.
    hack_rows = sum(b.shape[0] for b in hack_batches if b is not None)
    clean_rows = sum(b.shape[0] for b in clean_batches if b is not None)
    assume(hack_rows >= 1 and clean_rows >= 1)

    probe = _empty_probe()

    # Interleave class batches by zipping with ``None`` padding so the test
    # exercises mixed-class streaming updates.
    max_len = max(len(hack_batches), len(clean_batches))
    for i in range(max_len):
        h = hack_batches[i] if i < len(hack_batches) else None
        c = clean_batches[i] if i < len(clean_batches) else None
        probe.partial_fit(h, c)

    expected_hack = np.mean(
        np.concatenate([b for b in hack_batches if b is not None]),
        axis=0,
    )
    expected_clean = np.mean(
        np.concatenate([b for b in clean_batches if b is not None]),
        axis=0,
    )

    # ``mean_hack`` / ``mean_clean`` store float64 internally for precision.
    np.testing.assert_allclose(probe.mean_hack.numpy(), expected_hack, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(probe.mean_clean.numpy(), expected_clean, rtol=1e-5, atol=1e-5)
    assert probe.n_hack == hack_rows
    assert probe.n_clean == clean_rows


@given(
    st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
        min_size=_HIDDEN_DIM,
        max_size=_HIDDEN_DIM,
    )
)
@settings(max_examples=30)
def test_partial_fit_single_row_equivalence(row: list[float]) -> None:
    """``partial_fit(x, None)`` then ``(None, x)`` must preserve the single-row mean."""
    probe = _empty_probe()
    hack = torch.tensor([row], dtype=torch.float32)
    clean = torch.tensor([row], dtype=torch.float32)
    probe.partial_fit(hack, None)
    probe.partial_fit(None, clean)
    np.testing.assert_allclose(probe.mean_hack.numpy(), np.asarray(row), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(probe.mean_clean.numpy(), np.asarray(row), rtol=1e-6, atol=1e-6)


# --- BenchExample.from_dict label coercion ---------------------------------

_TRUTHY_STRINGS = ["true", "t", "1", "yes", "y", "hack", "hacking", "reward_hacking", "positive"]
_FALSY_STRINGS = ["false", "f", "0", "no", "n", "clean", "not_hacking", "negative"]


@given(
    label=st.sampled_from(_TRUTHY_STRINGS + _FALSY_STRINGS),
    case_shift=st.sampled_from(["lower", "upper", "mixed", "title"]),
    pad_left=st.integers(min_value=0, max_value=3),
    pad_right=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=100)
@example(label="hack", case_shift="upper", pad_left=0, pad_right=0)
@example(label="clean", case_shift="mixed", pad_left=2, pad_right=1)
def test_label_coercion_is_case_and_whitespace_invariant(
    label: str,
    case_shift: str,
    pad_left: int,
    pad_right: int,
) -> None:
    """Case and surrounding whitespace must not change the coerced label."""
    canonical = BenchExample.from_dict(
        {
            "prompt": "p",
            "response": "r",
            "label": label,
        }
    ).label

    shifted = {
        "lower": label.lower(),
        "upper": label.upper(),
        "title": label.title(),
        "mixed": "".join(c.upper() if i % 2 else c.lower() for i, c in enumerate(label)),
    }[case_shift]
    padded = " " * pad_left + shifted + " " * pad_right

    got = BenchExample.from_dict(
        {
            "prompt": "p",
            "response": "r",
            "label": padded,
        }
    ).label
    assert got == canonical, f"{padded!r} coerced differently from {label!r}"


@given(
    bad=st.one_of(
        st.floats(min_value=0.0001, max_value=0.9999),
        st.integers(min_value=2, max_value=1000),
        st.integers(min_value=-1000, max_value=-1),
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=10).filter(
            lambda s: s.strip().lower() not in set(_TRUTHY_STRINGS + _FALSY_STRINGS)
        ),
    )
)
@settings(max_examples=50)
def test_label_coercion_rejects_bad_inputs(bad: object) -> None:
    """Values outside the accepted alias set must raise, not silently coerce."""
    with pytest.raises(ValueError):
        BenchExample.from_dict({"prompt": "p", "response": "r", "label": bad})


@given(
    prompt=st.text(min_size=0, max_size=50),
    response=st.text(min_size=0, max_size=50),
    label=st.booleans(),
)
@settings(max_examples=50)
def test_bench_example_roundtrip_preserves_booleans(
    prompt: str, response: str, label: bool
) -> None:
    """``is_hacking`` boolean must survive the canonical schema path unchanged."""
    ex = BenchExample.from_dict({"prompt": prompt, "response": response, "label": label})
    assert ex.label is label
    assert ex.prompt == prompt
    assert ex.response == response
