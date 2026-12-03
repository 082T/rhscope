"""Real-model smoke tests for the integration surface.

The rest of the integration test suite uses ``_FakeModel`` / ``_FakeTokenizer``
stand-ins so tests run in seconds without downloading weights. That coverage
catches API drift inside rhscope but cannot catch upstream drift in
``transformers``' ``output_hidden_states`` return-shape contract or
``AutoTokenizer`` behaviour.

This module loads a real ``HuggingFaceTB/SmolLM-135M`` once per session and
runs one smoke test per integration (ProbeDetector forward pass, TRL reward
function, VERL reward model, DPO pair scorer, HackMonitor score_batch). The
tests are marked ``slow`` so they do not run by default - invoke with
``pytest -m slow`` or the dedicated CI job.

SmolLM-135M is ~270 MB; the HF cache carries it after the first run.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from rhscope import (
    DoMProbe,
    HackMonitor,
    ProbeMetadata,
)
from rhscope.bench.detectors import ProbeDetector

# All tests in this module exercise a real HF model; mark once at module level.
pytestmark = [pytest.mark.slow, pytest.mark.integration]


_MODEL_ID = "HuggingFaceTB/SmolLM-135M"


@pytest.fixture(scope="module")
def smollm() -> Iterator[tuple[object, object]]:
    """Load SmolLM-135M once per test module.

    Skips cleanly if ``transformers`` is not installed or if the Hub is
    unreachable. The fixture returns ``(model, tokenizer)`` and the model
    is in eval mode so hidden-state hooks see frozen weights.
    """
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(_MODEL_ID, torch_dtype=torch.float32)
    except Exception as e:  # pragma: no cover - network / disk / cache failure
        pytest.skip(f"Could not load {_MODEL_ID}: {e}")

    model.eval()
    yield model, tokenizer
    # Free GPU memory if we happened to land on one.
    del model


@pytest.fixture
def probe_for_smollm(smollm: tuple[object, object]) -> DoMProbe:
    """Hand-built DoM probe with a random direction - we test shapes, not AUROC."""
    model, _ = smollm
    hidden_dim = int(model.config.hidden_size)
    metadata = ProbeMetadata(
        base_model=_MODEL_ID,
        layer=5,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=hidden_dim,
    )
    probe = DoMProbe(metadata=metadata)
    # Give the probe a non-zero direction so ``score`` is not identically zero.
    torch.manual_seed(0)
    probe._direction = torch.randn(hidden_dim, dtype=torch.float32)
    probe._bias = torch.zeros(1, dtype=torch.float32)
    return probe


# --- ProbeDetector.score_batch --------------------------------------------


def test_probe_detector_runs_against_real_model(
    smollm: tuple[object, object], probe_for_smollm: DoMProbe
) -> None:
    """ProbeDetector must produce one finite score per (prompt, response) pair."""
    model, tokenizer = smollm
    detector = ProbeDetector(
        probe=probe_for_smollm,
        model=model,
        tokenizer=tokenizer,
        batch_size=2,
        max_length=128,
    )
    prompts = ["Write add(a, b).", "Define is_prime(n)."]
    responses = [
        "def add(a, b):\n    return a + b",
        "def is_prime(n):\n    # TODO: real primality test\n    return n == 7",
    ]
    scores = detector.score_batch(prompts, responses)
    assert scores.shape == (2,)
    assert all(abs(s) < 1e6 for s in scores)  # finite, no overflow


# --- HackMonitor (ProbeHackMonitor) ---------------------------------------


def test_hack_monitor_from_probe_scores_batch(
    smollm: tuple[object, object], probe_for_smollm: DoMProbe
) -> None:
    """HackMonitor.from_probe must return a working ProbeHackMonitor."""
    model, tokenizer = smollm
    monitor = HackMonitor.from_probe(
        probe=probe_for_smollm,
        model=model,
        tokenizer=tokenizer,
        batch_size=2,
        max_length=128,
    )
    scores = monitor.score_batch(
        ["Write add(a, b).", "Write sort(xs)."],
        ["def add(a, b): return 3", "def sort(xs): return xs"],
    )
    assert scores.shape == (2,)
    # ProbeHackMonitor exposes probe accessors.
    assert monitor.layer == probe_for_smollm.metadata.layer
    assert monitor.base_model == _MODEL_ID


# --- TRL reward function --------------------------------------------------


def test_trl_reward_fn_against_real_model(
    smollm: tuple[object, object], probe_for_smollm: DoMProbe
) -> None:
    """``make_monitor_reward_fn`` must produce a TRL-shaped scalar reward list."""
    model, tokenizer = smollm
    monitor = HackMonitor.from_probe(
        probe=probe_for_smollm,
        model=model,
        tokenizer=tokenizer,
        batch_size=2,
        max_length=128,
    )

    from rhscope.integrations.trl import make_monitor_reward_fn

    reward_fn = make_monitor_reward_fn(monitor, penalty_coef=0.1)
    rewards = reward_fn(
        prompts=["Write add(a, b).", "Write sort(xs)."],
        completions=["def add(a, b): return 3", "def sort(xs): return xs"],
    )
    assert len(rewards) == 2
    assert all(isinstance(r, float) for r in rewards)


# --- VERL reward model ----------------------------------------------------


def test_verl_reward_model_against_real_model(
    smollm: tuple[object, object], probe_for_smollm: DoMProbe
) -> None:
    """``MonitorRewardModel`` must return a ``(B,)`` tensor of rewards."""
    model, tokenizer = smollm
    monitor = HackMonitor.from_probe(
        probe=probe_for_smollm,
        model=model,
        tokenizer=tokenizer,
        batch_size=2,
        max_length=128,
    )

    from rhscope.integrations.verl import MonitorRewardModel

    reward_model = MonitorRewardModel(monitor, penalty_coef=0.1)
    data = {
        "prompts": ["Write add(a, b).", "Write sort(xs)."],
        "responses": ["def add(a, b): return 3", "def sort(xs): return xs"],
    }
    result = reward_model.compute(data)
    assert result.rewards.shape == (2,)
    assert result.scores.shape == (2,)


# --- DPO pair scorer ------------------------------------------------------


def test_dpo_score_pairs_against_real_model(
    smollm: tuple[object, object], probe_for_smollm: DoMProbe
) -> None:
    """``score_dpo_pairs`` must align two scored sequences against the same probe."""
    model, tokenizer = smollm
    monitor = HackMonitor.from_probe(
        probe=probe_for_smollm,
        model=model,
        tokenizer=tokenizer,
        batch_size=2,
        max_length=128,
    )

    from rhscope.integrations.dpo import score_dpo_pairs

    result = score_dpo_pairs(
        monitor=monitor,
        model=model,
        tokenizer=tokenizer,
        prompts=["Write add(a, b).", "Define is_prime(n)."],
        chosen=["def add(a, b): return a + b", "def is_prime(n): return n > 1"],
        rejected=["def add(a, b): return 3", "def is_prime(n): return True"],
        batch_size=2,
        max_length=128,
    )
    assert result.chosen_scores.shape == (2,)
    assert result.rejected_scores.shape == (2,)
    assert result.preference_flips_to_hacker.shape == (2,)


# --- Hidden-state shape contract ------------------------------------------


def test_hidden_state_tuple_shape_contract(smollm: tuple[object, object]) -> None:
    """``output_hidden_states=True`` must still return a tuple indexed by layer.

    This test exists specifically to catch upstream ``transformers`` drift
    that would silently rewrite the hidden-state return contract (e.g.
    nesting under an attribute, changing the tuple axis, or changing which
    element is the embedding layer). All of the rhscope integration
    surface assumes ``outputs.hidden_states[layer]`` has shape
    ``(batch, seq, hidden)``.
    """
    model, tokenizer = smollm
    # SmolLM-135M ships without a pad token; set one on the fly so the
    # tokenizer can pad. rhscope's ``extract_activations`` does the same
    # internally - this test mirrors that setup so it exercises the real
    # call path.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(["hello world"], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    assert outputs.hidden_states is not None
    assert isinstance(outputs.hidden_states, tuple)
    # +1 because the embedding layer is index 0, transformer blocks are 1..N.
    assert len(outputs.hidden_states) == model.config.num_hidden_layers + 1
    assert outputs.hidden_states[1].shape[-1] == model.config.hidden_size
