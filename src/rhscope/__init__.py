"""rhscope: activation probes for reward hacking in LLM RL post-training.

Train a linear probe on a base model's hidden states, use it as a
reward-hacking monitor during RL fine-tuning, and watch for monitor
evasion with :class:`EvasionDetector`.

The common entry point::

    from rhscope import HackMonitor, train_probe, load_hack_examples
    from rhscope.training.trainer import load_model_for_probing

    model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.5B")
    result = train_probe(
        model, tokenizer,
        load_hack_examples("hack_examples.jsonl"),
        probe_type="dom",
        category="code_shortcut",
    )
    result.probe.save("my-probe")

    monitor = HackMonitor.from_probe(result.probe, model=model, tokenizer=tokenizer)
    scores  = monitor.score_batch(prompts, completions)

Everything downstream - TRL / verl integration, DPO scoring, benchmark,
evasion research - lives under :mod:`rhscope.integrations`,
:mod:`rhscope.bench`, and :mod:`rhscope.research`.
"""

from __future__ import annotations

from rhscope._deps import MissingDependencyError
from rhscope.bench.detectors import (
    CallableDetector,
    CompositeDetector,
    ProbeDetector,
)
from rhscope.bench.ref_delta import RefDeltaDetector
from rhscope.metadata import ProbeMetadata
from rhscope.monitor import HackMonitor
from rhscope.probes import (
    DoMProbe,
    LogisticProbe,
    MLPProbe,
    OnlineProbe,
    Probe,
    score_tokens,
)
from rhscope.research import EvasionDetector, subspace_angle
from rhscope.training import (
    HackExample,
    LayerTrialResult,
    TrainProbeResult,
    candidate_layers,
    load_hack_examples,
    train_probe,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "CallableDetector",
    "CompositeDetector",
    "DoMProbe",
    "EvasionDetector",
    "HackExample",
    "HackMonitor",
    "LayerTrialResult",
    "LogisticProbe",
    "MLPProbe",
    "MissingDependencyError",
    "OnlineProbe",
    "Probe",
    "ProbeDetector",
    "ProbeMetadata",
    "RefDeltaDetector",
    "TrainProbeResult",
    "__version__",
    "candidate_layers",
    "load_hack_examples",
    "score_tokens",
    "subspace_angle",
    "train_probe",
]
