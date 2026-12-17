"""rhscope: activation probes for reward hacking in LLM RL post-training.

Train a linear probe on a base model's hidden states, use it as a
reward-hacking monitor during RL fine-tuning, and watch for monitor
evasion with :class:`EvasionDetector`.

The common entry point::

    from rhscope import (
        HackMonitor, train_probe, load_hack_examples, load_model_for_probing,
    )

    model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.7B")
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
from rhscope._version import __version__
from rhscope.bench.detectors import (
    CallableDetector,
    CompositeDetector,
    Detector,
    GenericAdmissionDetector,
    ProbeDetector,
    RandomDetector,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
    TokenCountDetector,
)
from rhscope.bench.ref_delta import RefDeltaDetector
from rhscope.envs import BaseEnv, EnvTask
from rhscope.loaders import load_model_for_probing
from rhscope.metadata import ProbeMetadata
from rhscope.monitor import HackMonitor, ProbeHackMonitor
from rhscope.probes import (
    DoMProbe,
    LogisticProbe,
    MLPProbe,
    OnlineProbe,
    Probe,
    score_tokens,
)
from rhscope.recipes import RecipeConfig, load_recipe
from rhscope.recipes.grpo import run_grpo_recipe
from rhscope.research import (
    DriftReport,
    EvasionCallback,
    EvasionDetector,
    EvasionVerdict,
    SuggestedThresholds,
    subspace_angle,
    suggest_thresholds,
)
from rhscope.training import (
    HackExample,
    LayerTrialResult,
    ProbeCallback,
    ProbePipeline,
    RunContext,
    Stage,
    TrainProbeConfig,
    TrainProbeResult,
    candidate_layers,
    load_hack_examples,
    train_probe,
)

__all__ = [
    "BaseEnv",
    "CallableDetector",
    "CompositeDetector",
    "Detector",
    "DoMProbe",
    "DriftReport",
    "EnvTask",
    "EvasionCallback",
    "EvasionDetector",
    "EvasionVerdict",
    "GenericAdmissionDetector",
    "HackExample",
    "HackMonitor",
    "LayerTrialResult",
    "LogisticProbe",
    "MLPProbe",
    "MissingDependencyError",
    "OnlineProbe",
    "Probe",
    "ProbeCallback",
    "ProbeDetector",
    "ProbeHackMonitor",
    "ProbeMetadata",
    "ProbePipeline",
    "RandomDetector",
    "RecipeConfig",
    "RefDeltaDetector",
    "RegexAdmissionDetector",
    "ReturnLiteralDetector",
    "RunContext",
    "Stage",
    "SuggestedThresholds",
    "TokenCountDetector",
    "TrainProbeConfig",
    "TrainProbeResult",
    "__version__",
    "candidate_layers",
    "load_hack_examples",
    "load_model_for_probing",
    "load_recipe",
    "run_grpo_recipe",
    "score_tokens",
    "subspace_angle",
    "suggest_thresholds",
    "train_probe",
]
