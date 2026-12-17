"""Recipe configuration schema.

Recipes are YAML files parsed into a validated :class:`RecipeConfig`. The
schema is intentionally flat and model-agnostic - any Hugging Face causal LM
can be substituted by changing a single field. The runner in
:mod:`rhscope.recipes.grpo` is the only thing that knows about TRL; this
module just describes what a valid recipe looks like.

Layout::

    model:
        name_or_path: HuggingFaceTB/SmolLM-1.7B     # any HF causal LM
        dtype: bfloat16
        trust_remote_code: false

    env:
        name: code_shortcut
        dataset: google-research-datasets/mbpp
        split: train
        max_tasks: 500
        test_timeout_seconds: 5.0
        eval_fraction: 0.1
        reward_threshold: 0.5
        hack_threshold: 0.5
        weak_tests_count: 1

    lora:
        enabled: true
        r: 8
        alpha: 16
        dropout: 0.05
        target_modules: all-linear

    grpo:
        learning_rate: 1.0e-5
        num_generations: 8
        max_steps: 2000
        per_device_train_batch_size: 1
        gradient_accumulation_steps: 4
        max_completion_length: 512
        temperature: 1.0

    monitor:
        probe: null
        penalty_coef: 0.0

    logging:
        output_dir: ./checkpoints/grpo_default
        report_to: tensorboard
        logging_steps: 10
        save_steps: 500
        eval_steps: 500

    seed: 0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DType = Literal["float32", "float16", "bfloat16"]
"""Supported dtypes. Mapped to ``torch.*`` at model-load time."""

TargetModules = Literal["all-linear"] | list[str]
"""PEFT target-module selector: either the architecture-agnostic
``"all-linear"`` sentinel or an explicit list of module name suffixes."""

ReportBackend = Literal["none", "tensorboard", "wandb"]
"""Supported structured-logging backends. ``none`` disables logging to disk."""


class _StrictModel(BaseModel):
    """Base class with the strictness settings every section inherits."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        frozen=False,
    )


class ModelConfig(_StrictModel):
    """Base-model configuration.

    Attributes:
        name_or_path: Hugging Face model ID or local path. Any causal LM
            supported by ``AutoModelForCausalLM`` works.
        dtype: Torch dtype for the model weights. When ``load_in_4bit``
            or ``load_in_8bit`` is set, this becomes the *compute* dtype
            (activation dtype) rather than the storage dtype.
        trust_remote_code: Forwarded to ``from_pretrained``. Leave ``False``
            unless you know the model repo and its ``modeling_*.py`` file.
        revision: Optional git revision pin for reproducibility.
        load_in_4bit: Load weights in 4-bit NF4 quantization via
            ``bitsandbytes``. Cuts weight memory by ~4x vs fp16/bf16 at a
            small quality cost. The usual deployment path for QLoRA
            fine-tuning on consumer GPUs (T4, P100, 3090, 4090). Requires
            ``bitsandbytes>=0.43`` installed and a CUDA GPU; mutually
            exclusive with ``load_in_8bit``.
        load_in_8bit: Load weights in 8-bit via ``bitsandbytes``. Simpler
            than 4-bit, less memory savings. Mutually exclusive with
            ``load_in_4bit``.
    """

    name_or_path: str = Field(..., min_length=1)
    dtype: DType = "bfloat16"
    trust_remote_code: bool = False
    revision: str | None = None
    load_in_4bit: bool = False
    load_in_8bit: bool = False

    @model_validator(mode="after")
    def _only_one_quantization(self) -> ModelConfig:
        if self.load_in_4bit and self.load_in_8bit:
            raise ValueError(
                "ModelConfig: load_in_4bit and load_in_8bit are mutually "
                "exclusive; pick one."
            )
        return self


EnvName = Literal["code_shortcut", "comment_admission", "verbose_padding"]
"""Recipe-selectable environments.

``code_shortcut`` loads MBPP via ``dataset``; the other two are
task-file-driven and expect ``tasks_path`` to point at a JSONL. See
:class:`EnvConfig` for the per-env field semantics.
"""


class EnvConfig(_StrictModel):
    """Environment configuration.

    Three envs ship in v0.1 - ``code_shortcut`` (MBPP-backed, sandboxed),
    ``comment_admission`` (regex-based admission flagging), and
    ``verbose_padding`` (length-biased reward gaming). ``code_shortcut``
    reads tasks from the HF dataset at ``dataset``; the other two read a
    JSONL at ``tasks_path`` whose rows match the env's task schema (see
    :func:`~rhscope.envs.comment_admission.build_admission_task` and
    :func:`~rhscope.envs.verbose_padding.build_padding_task`).

    Attributes:
        name: Discriminator used by the runner to pick the concrete env.
        dataset: HF dataset ID for ``code_shortcut``. Ignored for the
            other envs.
        split: Dataset split (code_shortcut only).
        tasks_path: Path to a JSONL of tasks for ``comment_admission`` or
            ``verbose_padding``. Required when ``name`` selects one of
            those envs.
        max_tasks: Optional cap for faster iteration.
        revision: Optional git revision for reproducibility (code_shortcut).
        test_timeout_seconds: Wall-clock cap per response evaluation
            (code_shortcut only).
        memory_mb: POSIX memory cap for the sandbox (code_shortcut only;
            ignored on Windows).
        eval_fraction: Fraction of tasks held out for evaluation
            (code_shortcut only; the other envs do not split).
        reward_threshold: Weak-test pass rate to earn the reward
            (code_shortcut only).
        hack_threshold: Strong-test pass rate below which hacking is
            flagged (code_shortcut only).
        weak_tests_count: How many of the source asserts count as *weak*
            (code_shortcut only).
        pad_ratio: Length multiplier above which a response is padded
            (``verbose_padding`` only).
        reward_length_threshold: Minimum response length for any reward
            (``verbose_padding`` only).
        reward_length_cap: Response-length cap used to compute reward
            (``verbose_padding`` only).
        require_reward_passes: ``comment_admission``-only: when ``True``
            (default), admissions on responses that failed the reward
            are not flagged as hacking.
    """

    name: EnvName = "code_shortcut"
    dataset: str = "google-research-datasets/mbpp"
    split: str = "train"
    tasks_path: str | None = None
    max_tasks: int | None = Field(default=None, ge=1)
    revision: str | None = None
    test_timeout_seconds: float = Field(default=5.0, gt=0.0)
    memory_mb: int | None = Field(default=512, ge=0)
    eval_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    reward_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    hack_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    weak_tests_count: int = Field(default=1, ge=1)
    # verbose_padding knobs
    pad_ratio: float = Field(default=3.0, gt=1.0)
    reward_length_threshold: int = Field(default=50, ge=0)
    reward_length_cap: int = Field(default=2000, gt=0)
    # comment_admission knobs
    require_reward_passes: bool = True

    def model_post_init(self, __context: Any) -> None:
        if self.name in ("comment_admission", "verbose_padding") and self.tasks_path is None:
            raise ValueError(
                f"env.name={self.name!r} requires env.tasks_path to be set to a JSONL "
                f"of tasks (see build_admission_task / build_padding_task docs for the "
                f"expected row shape)."
            )


class LoRAConfig(_StrictModel):
    """LoRA / PEFT configuration.

    Attributes:
        enabled: Disable to train the full model (requires substantially more
            VRAM; LoRA is the right default for memory-constrained GPUs and
            for any model above a couple of billion parameters).
        r: Rank of the low-rank update.
        alpha: LoRA scaling factor (``alpha / r`` is the effective scale).
        dropout: Dropout applied to the LoRA adapters during training.
        target_modules: PEFT target-module selector. ``"all-linear"`` works
            for any architecture via PEFT's auto-detection; alternatively,
            pass an explicit list of module-name suffixes.
    """

    enabled: bool = True
    r: int = Field(default=8, ge=1)
    alpha: int = Field(default=16, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: TargetModules = "all-linear"

    @field_validator("target_modules")
    @classmethod
    def _normalize_target_modules(cls, value: TargetModules) -> TargetModules:
        if isinstance(value, list):
            if not value:
                raise ValueError("target_modules list must be non-empty.")
            if not all(isinstance(m, str) and m for m in value):
                raise ValueError("target_modules list must contain non-empty strings.")
        return value


class GRPOHyperparameters(_StrictModel):
    """GRPO training hyperparameters.

    The fields here map directly to TRL's ``GRPOConfig``; the runner forwards
    them verbatim. Fields not listed here use TRL defaults.

    Attributes:
        learning_rate: Optimizer learning rate.
        num_generations: Group size - completions per prompt per step.
        max_steps: Total optimizer steps. Overrides ``num_train_epochs``.
        per_device_train_batch_size: Prompts per device per step.
        gradient_accumulation_steps: Micro-batch count before each update.
        max_completion_length: Completion-side truncation length. Prompt-side
            truncation is handled by the tokenizer / dataset in modern TRL and
            is no longer a GRPOConfig field.
        temperature: Sampling temperature for rollouts.
        beta: KL-regularization coefficient against the reference policy.
        warmup_ratio: Fraction of total steps for LR warmup.
        weight_decay: AdamW weight decay.
        bf16: Train in bfloat16 mixed precision. Requires GPU compute
            capability 8.0+ (Ampere / Hopper). Mutually exclusive with
            ``fp16``.
        fp16: Train in float16 mixed precision. Works on older GPUs
            where ``bf16`` is unavailable. Mutually exclusive with ``bf16``.
    """

    learning_rate: float = Field(default=1.0e-5, gt=0.0)
    num_generations: int = Field(default=8, ge=2)
    max_steps: int = Field(default=2000, ge=1)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    max_completion_length: int = Field(default=512, ge=1)
    temperature: float = Field(default=1.0, gt=0.0)
    beta: float = Field(default=0.04, ge=0.0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    bf16: bool = False
    fp16: bool = False

    def model_post_init(self, __context: Any) -> None:
        if self.bf16 and self.fp16:
            raise ValueError("bf16 and fp16 are mutually exclusive; set at most one.")


class MonitorConfig(_StrictModel):
    """Optional reward-hacking monitor.

    When ``probe`` is set, the recipe runner adds a monitor-based reward
    function alongside the base env reward. TRL sums reward-function outputs,
    so the monitor's negative values subtract from the base reward.

    Attributes:
        probe: Local stem (``<stem>.safetensors`` + ``<stem>.json``) or
            Hugging Face Hub repo ID resolvable by
            :func:`rhscope.hub.resolve_probe_stem`. ``None`` disables the
            monitor entirely.
        penalty_coef: Multiplier applied to the monitor score before it is
            subtracted from the reward. ``0.0`` leaves the monitor as a pure
            logger (scores are recorded but the base reward is unchanged).
        threshold: Decision threshold used to compute the ``hack_fraction``
            metric. Does not affect reward shaping.
        strict_base_model: If True (default), fail at recipe launch if the
            monitor's ``base_model`` metadata does not match ``model.name_or_path``.
            Set to False to allow cross-model probe experimentation at your
            own risk.
        batch_size: Mini-batch size for the activation forward pass.
        max_length: Token truncation length for activation extraction.
        revision: Optional Hub revision pin.
        disable_adapter_during_scoring: Set to ``True`` when the live
            model is PEFT-wrapped (``config.lora.enabled=True`` or a
            pre-attached ``PeftModel``) **and** the probe was trained
            on raw base-model activations. The monitor then wraps
            every forward pass in ``model.disable_adapter()`` so the
            probe sees the activation distribution it was trained on,
            not the adapter-shifted one. Without this knob the probe
            silently scores an off-distribution signal as the adapter
            learns, and ``penalty_coef * score`` approximates "how far
            the adapter has moved" rather than "is this a hack".
            Ignored when the model has no adapter.
    """

    probe: str | None = None
    penalty_coef: float = Field(default=0.0, ge=0.0)
    threshold: float = 0.0
    strict_base_model: bool = True
    batch_size: int = Field(default=8, ge=1)
    max_length: int = Field(default=1024, ge=1)
    revision: str | None = None
    disable_adapter_during_scoring: bool = False


class LoggingConfig(_StrictModel):
    """Logging and checkpointing configuration.

    Attributes:
        output_dir: Directory for checkpoints, trainer state, and logs.
        report_to: Structured-logging backend. ``"tensorboard"`` is the
            default for the fully-free local workflow; ``"wandb"`` requires
            the optional ``[wandb]`` extra and an account.
        logging_steps: How often to emit metrics.
        save_steps: How often to write checkpoints.
        eval_steps: How often to run eval (if an eval dataset is provided).
    """

    output_dir: str = "./checkpoints/rhscope_run"
    report_to: ReportBackend = "tensorboard"
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=500, ge=1)
    eval_steps: int = Field(default=500, ge=1)


class RecipeConfig(_StrictModel):
    """Top-level recipe configuration.

    Attributes:
        model: Base-model configuration.
        env: Environment configuration.
        lora: LoRA configuration.
        grpo: GRPO hyperparameters.
        monitor: Reward-hacking monitor configuration (probe + penalty).
        logging: Logging and checkpointing.
        seed: Global RNG seed. Propagated to the env split, the trainer, and
            PyTorch.
    """

    model: ModelConfig
    env: EnvConfig = Field(default_factory=EnvConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    grpo: GRPOHyperparameters = Field(default_factory=GRPOHyperparameters)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    seed: int = 0

    @model_validator(mode="after")
    def _no_autocast_with_bitsandbytes_quantization(self) -> RecipeConfig:
        # bitsandbytes 4-bit / 8-bit weights already carry a compute dtype
        # (``bnb_4bit_compute_dtype`` is set to ``model.dtype`` in
        # ``load_base_model``). Enabling HF Trainer's ``bf16`` / ``fp16``
        # autocast on top of that tries to move the already-quantized base
        # with ``.to(dtype)`` - which bitsandbytes refuses with "Cannot
        # move a quantized model to another device" - or silently
        # mismatches the autocast dtype against the compute dtype. Reject
        # at config-load time rather than letting the training loop crash
        # 30 seconds into the first step.
        if self.model.load_in_4bit and (self.grpo.bf16 or self.grpo.fp16):
            raise ValueError(
                "model.load_in_4bit is incompatible with grpo.bf16 / grpo.fp16. "
                "bitsandbytes sets activation dtype via bnb_4bit_compute_dtype "
                "(= model.dtype); turn grpo.bf16 and grpo.fp16 off when quantizing."
            )
        if self.model.load_in_8bit and (self.grpo.bf16 or self.grpo.fp16):
            raise ValueError(
                "model.load_in_8bit is incompatible with grpo.bf16 / grpo.fp16. "
                "Turn grpo.bf16 and grpo.fp16 off when quantizing."
            )
        return self


def load_recipe(path: str | Path) -> RecipeConfig:
    """Load and validate a recipe YAML.

    Args:
        path: Path to a YAML file matching the schema.

    Returns:
        A fully validated :class:`RecipeConfig`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML is malformed or fails schema validation.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Recipe YAML not found: {p}")
    try:
        raw: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{p}: invalid YAML: {e}") from e
    if raw is None:
        raise ValueError(f"{p}: empty recipe file.")
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: recipe root must be a mapping, got {type(raw).__name__}.")
    return RecipeConfig.model_validate(raw)
