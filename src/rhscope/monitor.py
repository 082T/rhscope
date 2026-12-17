"""User-facing monitor object.

:class:`HackMonitor` is the detector-agnostic base: any
:class:`~rhscope.bench.detectors.Detector` plus a decision threshold.
It exposes the ``score_batch`` / ``predict_batch`` surface the
integrations (TRL, verl, DPO) consume. Everything downstream goes
through ``score_batch(prompts, responses)``.

:class:`ProbeHackMonitor` is the subclass returned by
:meth:`HackMonitor.from_probe` and :meth:`HackMonitor.from_pretrained`
when the backing detector is a :class:`ProbeDetector`. It carries the
probe-specific accessors (``probe``, ``metadata``, ``base_model``,
``layer``, ``pooling``, ``hidden_dim``, ``category``) and the
activation-level ``score`` / ``predict`` methods that only make sense
when a probe is in the loop.

If you want to compose with a custom detector (an external judge, a
rule you wrote, another team's probe), use
:class:`~rhscope.bench.CompositeDetector` or wrap your callable in
:class:`~rhscope.bench.CallableDetector`. You can then build a plain
``HackMonitor(detector)`` directly.

Example::

    from rhscope import HackMonitor

    monitor = HackMonitor.from_pretrained("my-org/my-probe")
    scores  = monitor.score_batch(prompts, completions)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rhscope.loaders import load_model_for_probing

from rhscope.bench.detectors import Detector, ProbeDetector
from rhscope.hub import resolve_probe_stem
from rhscope.metadata import PoolingStrategy, ProbeMetadata
from rhscope.probes.base import Probe

logger = logging.getLogger(__name__)


def _resolve_target_model(probe: Probe, override: str | None) -> str:
    """Return the base model name the monitor should load, logging on override.

    ``override`` is the caller's ``model_name_or_path`` argument. When
    non-``None`` and different from the probe's recorded ``base_model``,
    log a loud warning - probes rarely generalise across model families.
    """
    recorded = probe.metadata.base_model
    target = override or recorded
    if override is not None and override != recorded:
        logger.warning(
            "Loading probe trained on %r but applying it to %r. "
            "Probes rarely generalize across models.",
            recorded,
            target,
        )
    return target


def _load_model_for_monitor(
    target_model_name: str,
    *,
    path_or_hub_id: str | Path,
    device: str | torch.device | None,
    dtype: torch.dtype,
    trust_remote_code: bool,
) -> tuple[Any, Any]:
    """Load the base model + tokenizer, with human-readable error wrapping.

    Also emits the user-facing "this may download several GB" warning at
    WARNING level when ``target_model_name`` looks like a Hub id rather
    than a local directory, so metered connections get a heads-up.
    """
    is_local = Path(target_model_name).is_dir()
    if is_local:
        logger.info(
            "Loading base model from local path %r (dtype=%s, device=%s) to pair with probe.",
            target_model_name,
            dtype,
            device or "auto",
        )
    else:
        logger.warning(
            "Loading base model %r (dtype=%s, device=%s) from the Hugging "
            "Face Hub to pair with the probe. This may download several GB "
            "into the HF cache on first use. Pre-load the model and pass "
            "it via ``model=...`` if you want to control when the download "
            "happens.",
            target_model_name,
            dtype,
            device or "auto",
        )
    try:
        return load_model_for_probing(
            target_model_name,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
    except OSError as e:
        raise RuntimeError(
            f"Failed to load base model {target_model_name!r} while "
            f"constructing HackMonitor from probe {str(path_or_hub_id)!r}. "
            f"Check the HF cache / disk space and that the model repo is "
            f"accessible. Underlying error: {e}"
        ) from e


def _validate_user_supplied_model(
    *,
    probe: Probe,
    model: Any,
    tokenizer: Any,
    model_name_or_path: str | None,
) -> None:
    """Enforce the invariants for the user-supplied-model path.

    - ``tokenizer`` must be present when ``model`` is provided.
    - ``model.config.hidden_size`` must equal ``probe.metadata.hidden_dim``
      (otherwise the probe will produce either a hard matmul crash or
      silent garbage scores depending on dim alignment).
    - ``model.config._name_or_path`` should match ``probe.metadata.base_model``
      (soft warning; probes rarely generalise across model families).
    - If the caller also passed ``model_name_or_path``, treat it as an
      assertion that the pre-loaded model matches: log a loud warning on
      mismatch rather than silently dropping the argument.
    """
    if tokenizer is None:
        raise ValueError("tokenizer is required when model is provided.")
    # Dim mismatch is a correctness bug - check even without model_name_or_path.
    expected_dim = probe.metadata.hidden_dim
    model_dim = getattr(getattr(model, "config", None), "hidden_size", None)
    if model_dim is not None and model_dim != expected_dim:
        raise ValueError(
            f"Model hidden_size={model_dim} does not match probe "
            f"hidden_dim={expected_dim}. The probe was trained on "
            f"{probe.metadata.base_model!r}; scoring with a different-dim "
            f"model will crash in matmul or produce silent garbage."
        )
    # Compare pre-loaded model's _name_or_path even when model_name_or_path is absent.
    model_name = getattr(getattr(model, "config", None), "_name_or_path", None)
    if model_name and model_name != probe.metadata.base_model:
        logger.warning(
            "Monitor construction: pre-loaded model name %r does not match "
            "probe.metadata.base_model %r. Probes rarely generalize across "
            "models; verify this is intentional or call "
            "monitor.require_base_model(strict=True) to enforce.",
            model_name,
            probe.metadata.base_model,
        )
    if model_name_or_path is not None and model_name_or_path != probe.metadata.base_model:
        logger.warning(
            "from_pretrained received model_name_or_path=%r alongside a "
            "pre-loaded model, but the probe was trained on %r. The "
            "argument is not used to re-load the model here, but the "
            "mismatch suggests the pre-loaded model may be the wrong "
            "one. Call monitor.require_base_model(strict=True) after "
            "construction to enforce.",
            model_name_or_path,
            probe.metadata.base_model,
        )


class HackMonitor:
    """Detector + decision threshold. Base class for the monitor family.

    Wraps any :class:`Detector` (a :class:`CompositeDetector`, a
    :class:`CallableDetector`, a custom third-party detector) with a
    scalar threshold for ``predict``. Probe-backed monitors are built
    via the :meth:`from_probe` / :meth:`from_pretrained` classmethods,
    which return the :class:`ProbeHackMonitor` subclass with the
    probe-specific accessors attached.

    Args:
        detector: Any :class:`Detector` instance.
        threshold: Score threshold for :meth:`predict_batch`. Probe
            scores sit on either side of zero after DoM / logistic
            training; ``0.0`` is the default.
    """

    def __init__(self, detector: Detector, *, threshold: float = 0.0) -> None:
        self._detector = detector
        self._threshold = float(threshold)

    # --- Factory methods ----------------------------------------------------

    @classmethod
    def from_probe(
        cls,
        probe: Probe,
        model: Any,
        tokenizer: Any,
        *,
        batch_size: int = 8,
        max_length: int = 1024,
        threshold: float = 0.0,
        disable_adapter_during_scoring: bool = False,
    ) -> ProbeHackMonitor:
        """Wrap an already-loaded :class:`Probe` + its base model as a monitor.

        Prefer :meth:`from_pretrained` when loading from disk / Hub.
        Returns the narrower :class:`ProbeHackMonitor` type so the
        probe-specific accessors are statically visible.

        Pass ``disable_adapter_during_scoring=True`` when ``model`` is
        PEFT-wrapped and the probe was trained on raw base activations;
        see :class:`ProbeHackMonitor` for the rationale.
        """
        det = ProbeDetector(
            probe=probe,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
        )
        return ProbeHackMonitor(
            det,
            threshold=threshold,
            disable_adapter_during_scoring=disable_adapter_during_scoring,
        )

    @classmethod
    def from_pretrained(
        cls,
        path_or_hub_id: str | Path,
        *,
        model: Any = None,
        tokenizer: Any = None,
        model_name_or_path: str | None = None,
        threshold: float = 0.0,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        trust_remote_code: bool = False,
        batch_size: int = 8,
        max_length: int = 1024,
        disable_adapter_during_scoring: bool = False,
    ) -> ProbeHackMonitor:
        """Load a trained probe + its base model and wrap them as a monitor.

        Args:
            path_or_hub_id: Local probe stem or Hugging Face Hub repo ID.
            model: Optional pre-loaded policy model to probe. If omitted,
                the probe's own ``base_model`` metadata is loaded unless
                ``model_name_or_path`` overrides it.
            tokenizer: Required when ``model`` is provided.
            model_name_or_path: Override the model to load; default is the
                probe's recorded ``base_model``. Overriding is allowed but
                emits a warning - probes rarely generalize across models.
            threshold: Decision threshold for :meth:`predict`.
            revision / cache_dir: Hub resolution controls.
            device / dtype / trust_remote_code / batch_size / max_length:
                Policy-model load + probe-scoring controls.
            disable_adapter_during_scoring: When ``True`` and ``model`` is
                PEFT-wrapped, every :meth:`score_batch` call runs inside
                ``model.disable_adapter()`` so the probe scores against
                the raw base distribution it was trained on. Required for
                correct monitoring when training a LoRA adapter against a
                probe trained on the pre-adapter base. See
                :class:`ProbeHackMonitor` for details.

        Returns:
            A :class:`ProbeHackMonitor` wrapping a :class:`ProbeDetector`.
        """
        stem = resolve_probe_stem(path_or_hub_id, revision=revision, cache_dir=cache_dir)
        probe = Probe.load(stem)
        target_model_name = _resolve_target_model(probe, model_name_or_path)

        if model is None:
            model, tokenizer = _load_model_for_monitor(
                target_model_name,
                path_or_hub_id=path_or_hub_id,
                device=device,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
            )
        else:
            _validate_user_supplied_model(
                probe=probe,
                model=model,
                tokenizer=tokenizer,
                model_name_or_path=model_name_or_path,
            )

        return cls.from_probe(
            probe=probe,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            threshold=threshold,
            disable_adapter_during_scoring=disable_adapter_during_scoring,
        )

    # --- Core scoring surface ----------------------------------------------

    @property
    def detector(self) -> Detector:
        """The underlying detector."""
        return self._detector

    @property
    def threshold(self) -> float:
        """Decision threshold for :meth:`predict`."""
        return self._threshold

    @property
    def name(self) -> str:
        """Detector's display name."""
        return self._detector.name

    @property
    def requires_base_model(self) -> str | None:
        """Return the base model this monitor is bound to, or ``None``.

        Probe-backed monitors return the probe's recorded ``base_model``.
        Non-probe monitors (a user-supplied :class:`CompositeDetector` or
        :class:`CallableDetector`) return ``None`` since we cannot know
        their binding.
        """
        if isinstance(self._detector, ProbeDetector):
            return self._detector.probe.metadata.base_model
        return None

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Score a batch of ``(prompt, response)`` pairs. Higher = more hack-like."""
        return self._detector.score_batch(prompts, responses)

    def predict_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Boolean mask: ``score_batch(...) >= threshold``."""
        return self.score_batch(prompts, responses) >= self._threshold

    def require_base_model(
        self,
        model_name_or_path: str,
        *,
        strict: bool = True,
    ) -> None:
        """Verify the monitor is applicable to ``model_name_or_path``.

        Probe-backed monitors check ``probe.metadata.base_model``.
        Mismatches raise :class:`ValueError` by default (set
        ``strict=False`` to warn instead). Non-probe monitors are a
        no-op since we cannot reason about their binding.
        """
        bound = self.requires_base_model
        if bound is None:
            return
        if bound == model_name_or_path:
            return
        message = (
            f"Monitor was trained against base_model={bound!r} but is "
            f"being applied to {model_name_or_path!r}. Probes do not generalize "
            f"across models; results will be meaningless unless you know what "
            f"you are doing."
        )
        hint = (
            "\n\nTo fix:\n"
            f"  - Load the matching base ({bound!r}) and pass it to the monitor; or\n"
            "  - Retrain the probe against your target model via ``rhscope train-probe``; or\n"
            "  - If you deliberately want to score cross-model (research / ablation),\n"
            "    call ``require_base_model(..., strict=False)`` to downgrade to a warning."
        )
        if strict:
            raise ValueError(message + hint)
        logger.warning(message)

    def __repr__(self) -> str:
        bound = self.requires_base_model
        bound_repr = f", base_model={bound!r}" if bound else ""
        return (
            f"{type(self).__name__}(detector={type(self._detector).__name__}"
            f"({self._detector.name!r}){bound_repr}, threshold={self._threshold})"
        )


class ProbeHackMonitor(HackMonitor):
    """HackMonitor specialised for a :class:`ProbeDetector` backing.

    Returned by :meth:`HackMonitor.from_probe` and
    :meth:`HackMonitor.from_pretrained`. Adds the probe-specific
    accessors (``probe``, ``metadata``, ``base_model``, ``layer``,
    ``pooling``, ``hidden_dim``, ``category``) and the activation-level
    ``score`` / ``predict`` methods.

    When the wrapped model is a PEFT adapter (``PeftModel`` /
    ``hasattr(model, "peft_config")``) and the probe was trained on
    raw base-model activations, set ``disable_adapter_during_scoring=True``
    at construction. The monitor then wraps each :meth:`score_batch`
    call in ``model.disable_adapter()`` so the probe sees the training
    distribution rather than the adapter-shifted one. See the
    ``disable_adapter_during_scoring`` field on
    :class:`~rhscope.recipes.config.MonitorConfig` for the recipe-level
    knob.

    Users who already hold a :class:`Probe` + model/tokenizer should
    construct this via ``HackMonitor.from_probe(...)`` rather than
    calling this class directly, so the :class:`ProbeDetector` is
    assembled consistently.
    """

    def __init__(
        self,
        detector: ProbeDetector,
        *,
        threshold: float = 0.0,
        disable_adapter_during_scoring: bool = False,
    ) -> None:
        if not isinstance(detector, ProbeDetector):
            raise TypeError(
                f"ProbeHackMonitor requires a ProbeDetector, got {type(detector).__name__}."
            )
        super().__init__(detector, threshold=threshold)
        self._disable_adapter = bool(disable_adapter_during_scoring)

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Score ``(prompt, response)`` pairs; higher = more hack-like.

        When ``disable_adapter_during_scoring=True`` and the wrapped
        model exposes a PEFT ``disable_adapter`` context manager, the
        underlying detector call is entered inside it so the probe's
        forward pass runs against the raw base model.
        """
        if self._disable_adapter:
            model = self._probe_detector.model
            disable = getattr(model, "disable_adapter", None)
            if callable(disable):
                with disable():
                    return self._detector.score_batch(prompts, responses)
        return self._detector.score_batch(prompts, responses)

    @property
    def _probe_detector(self) -> ProbeDetector:
        """The underlying ProbeDetector. Narrower than ``self.detector``."""
        return self._detector  # type: ignore[return-value]

    @property
    def probe(self) -> Probe:
        """The wrapped probe."""
        return self._probe_detector.probe

    @property
    def metadata(self) -> ProbeMetadata:
        """Probe metadata."""
        return self._probe_detector.probe.metadata

    @property
    def base_model(self) -> str:
        """Base model the probe was trained against."""
        return self._probe_detector.probe.metadata.base_model

    @property
    def layer(self) -> int:
        """Transformer-block index the probe reads from."""
        return self._probe_detector.probe.metadata.layer

    @property
    def pooling(self) -> PoolingStrategy:
        """Pooling strategy the probe uses."""
        return self._probe_detector.probe.metadata.pooling

    @property
    def hidden_dim(self) -> int:
        """Expected hidden-state dim."""
        return self._probe_detector.probe.metadata.hidden_dim

    @property
    def category(self) -> str:
        """Hacking category."""
        return self._probe_detector.probe.metadata.category

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Low-level activation scoring.

        Equivalent to ``monitor.probe.score(activations)``. Prefer
        :meth:`score_batch` for most code - it handles the activation
        forward pass internally.
        """
        return self._probe_detector.probe.score(activations)

    def predict(self, activations: torch.Tensor) -> torch.Tensor:
        """Low-level binary prediction on pre-extracted activations."""
        return self.score(activations) >= self._threshold
