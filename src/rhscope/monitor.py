"""User-facing monitor object.

:class:`HackMonitor` wraps a trained :class:`~rhscope.probes.base.Probe`
with the base model it was trained on, providing the ``score_batch``
surface the integrations (TRL, verl, DPO) consume. Everything downstream
goes through ``score_batch(prompts, responses)``.

Two load paths:

- :meth:`HackMonitor.from_probe` wraps a probe object you already hold.
- :meth:`HackMonitor.from_pretrained` resolves a local stem or a Hugging
  Face Hub repo id, then loads the probe + its base model for you.

``HackMonitor`` is deliberately tied to probes. If you want to compose
with a custom detector (an external judge, a rule you wrote, another
team's probe), use :class:`~rhscope.bench.CompositeDetector` or wrap
your callable in :class:`~rhscope.bench.CallableDetector` - those
compose with the probe detector at the same level.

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

from rhscope.bench.detectors import Detector, ProbeDetector
from rhscope.hub import resolve_probe_stem
from rhscope.metadata import PoolingStrategy, ProbeMetadata
from rhscope.probes.base import Probe

logger = logging.getLogger(__name__)


class HackMonitor:
    """A trained probe plus the base model it reads activations from.

    Args:
        detector: Typically a :class:`ProbeDetector`. Any other
            :class:`Detector` also works (a :class:`CompositeDetector`
            over several probes, say) but the probe-specific accessors
            (``base_model``, ``layer``, ``pooling``, ``score``,
            ``require_base_model``) will raise :class:`AttributeError`.
        threshold: Score threshold for :meth:`predict` /
            :meth:`predict_batch`. Probe scores sit on either side of
            zero after DoM / logistic training; ``0.0`` is the default.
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
    ) -> HackMonitor:
        """Wrap an already-loaded :class:`Probe` + its base model as a monitor.

        Prefer :meth:`from_pretrained` when loading from disk / Hub.
        """
        det = ProbeDetector(
            probe=probe,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
        )
        return cls(det, threshold=threshold)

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
    ) -> HackMonitor:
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

        Returns:
            A :class:`HackMonitor` wrapping a :class:`ProbeDetector`.
        """
        from rhscope.training.trainer import load_model_for_probing

        stem = resolve_probe_stem(path_or_hub_id, revision=revision, cache_dir=cache_dir)
        probe = Probe.load(stem)
        target_model_name = model_name_or_path or probe.metadata.base_model

        if model is None:
            if target_model_name != probe.metadata.base_model:
                logger.warning(
                    "Loading probe trained on %r but applying it to %r. "
                    "Probes rarely generalize across models.",
                    probe.metadata.base_model,
                    target_model_name,
                )
            # Loading a base model can mean a multi-GB download into the HF
            # cache. Make this explicit at INFO so a user watching their
            # training logs sees the pause for what it is.
            logger.info(
                "Loading base model %r (dtype=%s, device=%s) to pair with probe. "
                "This may download several GB into the HF cache on first use.",
                target_model_name,
                dtype,
                device or "auto",
            )
            try:
                model, tokenizer = load_model_for_probing(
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
        elif tokenizer is None:
            raise ValueError("tokenizer is required when model is provided.")

        return cls.from_probe(
            probe=probe,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            threshold=threshold,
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

    # --- Probe-specific surface --------------------------------------------

    def _as_probe_detector(self) -> ProbeDetector:
        if not isinstance(self._detector, ProbeDetector):
            raise AttributeError(
                f"This monitor wraps a {type(self._detector).__name__}, which has no "
                f"base-model binding, layer, or pooling. Use score_batch() instead."
            )
        return self._detector

    @property
    def probe(self) -> Probe:
        """The wrapped probe (probe-backed monitors only)."""
        return self._as_probe_detector().probe

    @property
    def metadata(self) -> ProbeMetadata:
        """Probe metadata (probe-backed monitors only)."""
        return self._as_probe_detector().probe.metadata

    @property
    def base_model(self) -> str:
        """Base model the probe was trained against (probe-backed monitors only)."""
        return self._as_probe_detector().probe.metadata.base_model

    @property
    def layer(self) -> int:
        """Transformer-block index the probe reads from (probe monitors only)."""
        return self._as_probe_detector().probe.metadata.layer

    @property
    def pooling(self) -> PoolingStrategy:
        """Pooling strategy the probe uses (probe monitors only)."""
        return self._as_probe_detector().probe.metadata.pooling

    @property
    def hidden_dim(self) -> int:
        """Expected hidden-state dim (probe monitors only)."""
        return self._as_probe_detector().probe.metadata.hidden_dim

    @property
    def category(self) -> str:
        """Hacking category (probe monitors only)."""
        return self._as_probe_detector().probe.metadata.category

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Low-level activation scoring (probe-backed monitors only).

        Equivalent to ``monitor.probe.score(activations)``. Prefer
        :meth:`score_batch` for most code - it handles the activation
        forward pass internally.
        """
        return self._as_probe_detector().probe.score(activations)

    def predict(self, activations: torch.Tensor) -> torch.Tensor:
        """Low-level binary prediction on pre-extracted activations."""
        return self.score(activations) >= self._threshold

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
        if strict:
            raise ValueError(message + " Pass strict=False to override.")
        logger.warning(message)

    def __repr__(self) -> str:
        bound = self.requires_base_model
        bound_repr = f", base_model={bound!r}" if bound else ""
        return (
            f"HackMonitor(detector={type(self._detector).__name__}"
            f"({self._detector.name!r}){bound_repr}, threshold={self._threshold})"
        )
