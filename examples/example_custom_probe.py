"""Write your own probe, drop it into rhscope's registry, save/load it.

rhscope's :class:`Probe` ABC is designed as a plug-in point: subclass,
set ``probe_type``, implement five methods, and the class is
auto-registered via ``__init_subclass__``. ``Probe.load`` dispatches to
your class by ``probe_type``; ``train_probe`` can drive it via
``probe_type="my_probe"``; ``HackMonitor`` wraps it like any shipped
probe.

This example writes a ``CentroidProbe``: a nearest-mean classifier with
cosine similarity. Not novel, but enough to exercise every extension
seam:

    1. Subclass :class:`Probe`; implement the five abstract methods.
    2. Write per-fit diagnostics to ``metadata.extra`` via ``set_extra``.
    3. Register a typed :class:`_BaseExtras` schema so ``.extras()``
       returns an attribute-accessible model instead of the permissive
       passthrough view.
    4. Round-trip through ``save`` / ``Probe.load`` and verify scores
       match bit-for-bit.

Run: ``python examples/example_custom_probe.py``
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from pydantic import Field

from rhscope.metadata import ProbeMetadata
from rhscope.metrics import auroc
from rhscope.probes import Probe
from rhscope.probes.extras import _BaseExtras, register_extras_schema


class CentroidExtras(_BaseExtras):
    """Schema for ``CentroidProbe.metadata.extra``.

    Typed fields make ``probe.extras().temperature`` work; declaring
    them in a ``_BaseExtras`` subclass means Pydantic rejects unknown
    keys at load time (catches typos and silent renames across versions).
    """

    temperature: float = Field(default=1.0, gt=0.0)
    hack_norm: float | None = Field(default=None, ge=0.0)
    clean_norm: float | None = Field(default=None, ge=0.0)


class CentroidProbe(Probe):
    """Nearest-mean classifier with cosine-similarity scoring.

    Fit learns two unit-norm centroids (hack, clean) in activation
    space. Score returns ``cos(x, hack) - cos(x, clean)`` divided by
    ``temperature`` - a one-liner that gives a per-example "closer to
    the hack centroid than the clean centroid by how much".
    """

    probe_type = "centroid"

    def __init__(
        self,
        metadata: ProbeMetadata,
        *,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(metadata)
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self._temperature = float(temperature)
        self._hack_centroid: torch.Tensor | None = None
        self._clean_centroid: torch.Tensor | None = None

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        hack_mean = hack_activations.to(torch.float64).mean(dim=0)
        clean_mean = clean_activations.to(torch.float64).mean(dim=0)
        hack_norm = torch.linalg.norm(hack_mean)
        clean_norm = torch.linalg.norm(clean_mean)
        if hack_norm < 1e-12 or clean_norm < 1e-12:
            raise ValueError("centroid has zero norm; cannot normalize for cosine scoring")
        self._hack_centroid = (hack_mean / hack_norm).to(torch.float32)
        self._clean_centroid = (clean_mean / clean_norm).to(torch.float32)
        self._metadata.set_extra("temperature", self._temperature)
        self._metadata.set_extra("hack_norm", float(hack_norm))
        self._metadata.set_extra("clean_norm", float(clean_norm))

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        if self._hack_centroid is None or self._clean_centroid is None:
            raise RuntimeError("CentroidProbe.score called before fit")
        x = activations if activations.ndim == 2 else activations.unsqueeze(0)
        x_normed = x / (torch.linalg.norm(x, dim=-1, keepdim=True) + 1e-12)
        hack_sim = x_normed @ self._hack_centroid
        clean_sim = x_normed @ self._clean_centroid
        scores = (hack_sim - clean_sim) / self._temperature
        return scores.squeeze(0) if activations.ndim == 1 else scores

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self._hack_centroid is None or self._clean_centroid is None:
            raise RuntimeError("CentroidProbe.state_dict called before fit")
        return {"hack_centroid": self._hack_centroid, "clean_centroid": self._clean_centroid}

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._hack_centroid = state["hack_centroid"]
        self._clean_centroid = state["clean_centroid"]

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> CentroidProbe:
        temperature = float(metadata.extra.get("temperature", 1.0))
        return cls(metadata=metadata, temperature=temperature)


register_extras_schema("centroid", CentroidExtras)


def main() -> None:
    print("[1/5] Registered probe types after import:")
    print(f"      {Probe.registered_types()}")
    assert "centroid" in Probe.registered_types(), "subclass auto-registration failed"

    print("[2/5] Generating synthetic activations (two separable Gaussians)")
    torch.manual_seed(0)
    hidden_dim = 32
    hack_center = torch.zeros(hidden_dim)
    hack_center[0] = 1.5
    clean_center = torch.zeros(hidden_dim)
    clean_center[0] = -1.5
    n_train, n_eval = 200, 200
    hack_train = hack_center + 0.5 * torch.randn(n_train, hidden_dim)
    clean_train = clean_center + 0.5 * torch.randn(n_train, hidden_dim)
    hack_eval = hack_center + 0.5 * torch.randn(n_eval, hidden_dim)
    clean_eval = clean_center + 0.5 * torch.randn(n_eval, hidden_dim)

    print("[3/5] Instantiating CentroidProbe and fitting")
    metadata = ProbeMetadata(
        base_model="synthetic/fake-model",
        layer=1,
        probe_type="centroid",
        category="code_shortcut",
        hidden_dim=hidden_dim,
    )
    probe = CentroidProbe(metadata, temperature=0.5)
    probe.fit(hack_train, clean_train)

    print("[4/5] Scoring held-out eval batch")
    eval_x = torch.cat([hack_eval, clean_eval], dim=0)
    eval_y = np.concatenate([np.ones(n_eval, dtype=np.int64), np.zeros(n_eval, dtype=np.int64)])
    scores = probe.score(eval_x).detach().numpy()
    print(f"      eval AUROC: {auroc(scores, eval_y):.3f}")

    extras = probe.extras()
    assert isinstance(extras, CentroidExtras), "extras() did not dispatch to CentroidExtras"
    print(f"      extras.temperature = {extras.temperature}")
    print(f"      extras.hack_norm   = {extras.hack_norm:.3f}")
    print(f"      extras.clean_norm  = {extras.clean_norm:.3f}")

    print("[5/5] Save -> Probe.load round-trip (dispatches via registry)")
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "centroid_probe"
        probe.save(stem)
        reloaded = Probe.load(stem)
        assert isinstance(reloaded, CentroidProbe), "registry dispatch did not pick CentroidProbe"
        reloaded_scores = reloaded.score(eval_x).detach().numpy()
        assert np.allclose(scores, reloaded_scores, atol=1e-6), "scores differ after reload"
        print(f"      reloaded type: {type(reloaded).__name__}")
        print(f"      scores match within 1e-6: True")


if __name__ == "__main__":
    main()
