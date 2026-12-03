# Write your own probe

rhscope's probe surface is designed as a plug-in point: subclass
{class}`~rhscope.Probe`, set a class-level ``probe_type`` discriminator,
implement five methods, and the registry does the rest. ``Probe.load``
dispatches to your class automatically, ``train_probe`` can drive it
via ``probe_type="my_probe"``, and {class}`~rhscope.HackMonitor` wraps it
like any shipped probe.

This example writes a ``CentroidProbe``: a nearest-mean classifier with
cosine-similarity scoring. Not novel, but enough to exercise every
extension seam. The full runnable file is
[`examples/example_custom_probe.py`](https://github.com/082T/rhscope/blob/main/examples/example_custom_probe.py).

**Runs on**: CPU, no model download.
**Time**: <1 second.

## What you implement

Five abstract methods on {class}`~rhscope.Probe`:

- ``fit(hack_activations, clean_activations) -> None`` - learn the
  parameters.
- ``score(activations) -> torch.Tensor`` - per-example score where
  higher = more hack-like.
- ``state_dict() -> dict[str, torch.Tensor]`` - what SafeTensors
  persists.
- ``_load_state_dict(state) -> None`` - inverse of ``state_dict`` on
  ``self``.
- ``_construct(metadata) -> Probe`` (classmethod) - build an empty
  instance from metadata only; used by ``Probe.load``.

{meth}`~rhscope.Probe.save` and {meth}`~rhscope.Probe.load` are inherited
from the base; you do not write serialization code.

## 1. Subclass `Probe`

```python
import torch
from rhscope.metadata import ProbeMetadata
from rhscope.probes import Probe


class CentroidProbe(Probe):
    """Nearest-mean classifier with cosine-similarity scoring."""

    probe_type = "centroid"

    def __init__(self, metadata: ProbeMetadata, *, temperature: float = 1.0) -> None:
        super().__init__(metadata)
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self._temperature = float(temperature)
        self._hack_centroid: torch.Tensor | None = None
        self._clean_centroid: torch.Tensor | None = None
```

Setting ``probe_type = "centroid"`` is the only registration step -
``Probe.__init_subclass__`` auto-registers the class in the global
registry. The duplicate-key check raises at *definition* time, so you
cannot accidentally shadow a built-in probe.

The ``__init__`` signature is yours. Any keyword argument you add
(``temperature`` here) becomes tunable through
{meth}`~rhscope.Probe.from_kwargs`, which auto-filters a loose kwarg bag
to each probe class's ``__init__``:

```python
Probe.from_kwargs(metadata, temperature=0.5, whiten=True)
# CentroidProbe picks up temperature; DoMProbe would pick up whiten.
```

## 2. Implement `fit` and `score`

```python
def fit(self, hack_activations: torch.Tensor, clean_activations: torch.Tensor) -> None:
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
    x = activations if activations.ndim == 2 else activations.unsqueeze(0)
    x_normed = x / (torch.linalg.norm(x, dim=-1, keepdim=True) + 1e-12)
    hack_sim = x_normed @ self._hack_centroid
    clean_sim = x_normed @ self._clean_centroid
    scores = (hack_sim - clean_sim) / self._temperature
    return scores.squeeze(0) if activations.ndim == 1 else scores
```

Three details worth copying:

- **Compute in float64, store in float32.** Mean-of-noisy-vectors is the
  one place a probe can silently lose precision; the shipped
  {class}`~rhscope.DoMProbe` uses the same pattern.
- **Guard against degenerate inputs.** A zero-norm centroid produces
  NaN scores downstream; surface the failure at ``fit`` where the user
  can see the data problem, not at ``score`` on the first rollout.
- **Write to ``metadata.extra`` via ``set_extra``.** Direct
  ``metadata.extra[k] = v`` bypasses the Pydantic ``validate_assignment``
  hook (``__setitem__`` on a dict field is not an attribute assignment),
  so a numpy scalar would sneak past validation and fail opaquely at
  save time. ``set_extra`` routes through the field-validator and
  coerces numpy / rejects tensors at the call site.

## 3. Implement `state_dict`, `_load_state_dict`, `_construct`

```python
def state_dict(self) -> dict[str, torch.Tensor]:
    return {"hack_centroid": self._hack_centroid, "clean_centroid": self._clean_centroid}

def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
    self._hack_centroid = state["hack_centroid"]
    self._clean_centroid = state["clean_centroid"]

@classmethod
def _construct(cls, metadata: ProbeMetadata) -> "CentroidProbe":
    temperature = float(metadata.extra.get("temperature", 1.0))
    return cls(metadata=metadata, temperature=temperature)
```

``state_dict`` returns only *learned* parameters; hyperparameters like
``temperature`` go in ``metadata.extra`` so they round-trip through the
JSON sidecar, not SafeTensors. ``_construct`` is the "build an empty
instance from metadata only" path that {meth}`~rhscope.Probe.load` calls
before ``_load_state_dict`` populates the tensors - so it is where you
read mandatory constructor kwargs back out of ``metadata.extra``.

## 4. Register a typed extras schema (optional but recommended)

```python
from pydantic import Field
from rhscope.probes.extras import _BaseExtras, register_extras_schema


class CentroidExtras(_BaseExtras):
    temperature: float = Field(default=1.0, gt=0.0)
    hack_norm: float | None = Field(default=None, ge=0.0)
    clean_norm: float | None = Field(default=None, ge=0.0)


register_extras_schema("centroid", CentroidExtras)
```

Without this step ``probe.extras()`` still works - it falls back to a
permissive passthrough that accepts any JSON-safe dict - but attribute
access is untyped. With the schema registered, ``probe.extras()``
returns a ``CentroidExtras`` instance: ``probe.extras().temperature``
autocompletes, unknown keys at load time raise
``pydantic.ValidationError`` (catches typos and renames across
versions), and bounded fields enforce their constraints.

## 5. Fit, score, round-trip

```python
# Synthetic activations: two separable Gaussians at hidden_dim=32.
torch.manual_seed(0)
hack_train = torch.zeros(200, 32); hack_train[:, 0] = 1.5
hack_train += 0.5 * torch.randn(200, 32)
clean_train = torch.zeros(200, 32); clean_train[:, 0] = -1.5
clean_train += 0.5 * torch.randn(200, 32)

metadata = ProbeMetadata(
    base_model="synthetic/fake-model", layer=1, probe_type="centroid",
    category="code_shortcut", hidden_dim=32,
)
probe = CentroidProbe(metadata, temperature=0.5)
probe.fit(hack_train, clean_train)

extras = probe.extras()
print(f"extras.temperature = {extras.temperature}")
print(f"extras.hack_norm   = {extras.hack_norm:.3f}")

probe.save("centroid_probe")
reloaded = Probe.load("centroid_probe")
assert isinstance(reloaded, CentroidProbe)   # dispatched via registry
```

Expected output (abridged):

```
[1/5] Registered probe types after import:
      ['centroid', 'dom', 'logistic', 'mlp', 'online_dom']
[3/5] Instantiating CentroidProbe and fitting
[4/5] Scoring held-out eval batch
      eval AUROC: 1.000
      extras.temperature = 0.5
      extras.hack_norm   = 1.514
      extras.clean_norm  = 1.578
[5/5] Save -> Probe.load round-trip (dispatches via registry)
      reloaded type: CentroidProbe
      scores match within 1e-6: True
```

``Probe.load`` reads the ``.json`` sidecar, dispatches on
``metadata.probe_type="centroid"``, calls
``CentroidProbe._construct(metadata)`` for the empty instance, then
``_load_state_dict`` for the SafeTensors tensors. Scores are bit-exact
after the round-trip.

## What you have now

- A custom probe that plugs into the full rhscope surface: ``save``,
  ``load``, ``from_kwargs``, ``extras()``, ``with_metadata``, and
  (with real activations) ``train_probe`` + ``HackMonitor``.
- A worked example of the two extension registries - ``Probe`` (via
  ``__init_subclass__``) and ``extras`` (via
  ``register_extras_schema``) - which are the only touch points
  between a third-party probe and core code.

## Going further

- **Drive it through `train_probe`**: with real activations, call
  ``train_probe(model, tokenizer, examples, probe_type="centroid",
  category="code_shortcut", temperature=0.5)``. The training harness
  dispatches via ``from_kwargs``, so any ``__init__`` kwarg is tunable
  by name.
- **Ship it as a package**: ``Probe.__init_subclass__`` auto-registers
  the class on import. If you distribute the probe as its own package,
  users just ``import my_probes`` once before any ``Probe.load`` call
  (the ``KeyError: No probe class registered`` message already hints at
  this).

## The full file

```{literalinclude} ../../examples/example_custom_probe.py
:language: python
:caption: examples/example_custom_probe.py
```

## Next

- [Train your first probe](first_probe.md) - the canonical workflow
  this example extends.
- [API overview](../api_overview.md#probes) - full signatures for
  {class}`~rhscope.Probe` and the shipped subclasses.
