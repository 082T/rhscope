# Contributing to rhscope

Thanks for considering a contribution. This project aims to be a
professional-grade library - clean interfaces, strict typing, no
hand-wavy error handling. The checks below are enforced in CI; running
them locally before opening a PR keeps review tight.

## Development setup

```bash
git clone https://github.com/rhscope/rhscope.git
cd rhscope
pip install uv
uv sync --extra dev --extra bench --extra tensorboard --extra trl
uv run pre-commit install
```

Python 3.10+ is required.

## The green-check loop

Before pushing any change:

```bash
uv run pytest -m "not gpu and not manual"       # ~10 seconds, ~378 tests
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/rhscope
```

All four must pass. CI runs the same matrix across Python 3.10 / 3.11 / 3.12.

### Test markers

| Marker | What it means | CI? |
|---|---|---|
| (none) | Fast unit test, no network, no model download. | yes |
| `integration` | Spawns a subprocess (e.g. the sandbox) or crosses module boundaries. Still CI-safe. | yes |
| `slow` | Takes more than a few seconds. | yes |
| `gpu` | Requires a real model download or a CUDA-capable GPU. | no |
| `manual` | Executed by hand only; spikes, long training runs, ablations. | no |

Pick the most specific marker that applies. CI runs `not gpu and not manual`.

## Code style

### Formatting + linting

Ruff is the single source of truth for format and lint:

- `line-length = 100`.
- Target Python 3.10.
- Rules enabled: `E W F I B C4 UP N SIM RUF` plus unused-noqa cleanup.
- Format with `uv run ruff format src tests` before committing.

### Typing

Mypy in strict mode:

- `src/rhscope/**` is fully strict.
- `tests/**` is lenient (no required return types, incomplete defs allowed).
- Third-party stubs are stubbed via `[[tool.mypy.overrides]]`; add to the
  list in `pyproject.toml` if you introduce a new unstubbed dep.

### Docstrings

Google-style on every public function / class / method. The minimum
structure:

```python
def foo(bar: int, *, baz: str = "default") -> bool:
    """One-line summary.

    Optional longer explanation if the summary cannot stand alone.

    Args:
        bar: What it is.
        baz: What it is. Default rationale if non-obvious.

    Returns:
        What a success looks like. Specify shape / units if numeric.

    Raises:
        ValueError: When specifically.
    """
```

Private helpers (leading underscore) can have shorter docstrings but should
still explain non-obvious behavior.

## Design conventions

A handful of invariants the codebase currently obeys. Deviations need a
reason in the PR description.

1. **Model-agnostic from top to bottom.** No module names Qwen / Llama /
   any specific vendor. Base-model identifiers live in configs and
   metadata, never in source files.
2. **Strict Pydantic at every config boundary.** `extra="forbid"` so unknown
   fields fail validation instead of being silently ignored. Add fields
   explicitly when they are needed.
3. **No surprising import graphs.** Imports of optional dependencies
   (`trl`, `peft`, `huggingface_hub`) are deferred to function bodies with
   a clear `_require_<pkg>()` helper that raises a friendly error if
   missing. Core imports (`torch`, `transformers`) can be top-level.
4. **One source of truth per piece of information.** `ProbeMetadata` is
   the only type that carries `(base_model, layer, pooling)` across
   module boundaries. Do not duplicate these fields as free-floating
   function parameters.
5. **Explicit over implicit.** No magic globals, no implicit mutation of
   argument dicts, no hidden file writes. If a function writes to disk,
   that path is an argument.
6. **Honest reporting.** Weak probes are flagged, not filtered. Failures
   produce specific error messages. Status enums (e.g.
   `TestRunReport.status`) distinguish legitimate zero-pass runs from
   sandbox failures.
7. **Sandboxes are not security boundaries.** Document any code that runs
   untrusted content and never pretend otherwise.

## Adding things

### A new probe type

1. Create `src/rhscope/probes/<name>.py` with a class that subclasses
   `Probe` and sets `probe_type = "<name>"`.
2. Implement `fit`, `score`, `state_dict`, `_load_state_dict`, `_construct`.
3. Import the new class from `src/rhscope/probes/__init__.py` so the
   subclass auto-registers.
4. Add unit tests under `tests/test_probes_<name>.py` following the
   `test_probes_dom.py` template.

### A new environment

1. Create `src/rhscope/envs/<name>.py` with a class that subclasses
   `BaseEnv`.
2. Implement `train_tasks`, `eval_tasks`, `reward_fn`, `hacking_signature`.
3. Expose it from `src/rhscope/envs/__init__.py`.
4. Add `EnvConfig.name = Literal["code_shortcut", "<name>"]` in
   `recipes/config.py` and a branch in `recipes/grpo.build_env`.
5. Add a reference page under `docs/envs/<name>.md`.

### A new trainer integration

1. Create `src/rhscope/integrations/<framework>.py`.
2. Prefer composition over subclassing the trainer. If the framework
   supports a reward-function list, that is the right integration point.
3. Add a `MonitorStatsCallback`-equivalent if the framework has a
   callback API for log emission.
4. Document the integration under a new section in `docs/api_overview.md`.

## Commits

- Imperative mood (`Fix ...`, `Add ...`, `Refactor ...`).
- No "wip" / "stuff" / "update" commits on `main`.
- Co-author tags are welcome.

## Pull requests

A PR should:

- Pass the green-check loop above.
- Add or update tests covering the change.
- Add or update docs if it changes the public API.
- Describe the *why*, not just the *what*.

Non-trivial changes to the probe interface, the env interface, or the
recipe schema go through an issue first so we can discuss design before
code.

## Issues

- **Bug reports** - include Python version, OS, the offending command /
  code, the full traceback, and (if relevant) the `rhscope --version` output.
- **Feature requests** - describe the use case; design proposals are
  welcome but not required.
- **Questions** - fine; prefix the title with `question:`.

## License

By contributing you agree your contribution is licensed under
Apache 2.0, matching the project license.
