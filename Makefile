# Developer convenience targets for rhscope.
#
# Everything here is a thin wrapper over ``uv`` - the Astral installer + venv
# manager that CI also uses. These recipes exist so a new contributor can run
# ``make install`` instead of remembering the exact ``uv sync --extra ...``
# invocation.
#
# Prereqs: ``uv`` installed (https://github.com/astral-sh/uv). On Windows run
# these through Git Bash or WSL; the recipes themselves are POSIX-flavoured.

.DEFAULT_GOAL := help
.PHONY: help install install-all venv test test-cov lint format typecheck \
	docs docs-serve pre-commit clean

PYTHON_VERSION ?= 3.11

help:  ## Show this help text.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

venv:  ## Create the local uv-managed venv.
	uv venv --python $(PYTHON_VERSION)

install:  ## Install the library with the common dev + bench + tensorboard extras.
	uv sync --extra dev --extra bench --extra tensorboard

install-all:  ## Install every extra (dev + bench + tensorboard + trl + wandb + docs).
	uv sync --extra dev --extra bench --extra tensorboard --extra trl --extra wandb --extra docs

test:  ## Run the fast test suite (excludes gpu + manual markers).
	uv run pytest -q -m "not gpu and not manual"

test-cov:  ## Run tests with coverage, matching the CI --cov-fail-under gate.
	uv run pytest -q -m "not gpu and not manual" \
		--cov=rhscope --cov-report=term-missing --cov-fail-under=85

lint:  ## Ruff check + format-check.
	uv run ruff check src tests
	uv run ruff format --check src tests

format:  ## Auto-fix ruff findings and reformat.
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:  ## Mypy in strict mode (matches CI).
	uv run mypy src/rhscope

docs:  ## Build the Sphinx docs with warnings-as-errors.
	uv run sphinx-build -b html -W --keep-going docs docs/_build/html

docs-serve: docs  ## Build + serve docs on localhost:8000.
	@echo "Serving docs at http://localhost:8000"
	@uv run python -m http.server --directory docs/_build/html 8000

pre-commit:  ## Install and run all pre-commit hooks.
	uv run pre-commit install
	uv run pre-commit run --all-files

clean:  ## Remove build artifacts, caches, and generated docs.
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache .coverage
	rm -rf docs/_build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
