"""Hugging Face Hub helpers for probe artifacts.

A probe artifact is two sibling files: ``probe.safetensors`` + ``probe.json``.
When published to the Hub, rhscope expects both files at the repo root under
these canonical names, so loading a probe is identical regardless of whether
it comes from a local path or a remote repo.

The public surface here is:

    resolve_probe_stem(path_or_hub_id)  -> Path    # local or Hub -> local stem
    push_probe_to_hub(stem, repo_id)   -> str     # upload a local probe
"""

from __future__ import annotations

import logging
from pathlib import Path

from rhscope.io import load_probe
from rhscope.metadata import ProbeMetadata

logger = logging.getLogger(__name__)

PROBE_SAFETENSORS_FILENAME = "probe.safetensors"
"""Canonical filename for the probe weights when stored on the Hub."""

PROBE_METADATA_FILENAME = "probe.json"
"""Canonical filename for the probe metadata when stored on the Hub."""


def _is_local_stem(candidate: str | Path) -> bool:
    """Return True iff ``candidate`` looks like an existing local stem.

    The stem itself does not need to exist; what matters is whether one of
    its sibling files (``.safetensors`` or ``.json``) is on disk.
    """
    p = Path(candidate)
    if p.suffix in (".safetensors", ".json"):
        p = p.with_suffix("")
    return p.with_suffix(".safetensors").is_file() or p.with_suffix(".json").is_file()


def resolve_probe_stem(
    path_or_hub_id: str | Path,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local stem or a Hugging Face Hub repo ID to a local stem.

    Args:
        path_or_hub_id: Either a local probe stem (with or without a
            ``.safetensors`` / ``.json`` suffix) or a Hub repo ID of the form
            ``"user-or-org/repo"``.
        revision: Optional git revision for reproducibility. Hub-only.
        cache_dir: Optional override for the Hugging Face cache location.
            Hub-only.

    Returns:
        A local filesystem path (without extension) suitable for
        :func:`rhscope.io.load_probe`.

    Raises:
        FileNotFoundError: If ``path_or_hub_id`` is not a local probe stem
            and the corresponding Hub repo is unavailable.
        RuntimeError: If ``huggingface_hub`` is not installed.
    """
    if _is_local_stem(path_or_hub_id):
        p = Path(path_or_hub_id)
        if p.suffix in (".safetensors", ".json"):
            p = p.with_suffix("")
        return p

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import (  # type: ignore[attr-defined]
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError as e:  # pragma: no cover - import guard
        raise RuntimeError(
            "huggingface_hub is required to load probes from the Hub. "
            "Install with: pip install huggingface_hub"
        ) from e

    repo_id = str(path_or_hub_id)

    def _download(filename: str) -> str:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )

    try:
        safetensors_path = _download(PROBE_SAFETENSORS_FILENAME)
        metadata_path = _download(PROBE_METADATA_FILENAME)
    except RepositoryNotFoundError as e:  # pragma: no cover - network / Hub
        raise FileNotFoundError(
            f"Hub repo {repo_id!r} not found. Check the repo id, that it is "
            f"public, and that your HF token (if the repo is private) has "
            f"access."
        ) from e
    except GatedRepoError as e:  # pragma: no cover - network / Hub
        raise PermissionError(
            f"Hub repo {repo_id!r} is gated. Accept the model-access terms "
            f"on the Hub and provide an HF token with access."
        ) from e
    except EntryNotFoundError as e:  # pragma: no cover - network / Hub
        raise FileNotFoundError(
            f"Hub repo {repo_id!r} does not contain {PROBE_SAFETENSORS_FILENAME!r} "
            f"and/or {PROBE_METADATA_FILENAME!r} at the root. This does not look "
            f"like an rhscope probe artifact."
        ) from e
    except HfHubHTTPError as e:  # pragma: no cover - network / Hub
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            raise PermissionError(
                f"Hub request for {repo_id!r} returned 401 Unauthorized. Run "
                f"`huggingface-cli login` or set `HF_TOKEN`."
            ) from e
        raise RuntimeError(
            f"Hub request for {repo_id!r} failed (HTTP {status}). Underlying error: {e}"
        ) from e
    except OSError as e:  # pragma: no cover - network / Hub
        raise RuntimeError(
            f"Network error while fetching {repo_id!r} from the Hub: {e}. "
            f"Check connectivity, or fall back to a local stem."
        ) from e
    except Exception as e:
        # Fallback for unexpected error types from huggingface_hub
        # (e.g. HFValidationError on malformed repo ids, or future
        # exception classes). Preserves the "any Hub failure becomes a
        # FileNotFoundError at this boundary" contract.
        raise FileNotFoundError(
            f"Could not resolve probe at {path_or_hub_id!r} locally or on the Hub. "
            f"Expected either a local stem with sibling .safetensors + .json files, "
            f"or a Hub repo containing {PROBE_SAFETENSORS_FILENAME!r} and "
            f"{PROBE_METADATA_FILENAME!r} at the root. Underlying error: {e}"
        ) from e

    # Both files should land in the same snapshot directory.
    safetensors_stem = Path(safetensors_path).with_suffix("")
    metadata_stem = Path(metadata_path).with_suffix("")
    if safetensors_stem != metadata_stem:  # pragma: no cover - defensive
        logger.warning(
            "Hub downloaded probe files to divergent paths: %s vs %s. Using the safetensors stem.",
            safetensors_stem,
            metadata_stem,
        )
    return safetensors_stem


def push_probe_to_hub(
    stem: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    commit_message: str | None = None,
    token: str | None = None,
) -> str:
    """Upload a local probe artifact to Hugging Face Hub.

    Creates the repo if it does not already exist. Uploads the probe's
    safetensors + metadata files under their canonical filenames so the probe
    is loadable by :func:`resolve_probe_stem`.

    Args:
        stem: Local probe stem (or path with a ``.safetensors`` / ``.json``
            suffix); the sibling files are both uploaded.
        repo_id: Target repo, e.g. ``"your-user/qwen3-1.5b-code_shortcut"``.
        private: Create the repo as private if it doesn't already exist.
        commit_message: Commit message. Defaults to a summary pulled from
            the probe's metadata.
        token: Hub auth token. Defaults to the ``HF_TOKEN`` environment
            variable or the user's cached login.

    Returns:
        The Hub URL of the uploaded repo.

    Raises:
        FileNotFoundError: If the local probe is missing.
        RuntimeError: If ``huggingface_hub`` is not installed.
    """
    try:
        from huggingface_hub import CommitOperationAdd, HfApi, create_repo
        from huggingface_hub.utils import (  # type: ignore[attr-defined]
            HfHubHTTPError,
            LocalTokenNotFoundError,
        )
    except ImportError as e:  # pragma: no cover - import guard
        raise RuntimeError(
            "huggingface_hub is required to push probes to the Hub. "
            "Install with: pip install huggingface_hub"
        ) from e

    _, metadata = load_probe(stem)
    if commit_message is None:
        commit_message = (
            f"Upload rhscope probe: {metadata.probe_type} @ layer {metadata.layer} "
            f"(category={metadata.category}, base_model={metadata.base_model})"
        )

    local_stem = Path(stem)
    if local_stem.suffix in (".safetensors", ".json"):
        local_stem = local_stem.with_suffix("")
    safetensors_path = local_stem.with_suffix(".safetensors")
    metadata_path = local_stem.with_suffix(".json")

    # Preflight the token so a missing / invalid one fails with a clear
    # message instead of the generic HTTPError that create_repo raises.
    api = HfApi(token=token)
    try:
        api.whoami()
    except LocalTokenNotFoundError as e:  # pragma: no cover - auth error
        raise RuntimeError(
            "No Hugging Face token configured. Run `huggingface-cli login` "
            "or set HF_TOKEN before calling push_probe_to_hub."
        ) from e
    except HfHubHTTPError as e:  # pragma: no cover - auth error
        raise RuntimeError(
            "Hugging Face token is present but not accepted by the Hub "
            "(expired, revoked, or wrong scope). Refresh it and retry."
        ) from e

    # Track whether the repo already existed so we can clean up only repos
    # we created ourselves - never touch repos the user already had.
    repo_existed_before = api.repo_exists(repo_id=repo_id, token=token)

    create_repo(repo_id=repo_id, private=private, token=token, exist_ok=True)

    try:
        # Single commit = atomic on the Hub side: both files land or neither
        # does. Replaces the two sequential upload_file calls that could
        # leave the repo in a weights-without-metadata (or vice versa) state.
        api.create_commit(
            repo_id=repo_id,
            operations=[
                CommitOperationAdd(
                    path_or_fileobj=str(safetensors_path),
                    path_in_repo=PROBE_SAFETENSORS_FILENAME,
                ),
                CommitOperationAdd(
                    path_or_fileobj=str(metadata_path),
                    path_in_repo=PROBE_METADATA_FILENAME,
                ),
            ],
            commit_message=commit_message,
        )
    except BaseException:
        # Clean up the empty repo we just created so a retry gets a fresh
        # state; if the repo pre-existed we leave it alone (user's prior
        # state is untouched because the commit is atomic).
        if not repo_existed_before:
            try:
                api.delete_repo(repo_id=repo_id, token=token, missing_ok=True)
            except Exception as cleanup_exc:  # pragma: no cover - network / Hub
                logger.warning(
                    "push_probe_to_hub: failed to delete orphan repo %r after "
                    "upload error: %s. You may need to delete the empty repo "
                    "manually.",
                    repo_id,
                    cleanup_exc,
                )
        raise

    return f"https://huggingface.co/{repo_id}"


def read_hub_metadata(
    path_or_hub_id: str | Path,
    *,
    revision: str | None = None,
) -> ProbeMetadata:
    """Peek at a probe's metadata without downloading the weight tensors.

    Useful for validation / discovery UIs that want to display a probe's
    base model, category, and val AUROC before committing to downloading it.
    """
    if _is_local_stem(path_or_hub_id):
        _, metadata = load_probe(path_or_hub_id)
        return metadata

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import (  # type: ignore[attr-defined]
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError as e:  # pragma: no cover - import guard
        raise RuntimeError("huggingface_hub is required to read Hub metadata.") from e

    try:
        metadata_path = hf_hub_download(
            repo_id=str(path_or_hub_id),
            filename=PROBE_METADATA_FILENAME,
            revision=revision,
        )
    except RepositoryNotFoundError as e:  # pragma: no cover - network / Hub
        raise FileNotFoundError(f"Hub repo {str(path_or_hub_id)!r} not found.") from e
    except GatedRepoError as e:  # pragma: no cover - network / Hub
        raise PermissionError(
            f"Hub repo {str(path_or_hub_id)!r} is gated; provide an HF token with access."
        ) from e
    except (EntryNotFoundError, HfHubHTTPError, OSError) as e:  # pragma: no cover
        raise FileNotFoundError(
            f"Could not resolve probe at {path_or_hub_id!r} locally or on the Hub. "
            f"Expected either a local stem with sibling .safetensors + .json files, "
            f"or a Hub repo containing {PROBE_METADATA_FILENAME!r}. "
            f"Underlying error: {e}"
        ) from e
    except Exception as e:
        # Fallback - unexpected error types (e.g. HFValidationError on
        # a malformed repo id). Preserves the "any Hub failure becomes a
        # FileNotFoundError at this boundary" contract.
        raise FileNotFoundError(
            f"Could not resolve probe at {path_or_hub_id!r} locally or on the Hub. "
            f"Expected either a local stem with sibling .safetensors + .json files, "
            f"or a Hub repo containing {PROBE_METADATA_FILENAME!r}. "
            f"Underlying error: {e}"
        ) from e
    return ProbeMetadata.model_validate_json(Path(metadata_path).read_text(encoding="utf-8"))
