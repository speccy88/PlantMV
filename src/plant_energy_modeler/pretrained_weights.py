"""Download only the pinned model files and verify their contents before local inference."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class CheckpointUnavailableError(RuntimeError):
    """The selected public checkpoint could not be verified or located."""


def verified_snapshot(
    hub: Any,
    model_id: str,
    revision: str,
    checksums: Mapping[str, str],
    *,
    cache_dir: str | Path | None,
    offline: bool,
) -> Path:
    try:
        snapshot = Path(
            hub.snapshot_download(
                repo_id=model_id,
                revision=revision,
                allow_patterns=list(checksums),
                cache_dir=cache_dir,
                local_files_only=offline,
                token=False,
            )
        )
        for name, expected in checksums.items():
            with (snapshot / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise CheckpointUnavailableError(
                        f"Empreinte SHA-256 incorrecte pour {model_id} / {name}."
                    )
    except CheckpointUnavailableError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        if offline:
            raise CheckpointUnavailableError(
                f"Le modèle {model_id} est absent ou incomplet dans le cache local. "
                "Autorisez son téléchargement pour préparer le cache."
            ) from exc
        raise CheckpointUnavailableError(
            f"Échec du téléchargement des poids de {model_id}."
        ) from exc
    return snapshot
