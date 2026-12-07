"""Create and reopen named projects directly below a selected local directory."""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.workbench import ProjectLayout


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _validate_name(name: str) -> None:
    if not name or not name.strip():
        raise ConfigurationError("Saisissez un nom de projet.")
    if (
        name in {".", ".."}
        or name != name.strip()
        or name.endswith(".")
        or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ConfigurationError(
            "Le nom du projet doit être un nom de dossier local compatible avec Windows et Linux."
        )
    try:
        size = len(name.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ConfigurationError("Le nom de projet contient un caractère invalide.") from exc
    if size > 255:
        raise ConfigurationError("Le nom du projet dépasse la limite de 255 octets.")


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _catalog_root(directory: Path) -> Path:
    try:
        path = directory.expanduser().absolute()
        if _is_link(path):
            raise ConfigurationError(
                "Le répertoire des projets ne peut pas être un lien symbolique."
            )
        if any(_is_link(parent) and not parent.is_dir() for parent in path.parents):
            raise ConfigurationError("Un lien symbolique parent ne désigne aucun répertoire.")
        return path.resolve()
    except (ValueError, RuntimeError) as exc:
        raise ConfigurationError("Le chemin du répertoire des projets est invalide.") from exc


def _alphabetical(path: Path) -> tuple[str, str, str]:
    folded = _name_key(path.name)
    base = "".join(c for c in unicodedata.normalize("NFD", folded) if not unicodedata.combining(c))
    return base, folded, path.name


def list_projects(directory: Path) -> list[Path]:
    """List direct project folders, including empty folders, without writing to disk."""
    try:
        root = _catalog_root(directory)
        if not root.exists():
            return []
        projects = []
        for child in root.iterdir():
            if _is_link(child) or not child.is_dir():
                continue
            try:
                _validate_name(child.name)
            except ConfigurationError:
                continue
            projects.append(child)
        return sorted(projects, key=_alphabetical)
    except OSError as exc:
        raise PersistenceError(f"Impossible de lire le répertoire des projets ({exc}).") from exc


def open_project_directory(directory: Path, name: str) -> Path:
    """Resolve a direct, existing folder without initializing or modifying it."""
    _validate_name(name)
    try:
        root = _catalog_root(directory)
        matches = [p for p in root.iterdir() if _name_key(p.name) == _name_key(name)]
        if not matches:
            raise ConfigurationError(f"Le projet « {name} » est introuvable dans ce répertoire.")
        exact = next((p for p in matches if p.name == name), None)
        if exact is None and len(matches) > 1:
            raise ConfigurationError(f"Plusieurs dossiers correspondent au nom « {name} ».")
        project = exact or matches[0]
        if _is_link(project):
            raise ConfigurationError(f"Le projet « {name} » est un lien symbolique.")
        if not project.is_dir():
            raise ConfigurationError(f"« {name} » ne désigne pas un dossier de projet.")
        return project
    except FileNotFoundError as exc:
        raise ConfigurationError("Le répertoire des projets est introuvable.") from exc
    except OSError as exc:
        raise PersistenceError(f"Impossible d'ouvrir le projet « {name} » ({exc}).") from exc


@contextmanager
def _creation_lock(root: Path) -> Iterator[None]:
    # A directory lock also serializes case-only collisions on case-sensitive POSIX disks.
    if os.name == "posix":
        import fcntl

        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)
    else:
        # On Windows mkdir is an exclusive reservation under native name comparison.
        yield


def _initialize_project(project: Path) -> None:
    layout = ProjectLayout.at(project)
    project.mkdir()  # The exclusive reservation must never reuse an existing directory.
    reserved = project.lstat()
    created = [(project, reserved)]
    try:
        for child in (layout.source, layout.prepared, layout.features, layout.runs, layout.reports):
            child.mkdir()
            created.append((child, child.lstat()))
    except OSError:
        # Never recurse: a concurrent writer's files or a replacement directory must survive.
        for directory, original in reversed(created):
            try:
                if os.path.samestat(project.lstat(), reserved) and os.path.samestat(
                    directory.lstat(), original
                ):
                    directory.rmdir()
            except OSError:
                continue
        raise


def create_project(directory: Path, name: str) -> Path:
    """Reserve a new name exclusively and initialize the standard workbench directories."""
    _validate_name(name)
    try:
        root = _catalog_root(directory)
        root.mkdir(parents=True, exist_ok=True)
        project = root / unicodedata.normalize("NFC", name)
        with _creation_lock(root):
            if any(_name_key(child.name) == _name_key(name) for child in root.iterdir()):
                raise ConfigurationError(f"Le nom « {name} » est déjà utilisé dans ce répertoire.")
            _initialize_project(project)
        return project
    except FileExistsError as exc:
        raise ConfigurationError(
            f"Un fichier ou un dossier du même nom existe déjà ({exc})."
        ) from exc
    except OSError as exc:
        raise PersistenceError(f"Impossible de créer le projet « {name} » ({exc}).") from exc
