import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.project_catalog import (
    create_project,
    list_projects,
    open_project_directory,
)


def test_listing_and_open_leave_existing_projects_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "Projets"
    assert list_projects(root) == []
    with pytest.raises(ConfigurationError, match="introuvable"):
        open_project_directory(root, "Archives")
    assert not root.exists()

    root.mkdir()
    for name in ["Zinc", "étude", "Archives"]:
        (root / name).mkdir()
    (root / "consignes.txt").write_text("Exemple")
    assert [p.name for p in list_projects(root)] == ["Archives", "étude", "Zinc"]
    original = sorted(p.relative_to(root) for p in root.rglob("*"))
    assert open_project_directory(root, "Étude") == root / "étude"
    with pytest.raises(ConfigurationError, match="dossier"):
        open_project_directory(root, "consignes.txt")
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == original


def test_create_and_reopen_local_project_with_unicode_name(tmp_path: Path) -> None:
    root = tmp_path / "Projets"
    project = create_project(root, "Suivi des échangeurs")
    assert project == root / "Suivi des échangeurs"
    assert list_projects(root) == [project]
    assert open_project_directory(root, project.name) == project
    assert {p.name for p in project.iterdir()} == {
        "source",
        "prepared",
        "runs",
        "reports",
        "features",
    }
    assert not (project / "project.json").exists()
    (project / "source" / "valeur.csv").write_bytes(b"Mesure\n2\n")

    with pytest.raises(ConfigurationError, match="déjà utilisé"):
        create_project(root, "SUIVI DES E\u0301CHANGEURS")
    assert (project / "source" / "valeur.csv").read_bytes() == b"Mesure\n2\n"


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "/ailleurs",
        "../ailleurs",
        "dossier/enfant",
        r"..\enfant",
        "D:projet",
        r"D:\projet",
        "NUL",
        "aux.csv",
        "LPT1.txt",
        "COM².doc",
        "essai.",
        " avec espace ",
        "a:b",
        "a|b",
        'a"b',
        "a*b",
        "a?b",
        "a<b>",
        "a\0b",
        "a\nb",
        "é" * 128,
    ],
)
def test_invalid_names_cannot_create_the_catalog(tmp_path: Path, name: str) -> None:
    root = tmp_path / "Projets"
    with pytest.raises(ConfigurationError):
        create_project(root, name)
    with pytest.raises(ConfigurationError):
        open_project_directory(root, name)
    assert not root.exists()


def test_existing_file_and_directory_are_never_replaced(tmp_path: Path) -> None:
    (tmp_path / "Occupé").write_text("contenu")
    (tmp_path / "Ancien").mkdir()
    for name in ["occupé", "Ancien"]:
        with pytest.raises(ConfigurationError, match="déjà utilisé"):
            create_project(tmp_path, name)
    assert (tmp_path / "Occupé").read_text() == "contenu"
    assert list((tmp_path / "Ancien").iterdir()) == []


def test_catalog_rejects_symbolic_links_without_writing_through_them(tmp_path: Path) -> None:
    root, other = tmp_path / "Projets", tmp_path / "Externe"
    root.mkdir()
    other.mkdir()
    link = root / "Lien"
    try:
        link.symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("Création de liens symboliques indisponible sur ce système.")
    (root / "Cassé").symlink_to(tmp_path / "absent", target_is_directory=True)
    assert list_projects(root) == []
    for name in ["Lien", "Cassé"]:
        with pytest.raises(ConfigurationError, match="lien symbolique"):
            open_project_directory(root, name)
        with pytest.raises(ConfigurationError, match="déjà utilisé"):
            create_project(root, name)
    with pytest.raises(ConfigurationError, match="lien symbolique"):
        create_project(link, "Projet")
    assert not list(other.iterdir())


def test_concurrent_creation_is_exclusive(tmp_path: Path) -> None:
    root = tmp_path / "Projets"
    gate = Barrier(2)

    def attempt(name: str) -> bool:
        gate.wait(timeout=5)
        try:
            create_project(root, name)
        except ConfigurationError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["Four", "four"]))
    assert outcomes.count(True) == 1
    assert len(list_projects(root)) == 1


def test_catalog_path_must_be_a_directory(tmp_path: Path) -> None:
    file = tmp_path / "fichier"
    file.write_text("contenu")
    with pytest.raises(PersistenceError):
        list_projects(file)
    with pytest.raises((ConfigurationError, PersistenceError)):
        create_project(file, "Énergie")
    assert os.path.isfile(file)


def test_catalog_accepts_existing_redirected_ancestor(tmp_path: Path) -> None:
    real_documents = tmp_path / "Documents sur disque"
    real_documents.mkdir()
    alias = tmp_path / "Documents"
    try:
        alias.symlink_to(real_documents, target_is_directory=True)
    except OSError:
        pytest.skip("Création de liens symboliques indisponible sur ce système.")
    catalog = alias / "Projets PlantMV"
    assert list_projects(catalog) == []
    assert not (real_documents / catalog.name).exists()
    created = create_project(catalog, "Débit")
    assert created == real_documents / catalog.name / "Débit"
    assert open_project_directory(catalog, "débit") == created
    assert list_projects(catalog) == [created]
    dangling = tmp_path / "Autre destination"
    dangling.symlink_to(tmp_path / "inaccessible", target_is_directory=True)
    with pytest.raises(ConfigurationError, match="parent"):
        create_project(dangling / "Catalogue", "Projet")
    assert not (tmp_path / "inaccessible").exists()


@pytest.mark.parametrize("external_file", [False, True])
def test_initialization_failure_rolls_back_owned_empty_directories_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external_file: bool
) -> None:
    project = tmp_path / "Essai"
    original_mkdir = Path.mkdir

    def failing_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if self == project / "features":
            if external_file:
                (project / "source" / "mesures.csv").write_text("mesure")
                (project / "notes").mkdir()
            raise PermissionError("échec simulé")
        original_mkdir(self, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "mkdir", failing_mkdir)
        with pytest.raises(PersistenceError, match="Impossible de créer"):
            create_project(tmp_path, "Essai")
    if external_file:
        assert (project / "source" / "mesures.csv").read_text() == "mesure"
        assert (project / "notes").is_dir()
        assert not (project / "prepared").exists()
    else:
        assert not project.exists()
        assert create_project(tmp_path, "Essai") == project
