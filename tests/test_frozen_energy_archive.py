import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from plant_energy_modeler.errors import IngestionError
from plant_energy_modeler.frozen_energy_archive import (
    load_energy_archive,
    save_energy_archive,
    saved_energy_archive,
)


def test_validate_save_reopen_and_keep_previous_package_on_error(tmp_path, frozen_energy_zip):
    assert saved_energy_archive(tmp_path) is None
    path = save_energy_archive(tmp_path, "Exemple.zip", frozen_energy_zip)
    assert saved_energy_archive(tmp_path) == path
    before = path.read_bytes()
    with ZipFile(path) as saved:
        assert set(saved.namelist()) == {
            "modeles/modeles.json",
            "modeles/filtres.json",
            "donnees/reference_2025_quotidienne.csv",
            "donnees/suivi_2026_quotidien.csv",
        }
    imported = load_energy_archive(frozen_energy_zip)
    reopened = load_energy_archive(path)
    assert reopened.spec == imported.spec
    assert reopened.followup.equals(imported.followup)
    assert reopened.reference.equals(imported.reference)
    with pytest.raises(IngestionError, match="ZIP"):
        save_energy_archive(tmp_path, "Autre.zip", b"incomplete")
    assert path.read_bytes() == before


def test_archive_checks_the_manifest_for_consumed_members(frozen_energy_zip):
    rebuilt = BytesIO()
    with ZipFile(BytesIO(frozen_energy_zip)) as original, ZipFile(rebuilt, "w") as archive:
        manifest = []
        for name in original.namelist():
            content = original.read(name)
            checksum = hashlib.sha256(content).hexdigest()
            manifest.append(f"{checksum}  {name.removeprefix('Exemple/')}")
            if name.endswith("quotidien.csv"):
                content += b"\n"
            archive.writestr(name, content)
        archive.writestr("Exemple/SHA256SUMS.txt", "\n".join(manifest))
    with pytest.raises(IngestionError, match=r"SHA-256.*suivi_2026_quotidien\.csv"):
        load_energy_archive(rebuilt.getvalue())
