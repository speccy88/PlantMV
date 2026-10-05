"""Import local vérifié et rejeu isolé de l'étude; aucune connexion réseau ou PI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
EXP = "essais_site_entier_2026-10-05"
BUNDLE = PRIVATE / "bundle"
ZIP_SHA256 = "f5f84428387fd0efc3a2d6418992ff82b0a11ae4a7c09288d1ff1cca307c9bdf"
PACKAGE_MANIFEST_SHA256 = "a09e396f5b94deabe57f0216b3b8cb53b07bf9d3681d32d60310c61be8979dad"
ATOL = 1e-9
RTOL = 1e-10
CSV_OUTPUTS = (
    "table_horaire/quotidien_2025_complet_par_variable.csv",
    "resultats/table_analytique.csv",
    "resultats/classement_essais.csv",
    "resultats/predictions_validation_tous_essais.csv",
    "resultats/finalistes_metrics.csv",
    "resultats/finalistes_comparaison_commune.csv",
    "resultats/predictions_finalistes.csv",
    "resultats/coefficients_finalistes.csv",
    "resultats/masques_finalistes.csv",
    "resultats/exclusions_finalistes.csv",
    "resultats/performance_par_regime.csv",
    "resultats/diagnostics_points_apprentissage.csv",
    "resultats/periodes_erreurs_apprentissage.csv",
    "resultats/coefficients_intervalles_HAC.csv",
    "resultats/cusum_residus_diagnostic.csv",
    "resultats/incertitude_biais_predictif.csv",
    "table_horaire/weekly/metriques_hebdomadaires.csv",
    "table_horaire/weekly/predictions_hebdomadaires.csv",
    "table_horaire/weekly/coefficients_hebdomadaires.csv",
    "table_horaire/weekly/couverture_hebdomadaire.csv",
    "table_horaire/weekly/masques_quotidiens_vers_semaines.csv",
    "table_horaire/weekly/motifs_exclusions.csv",
    "table_horaire/weekly/validation_concatenee.csv",
    "audit_historique/daily_report_3x_predictions.csv",
    "audit_historique/daily_report_3x_holdout75_25_predictions.csv",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_relative(name: str) -> Path:
    """Même règle sous Windows et POSIX, y compris les alias de chemins Windows."""
    pure = PurePosixPath(name)
    if not name or "\\" in name or ":" in name or pure.is_absolute():
        raise ValueError(f"Chemin interdit : {name!r}")
    parts = name.split("/")
    if any(p in ("", ".", "..") or p.endswith((" ", ".")) for p in parts):
        raise ValueError(f"Chemin non canonique : {name!r}")
    for part in parts:
        if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part.split(".")[0], re.I):
            raise ValueError(f"Nom Windows réservé : {name!r}")
    return Path(*parts)


def verify_manifest(root: Path, *, raw_only: bool = False, official: bool = False) -> int:
    extra = {"manifest_paquet.json"}
    if official:
        # Le paquet historique ajoute ces deux fichiers après avoir listé ses 205 entrées.
        for name, digest in {
            "MANIFEST_PAQUET.json": PACKAGE_MANIFEST_SHA256,
            "START_HERE.md": "c3fd7b6f984b1f8791db61d4334c31fb0730b2b63f328458449d7c7f54ccdf36",
        }.items():
            if sha256(root / name) != digest:
                raise ValueError(f"Fichier racine du paquet modifié : {name}")
            extra.add(name.casefold())
    entries = read_json(root / "MANIFEST_PAQUET.json")["files"]
    seen: set[str] = set()
    count = 0
    for entry in entries:
        rel = safe_relative(entry["path"])
        key = rel.as_posix().casefold()
        if key in seen:
            raise ValueError("Doublon dans le manifeste")
        seen.add(key)
        if raw_only and not entry["path"].startswith("model/"):
            continue
        target = root / rel
        if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
            raise ValueError("Source hors du dossier autorisé")
        if target.stat().st_size != entry["bytes"] or sha256(target) != entry["sha256"]:
            raise ValueError(f"Intégrité incorrecte : {entry['path']}")
        count += 1
    if not raw_only:
        actual = {p.relative_to(root).as_posix().casefold() for p in root.rglob("*") if p.is_file()}
        if actual != seen | extra:
            raise ValueError("Le contenu ne correspond pas exactement au manifeste")
    return count


def verify_snapshot() -> int:
    entries = read_json(HERE / "snapshot_manifest.json")["files"]
    for entry in entries:
        path = HERE / "snapshot" / safe_relative(entry["path"])
        if sha256(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Instantané modifié : {entry['path']}")
    actual = {
        p.relative_to(HERE / "snapshot").as_posix()
        for p in (HERE / "snapshot").rglob("*")
        if p.is_file()
    }
    if actual != {entry["path"] for entry in entries}:
        raise ValueError("Fichier supplémentaire dans l'instantané")
    if (HERE / "requirements.txt").read_bytes() != (
        HERE / "snapshot" / EXP / "requirements.txt"
    ).read_bytes():
        raise ValueError("Les deux copies de requirements.txt diffèrent")
    return len(entries)


def extract_archive(archive: Path, destination: Path, expected_sha: str) -> int:
    """Valide tous les noms avant d'écrire; refuse tout écrasement."""
    if destination.exists():
        raise FileExistsError("Destination déjà présente; aucun écrasement autorisé")
    if sha256(archive) != expected_sha:
        raise ValueError("Le SHA-256 du ZIP ne correspond pas au paquet attendu")
    with zipfile.ZipFile(archive) as zipped:
        names: set[str] = set()
        members = []
        for info in zipped.infolist():
            rel = safe_relative(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16) or info.is_dir():
                raise ValueError("Lien ou entrée de répertoire inattendue")
            key = rel.as_posix().casefold()
            if key in names:
                raise ValueError("Doublon ZIP, y compris différences de casse")
            names.add(key)
            members.append((info, rel))
        destination.mkdir(parents=True)
        for info, rel in members:
            target = destination / rel
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Extraction hors destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return verify_manifest(destination, official=expected_sha == ZIP_SHA256)


def compare_csv(reference: Path, actual: Path) -> dict[str, Any]:
    """Compare ordre, colonnes, toutes cellules; n'écrit aucune observation au reçu."""
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        left = list(csv.reader(stream))
    with actual.open(encoding="utf-8-sig", newline="") as stream:
        right = list(csv.reader(stream))
    if len(left) != len(right) or not left or left[0] != right[0]:
        raise AssertionError(f"Structure différente : {reference.name}")
    max_abs = 0.0
    for row_number, (row_a, row_b) in enumerate(zip(left[1:], right[1:], strict=True), 2):
        if len(row_a) != len(row_b):
            raise AssertionError(f"Nombre de colonnes différent : ligne {row_number}")
        for column, (a, b) in enumerate(zip(row_a, row_b, strict=True), 1):
            if a == b:
                continue
            try:
                x, y = float(a), float(b)
            except ValueError:
                equal = False
            else:
                equal = (math.isnan(x) and math.isnan(y)) or math.isclose(
                    x, y, abs_tol=ATOL, rel_tol=RTOL
                )
                if math.isfinite(x) and math.isfinite(y):
                    max_abs = max(max_abs, abs(x - y))
            if not equal:
                raise AssertionError(
                    f"Divergence : {reference.name}, ligne {row_number}, colonne {column}"
                )
    return {"status": "PASS", "rows": len(left) - 1, "max_abs_numeric_difference": max_abs}


def require_environment() -> dict[str, str]:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Utiliser Python 3.12 dans un environnement séparé de PlantMV")
    versions = {}
    for line in (HERE / "requirements.txt").read_text().splitlines():
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"Version de {name} : attendue {expected}, trouvée {actual}")
        versions[name] = actual
    return versions


def replay() -> Path:
    versions = require_environment()
    verify_snapshot()
    verify_manifest(BUNDLE, official=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    run = PRIVATE / "runs" / stamp
    run.mkdir(parents=True)
    # Ces sorties ne sont PAS copiées : leur présence prouve une régénération.
    fresh = {f"{EXP}/{name}" for name in CSV_OUTPUTS}
    fresh.add(f"{EXP}/audit_historique/qa_report.json")
    fresh.add(f"{EXP}/audit_historique/qa_checks.csv")
    for source in BUNDLE.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(BUNDLE)
        if relative.as_posix() in fresh:
            continue
        dest = run / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    for source in (HERE / "snapshot").rglob("*"):
        if source.is_file():
            dest = run / source.relative_to(HERE / "snapshot")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    steps = ["REJOUER.py", "identite_sources/inspect_sources.py"]
    for index, step in enumerate(steps, 1):
        print(f"Exécution {step}; journal privé dans {run.name}", flush=True)
        with (run / f"replay_{index}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-X", "utf8", str(run / EXP / step)],
                cwd=run,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    comparisons = {name: compare_csv(BUNDLE / EXP / name, run / EXP / name) for name in CSV_OUTPUTS}
    qa = read_json(run / EXP / "audit_historique/qa_report.json")
    if len(qa["checks"]) != 19 or any(c["status"] != "PASS" for c in qa["checks"]):
        raise AssertionError("Les 19 contrôles scientifiques ne sont pas tous PASS")
    # Les sorties de l'audit d'identité contiennent des valeurs privées; seule la
    # parité de leurs octets est portée au reçu (pas les valeurs ni les chemins locaux).
    identity = {}
    for name in ("target_source_summary.json", "cache_overlap.json"):
        equal = sha256(BUNDLE / EXP / "identite_sources" / name) == sha256(
            run / EXP / "identite_sources" / name
        )
        if not equal:
            raise AssertionError(f"Audit d'identité différent : {name}")
        identity[name] = "PASS"
    receipt = {
        "status": "PASS",
        "timestamp_utc": stamp,
        "archive_sha256": ZIP_SHA256,
        "snapshot_manifest_sha256": sha256(HERE / "snapshot_manifest.json"),
        "runner_sha256": sha256(Path(__file__)),
        "python": sys.version.split()[0],
        "dependencies": versions,
        "network_or_PI_requested_by_runner": False,
        "abs_tolerance": ATOL,
        "relative_tolerance": RTOL,
        "csv_comparisons": comparisons,
        "identity_audit": identity,
        "unchanged_raw_source_files": verify_manifest(run, raw_only=True, official=True),
        "qa_pass": len(qa["checks"]),
        "qa_fail": 0,
        "checks": [{"check": c["check"], "status": c["status"]} for c in qa["checks"]],
        "html_browser_visual_qa": "NOT_PERFORMED",
    }
    # Aucun export automatique dans Git : un humain/agent doit examiner le reçu.
    path = run / "verification.json"
    write_json(path, receipt)
    print(f"PASS : {len(comparisons)} CSV, 2 audits d'identité, 19 contrôles QA.\n{path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="Importer le ZIP privé exact, sans écrasement")
    imp.add_argument("archive", type=Path)
    sub.add_parser("check", help="Vérifier les empreintes; aucune dépendance scientifique")
    sub.add_parser("replay", help="Rejouer puis comparer dans un nouveau dossier ignoré")
    args = parser.parse_args()
    if args.command == "import":
        count = extract_archive(args.archive.resolve(), BUNDLE, ZIP_SHA256)
        print(f"PASS : {count} fichiers manifestés importés dans private/bundle")
    elif args.command == "check":
        print(f"Instantané : {verify_snapshot()} fichiers intègres")
        if BUNDLE.exists():
            print(f"Paquet privé : {verify_manifest(BUNDLE, official=True)} fichiers intègres")
        else:
            print("Paquet privé absent : importer le ZIP avant de rejouer les calculs")
    else:
        replay()


if __name__ == "__main__":
    main()
