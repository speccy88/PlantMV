# ruff: noqa: RUF001
"""Course exercise navigation for the local workbench."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.workbench import save_source_snapshot


@dataclass(frozen=True)
class Exercise:
    title: str
    source: str
    mode: str
    reference: str
    actions: tuple[str, ...]


EXERCISES = (
    Exercise(
        "Prétraitement de la chaudière",
        "Chaudiere-BLRB-Detection.xlsx",
        "Séries temporelles",
        "Exercices Prétraitement, pages 10 à 18",
        (
            "Tracer le débit de liqueur noire, sélectionner des points et motiver le rognage.",
            "Grouper les points du plateau de SO₂. Appliquer les bornes et le lissage à l’oxygène.",
            "Dans Synthèse, comparer les corrélations avant et après préparation.",
        ),
    ),
    Exercise(
        "ACP des plaquettes de silicium",
        "Plaquettes de scilicium.xlsx",
        "Diagnostics ACP",
        "Exercices ACP, pages 4 à 11",
        (
            "Sélectionner G1 à G9 dans les données brutes.",
            "Repérer les extrêmes de T² et de SPE, puis créer un groupe pour chacun.",
            "Examiner les contributions et les mesures des capteurs, notamment G6.",
        ),
    ),
    Exercise(
        "Diagnostic de la mesure de SO₂",
        "Chaudiere-BLRB-Detection.xlsx",
        "Séries temporelles",
        "Exercices ACP, pages 14 à 16",
        (
            "Examiner les arrêts avec FIC_LiqueurNoire et créer un groupe pour le plateau de SO₂.",
            "Dans Diagnostics ACP, écarter les colonnes d’équipe du modèle.",
            "Comparer les contributions et les mesures du groupe aux autres observations.",
        ),
    ),
    Exercise(
        "Capteur logiciel de la colonne de distillation",
        "Distillation.xlsx",
        "Diagnostics ACP",
        "Exercices Modélisation prédictive, pages 4 à 13",
        (
            "Sur la feuille Data, examiner les observations dans le graphique T² et SPE.",
            "Dans Modélisation prédictive, choisir xD comme cible et exclure xDcalc.",
            "Comparer les performances sur la validation avant et après réduction du modèle.",
        ),
    ),
    Exercise(
        "Prédiction du SO₂ par PLS et réseau de neurones",
        "Chaudiere-BLRB-Detection.xlsx",
        "Modélisation prédictive",
        "Exercices Modélisation prédictive, page 15",
        (
            "Choisir les données brutes ou l’étape qui précède le rognage de l’événement de SO₂.",
            "Choisir AI_SO2Chem comme cible et comparer les deux méthodes sur la même validation.",
        ),
    ),
    Exercise(
        "Réconciliation du bilan de la turbine",
        "Tubine.xlsx",
        "Séries temporelles",
        "Exercices Modélisation prédictive, pages 17 à 20",
        (
            "Sur la feuille Sheet4, calculer l’écart de bilan à partir des trois débits.",
            "Modéliser cet écart en excluant les deux colonnes de puissance.",
            "Examiner les coefficients et les IVP, réduire le modèle et exporter la correction.",
        ),
    ),
    Exercise(
        "Connexion SQLite et surveillance des échangeurs",
        "SimulationDB.db",
        "Surveillance",
        "Exercices 4-Connexion BD et Monitoring, pages 3 à 9",
        (
            "Tester la connexion et associer les champs de Data et VAR_Description.",
            "Extraire dix jours de mesures à la minute, puis définir la période de référence.",
            "Enregistrer les modèles et les conditions d’alarme, puis démarrer la surveillance.",
        ),
    ),
    Exercise(
        "Rendement de la chaudière de récupération",
        "Chaudiere-BLRB.xlsx",
        "Séries temporelles",
        "Partie 7 – Études de cas, pages 4 à 10",
        (
            "Créer l’indicateur vapeur par débit de liqueur et les trois ratios d’air.",
            "Comparer dans l’ACP les groupes de rendement élevé et faible.",
            "Prédire le rendement en excluant le débit de vapeur et les débits d’air mesurés.",
        ),
    ),
    Exercise(
        "Capteur logiciel du Kappa du lessiveur",
        "Lessiveur - Digester.xlsx",
        "Séries temporelles",
        "Partie 7 – Études de cas, pages 12 à 15",
        (
            "Examiner les valeurs manquantes et l’effet des décalages temporels.",
            "Comparer les régimes dans l’ACP. Modéliser Kappa sur l’ensemble puis par régime.",
        ),
    ),
    Exercise(
        "Diagnostic de la cellule de flottation",
        "Flottation - Détection.xlsx",
        "Diagnostics ACP",
        "Partie 7 – Études de cas, page 17",
        (
            "Repérer le maximum de T² et examiner les contributions des cinq mesures.",
            "Comparer les périodes avant et après le pic sur les séries temporelles.",
        ),
    ),
    Exercise(
        "Qualité du polymère et supervision de y6 et y8",
        "PROC1A dataset.xlsx",
        "Diagnostics ACP",
        "Partie 7 – Études de cas, pages 19 à 21",
        (
            "Choisir les axes qui séparent y6 et y8 et enregistrer un groupe de production.",
            "Refaire l’ACP sur ce groupe, puis entraîner un modèle à deux sorties.",
            "Enregistrer les modèles et rejouer les observations historiques en surveillance.",
        ),
    ),
)


def render_training(
    root: Path, data_dir: Path, activate: Callable[[Path | None, str], None]
) -> None:
    st.title("Exercices de formation")
    exercise = st.selectbox(
        "Exercice ou étude de cas",
        EXERCISES,
        format_func=lambda item: item.title,
        key="course_case",
    )
    st.caption(exercise.reference)
    st.markdown("\n".join(f"{i}. {action}" for i, action in enumerate(exercise.actions, 1)))
    st.write(f"Fichier de l’exercice · `{exercise.source}`")
    sqlite = exercise.source.endswith(".db")
    book = next((p for p in data_dir.rglob(exercise.source) if p.is_file()), None)
    uploaded = None
    if book is None and not sqlite:
        uploaded = st.file_uploader(
            "Classeur de cet exercice",
            type=["xlsx"],
            key=f"course_upload_{exercise.source}",
            help=f"Choisissez votre exemplaire de {exercise.source}.",
        )
    if st.button(
        "Ouvrir l’exercice",
        type="primary",
        disabled=not sqlite and book is None and uploaded is None,
    ):
        try:
            source = None
            if book is not None and not sqlite:
                source = save_source_snapshot(root, book.name, book.read_bytes())
            elif uploaded is not None:
                source = save_source_snapshot(root, uploaded.name, uploaded.getvalue())
            activate(source, exercise.mode)
        except (OSError, PlantEnergyModelerError, ValueError) as exc:
            st.error(str(exc))
    guide = Path(__file__).resolve().parent / "docs" / "EXERCICES_FORMATION.md"
    if guide.is_file():
        with st.expander("Guide des exercices"):
            st.markdown(guide.read_text(encoding="utf-8"))
    comparison = data_dir / "formation" / "Comparatif-PlantMV-EXPLORE.pdf"
    if comparison.is_file():
        st.download_button(
            "Télécharger les captures comparatives EXPLORE et PlantMV (PDF)",
            comparison.read_bytes(),
            file_name=comparison.name,
            mime="application/pdf",
        )
