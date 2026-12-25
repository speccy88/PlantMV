# ruff: noqa: RUF001
"""Tutorial navigation and exercise launch for the independent training workshop."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from plant_energy_modeler.dataset_library import import_dataset, library_reference
from plant_energy_modeler.dataset_validation import require_dataset
from plant_energy_modeler.errors import PlantEnergyModelerError
from plantmv_ui import language, st

_DOCS = Path(__file__).resolve().parent / "docs"
_EXPLORE = "Formation EXPLORE dans PlantMV"
_FUNCTIONS = "Fonctions de PlantMV"
_ENERGY = "Modèle énergétique dans PlantMV"


@dataclass(frozen=True)
class Exercise:
    title: str
    source: str
    mode: str
    section: str


EXERCISES = (
    Exercise(
        "Prétraitement de la chaudière",
        "Chaudiere-BLRB-Detection.xlsx",
        "Séries temporelles",
        "Prétraitement de la chaudière",
    ),
    Exercise(
        "ACP des plaquettes de silicium",
        "Plaquettes de scilicium.xlsx",
        "Diagnostics ACP",
        "ACP des plaquettes de silicium",
    ),
    Exercise(
        "Diagnostic de la mesure de SO₂",
        "Chaudiere-BLRB-Detection.xlsx",
        "Séries temporelles",
        "Diagnostic de la mesure de SO₂",
    ),
    Exercise(
        "Capteur logiciel de la colonne de distillation",
        "Distillation.xlsx",
        "Diagnostics ACP",
        "Prédire la fraction de distillat",
    ),
    Exercise(
        "Prédiction du SO₂ par PLS et réseau de neurones",
        "Chaudiere-BLRB-Detection.xlsx",
        "Modélisation prédictive",
        "Prédiction du SO₂ par PLS et réseau de neurones",
    ),
    Exercise(
        "Réconciliation du bilan de la turbine",
        "Tubine.xlsx",
        "Séries temporelles",
        "Bilan de la turbine",
    ),
    Exercise(
        "Connexion SQLite et surveillance des échangeurs",
        "SimulationDB.db",
        "Surveillance",
        "Connexion SQLite et surveillance du réseau d’échangeurs",
    ),
    Exercise(
        "Rendement de la chaudière de récupération",
        "Chaudiere-BLRB.xlsx",
        "Séries temporelles",
        "Rendement de production de vapeur, p. 4 à 10",
    ),
    Exercise(
        "Capteur logiciel du Kappa du lessiveur",
        "Lessiveur - Digester.xlsx",
        "Séries temporelles",
        "Lessiveur et Kappa, p. 12 à 15",
    ),
    Exercise(
        "Diagnostic de la cellule de flottation",
        "Flottation - Détection.xlsx",
        "Diagnostics ACP",
        "Instabilité de la cellule de flottation, p. 17",
    ),
    Exercise(
        "Qualité du polymère et supervision de y6 et y8",
        "PROC1A dataset.xlsx",
        "Diagnostics ACP",
        "Qualité du polymère, p. 19 à 21",
    ),
    Exercise(
        "Calcul des composantes principales sur trois variables",
        "Exercise_eigenvalues.xlsx",
        "Diagnostics ACP",
        "Exemple numérique de la partie 4",
    ),
)


# The topic names are also the section titles in the general PlantMV guide.
_FUNCTION_TOPICS = (
    "Créer et rouvrir un projet",
    "Créer plusieurs analyses à partir d’une source commune",
    "Organiser les feuilles de travail d’une analyse",
    "Séries temporelles",
    "Choisir les graphiques et les courbes d’une grille temporelle",
    "Superposer cinq débits de la chaudière",
    "Groupes et filtres communs aux vues d’une analyse",
    "Nuage de points X/Y et diagramme de quartiles",
    "Matrice de corrélation de toutes les variables du projet",
    "Corrélations par variable de référence",
    "Statistiques des variables",
    "Analyse en composantes principales",
    "Mener une investigation avec les diagnostics ACP",
    "Prétraitement et comparaison des données",
    "Lisser une mesure et comparer l’aperçu",
    "Régression tabulaire et prévision de séries temporelles",
    "Prévisions saisonnières, régressions sur retards et Granite TTM",
    "Prévoir une cible à partir des mesures du procédé",
    "Surveiller les écarts à une référence de fonctionnement sain",
    "Reconstituer un capteur pendant une panne simulée",
    "Études statistiques et dictionnaire des mesures",
    "Variance représentée par capteur",
    "Comparer des campagnes et évaluer les alarmes",
    "Références des drapeaux et exclusions",
    "Validation et interprétation des résultats énergétiques",
    "Examiner une régression OLS",
    "Artefacts à conserver",
)


def _chapters(path: Path, *, subchapters: bool = False) -> tuple[str, dict[str, str]]:
    """Keep the in-app instructions and the printable Markdown guides in sync."""
    markdown = path.read_text(encoding="utf-8")
    heading = r"^#{2,3} (.+)$" if subchapters else r"^## (.+)$"
    intro, *chapters = re.split(heading, markdown, flags=re.MULTILINE)
    if intro.startswith("# "):
        intro = intro.partition("\n")[2]
    return intro.strip(), dict(zip(chapters[::2], chapters[1::2], strict=True))


def _launch_exercise(
    exercise: Exercise, root: Path, data_dir: Path, activate: Callable[[Path | None, str], None]
) -> None:
    sqlite = exercise.source.endswith(".db")
    book = next((p for p in data_dir.rglob(exercise.source) if p.is_file()), None)
    uploaded = None
    if book is None:
        uploaded = st.file_uploader(
            "Base SQLite de cet exercice" if sqlite else "Classeur de cet exercice",
            type=["db", "sqlite", "sqlite3"] if sqlite else ["xlsx"],
            key=f"course_upload_{exercise.source}",
            help=f"Choisissez votre exemplaire de {exercise.source}.",
        )
    if st.button(
        "Ouvrir dans l’atelier de formation",
        type="primary",
        disabled=book is None and uploaded is None,
        key="course_open",
    ):
        try:
            source = None
            if book is not None:
                source = (
                    book
                    if library_reference(book)
                    else import_dataset(book.name, book.read_bytes())
                )
                require_dataset(source)
            elif uploaded is not None:
                source = import_dataset(uploaded.name, uploaded.getvalue())
            activate(source, exercise.mode)
        except (OSError, PlantEnergyModelerError, ValueError) as exc:
            st.error(str(exc))


def _choose(
    label: str, choices: Sequence[str], field: str, widget: str, *, horizontal: bool = False
) -> str:
    # The tutorial widgets are unmounted while the user works in the training workshop.
    navigation = st.session_state.setdefault("tutorial_navigation", {})
    if st.session_state.get(widget) not in choices:
        saved = navigation.get(field)
        st.session_state[widget] = saved if saved in choices else choices[0]
    if horizontal:
        choice = st.radio(label, choices, index=None, key=widget, horizontal=True)
    else:
        choice = st.selectbox(label, choices, index=None, key=widget)
    selected = choice if choice is not None else choices[0]
    navigation[field] = selected
    return selected


def _show_training_text(text: str) -> None:
    start = 0
    for image in re.finditer(
        r"^!\[([^\]\n]+)\]\((images/(?:guide/)?[\w.-]+\.png)\)$", text, re.MULTILINE
    ):
        if paragraph := text[start : image.start()].strip():
            st.markdown(paragraph)
        st.image(_DOCS / image[2], caption=image[1], width="stretch", output_format="PNG")
        start = image.end()
    if paragraph := text[start:].strip():
        st.markdown(paragraph)


def render_training(
    root: Path, data_dir: Path, activate: Callable[[Path | None, str], None]
) -> None:
    st.title("Tutoriel")
    track = _choose(
        "Parcours", [_EXPLORE, _FUNCTIONS, _ENERGY], "track", "tutorial_track", horizontal=True
    )
    if language() == "en":
        _, sections = _chapters(_DOCS.parent / "README.md")
        if track == _EXPLORE:
            exercises = {item.title: item for item in EXERCISES}
            name = _choose("Exercise or case study", list(exercises), "exercise", "course_case")
            exercise = exercises[name]
            st.caption("The training workshop is temporary and separate from your project.")
            _launch_exercise(exercise, root, data_dir, activate)
        options = list(sections)
        if track == _ENERGY:
            options = [
                title
                for title in options
                if title
                in (
                    "Energy analysis",
                    "Regression diagnostics",
                    "Frozen energy model",
                    "Worked plant studies",
                    "Operations and troubleshooting",
                )
            ]
        topic = _choose("Guide section", options, "english_topic", "english_topic_selector")
        if topic == "Principal component analysis" and track == _FUNCTIONS:
            diagnostic = Exercise(topic, "diagnostics_acp.csv", "Diagnostics ACP", topic)
            _launch_exercise(diagnostic, root, _DOCS.parent / "examples" / "fixtures", activate)
        _show_training_text(sections[topic].replace("](docs/images/", "](images/"))
        return
    if track == _FUNCTIONS:
        _, sections = _chapters(_DOCS / "PROTOTYPE_WALKTHROUGH.md", subchapters=True)
        topic = _choose("Fonction à consulter", _FUNCTION_TOPICS, "function", "tutorial_function")
        if topic == "Mener une investigation avec les diagnostics ACP":
            exercise = Exercise(topic, "diagnostics_acp.csv", "Diagnostics ACP", topic)
            _launch_exercise(exercise, root, _DOCS.parent / "examples" / "fixtures", activate)
        _show_training_text(sections[topic])
        return
    if track == _ENERGY:
        intro, chapters = _chapters(_DOCS / "TUTORIEL_MODELE_ENERGETIQUE.md")
        if intro:
            st.markdown(intro)
        if chapters:
            chapter = _choose(
                "Chapitre du modèle énergétique", list(chapters), "energy", "tutorial_energy"
            )
            st.markdown(chapters[chapter])
        return

    _, sections = _chapters(_DOCS / "EXERCICES_FORMATION.md", subchapters=True)
    exercises = {item.title: item for item in EXERCISES}
    name = _choose("Exercice ou étude de cas", list(exercises), "exercise", "course_case")
    exercise = exercises[name]
    st.caption("Les exercices utilisent un atelier temporaire propre à cette fenêtre.")
    _launch_exercise(exercise, root, data_dir, activate)
    _show_training_text(sections[exercise.section])
    with st.expander("Utiliser les données et les sélections dans l’atelier"):
        st.markdown(sections["Ouvrir un exercice"])
    comparison = data_dir / "formation" / "Comparatif-PlantMV-EXPLORE.pdf"
    if comparison.is_file():
        st.download_button(
            "Télécharger les captures comparatives EXPLORE et PlantMV (PDF)",
            comparison.read_bytes(),
            file_name=comparison.name,
            mime="application/pdf",
        )
