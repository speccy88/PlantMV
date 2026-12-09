# ruff: noqa: RUF001
"""Regressions for exercising a course workflow on a project without an energy recipe."""

import re
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view, sheet_key, sheet_kind

from plant_energy_modeler.dataset_library import data_directory
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.live_preparation import live_preparation_reader
from plant_energy_modeler.preprocessing import FixedLimits, SelectionTrim
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_live_window_uses_snapshot_dates_for_manual_exclusions() -> None:
    source = pd.DataFrame({"Time": pd.date_range("2020-01-01", periods=3), "A": [4, 5, 6]})
    next_window = pd.DataFrame({"Time": pd.date_range("2020-01-02", periods=3), "A": [5, 6, 7]})
    reader = live_preparation_reader(
        lambda: next_window,
        source,
        [
            SelectionTrim(rows=[1], reason="Arrêt du 2 janvier"),
            FixedLimits(variable="A", upper=6, reason="Plage du capteur"),
        ],
    )
    assert reader()["A"].tolist() == [6]


def test_prior_preparation_stage_keeps_the_later_recipe(tmp_path: Path, monkeypatch) -> None:
    source = save_source_snapshot(tmp_path, "mesures.csv", b"X,Y\n1,5\n2,7\n3,6\n4,8\n")
    key = observation_source_key(source, None, None)
    steps = [
        FixedLimits(variable="X", lower=2, reason="Plage"),
        SelectionTrim(rows=[2], reason="Pic"),
    ]
    save_observation_groups(tmp_path, key, ObservationGroups(steps=steps))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "ACP")
    key = sheet_key(app, key)
    app.radio(key=f"exploration_stage_{key}").set_value("Étape intermédiaire").run()
    assert not app.exception
    assert app.selectbox(key=f"intermediate_step_{key}").value == 1
    assert app.metric[0].value == "3"
    app.radio(key=f"exploration_stage_{key}").set_value("Préparées").run()
    assert not app.exception
    assert app.metric[0].value == "2"


def test_live_cell_trim_preserves_other_sensors_at_same_timestamp() -> None:
    source = pd.DataFrame({"Time": pd.date_range("2023-01-01", periods=3), "A": [1, 2, 3]})
    fresh = source.iloc[1:].assign(B=[4, 5]).reset_index(drop=True)
    read = live_preparation_reader(
        lambda: fresh, source, [SelectionTrim(rows=[1], variable="A", reason="Capteur invalide")]
    )
    result = read()
    assert pd.isna(result.iloc[0]["A"])
    assert result["B"].tolist() == [4, 5]


def test_tutorial_route_launches_an_isolated_exercise_and_can_resume(tmp_path, monkeypatch):
    import streamlit as st

    from plant_energy_modeler.analysis_catalog import get_project_source, set_project_source

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    import training_view

    normal = tmp_path / "Projet actif"
    source = save_source_snapshot(normal, "prod.csv", b"Time,A\n2025-01-01,12\n2025-01-02,26\n")
    set_project_source(normal, source)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(normal))
    snapshot = {p: p.read_bytes() for p in normal.rglob("*") if p.is_file()}

    def sample_lesson(root, data_dir, activate):
        st.title("Tutoriel")
        st.session_state["tutorial_navigation"] = {"exercise": "Capteur"}
        if st.button("Pratiquer"):
            sample = save_source_snapshot(
                root, "cours.csv", b"Time,A\n2025-05-01,34\n2025-05-02,52\n"
            )
            activate(sample, "Séries temporelles")

    monkeypatch.setattr(training_view, "render_training", sample_lesson)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
    app.query_params["vue"] = "tutoriel"
    app.run()
    assert not app.exception
    assert [title.value for title in app.title] == ["Tutoriel"]
    assert not app.radio
    workshop = Path(app.session_state["active_project_root"])
    assert workshop != normal and not workshop.is_relative_to(normal)
    next(b for b in app.button if b.label == "Pratiquer").click().run()
    assert not app.exception
    assert get_project_source(workshop).name.startswith("cours-")
    assert sheet_kind(app) == "grid"
    next(b for b in app.button if b.label == "Retour au tutoriel").click().run()
    assert app.session_state["tutorial_navigation"] == {"exercise": "Capteur"}
    next(b for b in app.button if b.label == "Reprendre l’atelier").click().run()
    assert not app.exception and Path(app.session_state["active_project_root"]) == workshop
    assert get_project_source(normal) == source
    assert {p: p.read_bytes() for p in normal.rglob("*") if p.is_file()} == snapshot


def _tutorial_app(workshop: Path, dataset_dir: Path) -> AppTest:
    import textwrap

    return AppTest.from_string(
        textwrap.dedent(
            f"""
            import sys
            from pathlib import Path
            import streamlit as st
            sys.path.insert(0, {str(Path(__file__).parents[1])!r})
            from training_view import render_training

            def activate(source, mode):
                st.session_state["activation"] = (source, mode)

            if not st.checkbox("Afficher le travail pratique", key="practice"):
                render_training(Path({str(workshop)!r}), Path({str(dataset_dir)!r}), activate)
            """
        ),
        default_timeout=30,
    ).run()


def test_tutorial_exercises_launch_in_the_workshop_and_keep_their_instructions(
    tmp_path: Path,
) -> None:
    from io import BytesIO

    source_dir, workshop = tmp_path / "formation", tmp_path / "atelier"
    source_dir.mkdir()
    workbook = BytesIO()
    data = pd.DataFrame({"DateTime": ["2001-01-01"], "G1": [6], "G2": [10]})
    data.to_excel(workbook, index=False, sheet_name="Wafer data")
    book = source_dir / "Plaquettes de scilicium.xlsx"
    book.write_bytes(workbook.getvalue())
    app = _tutorial_app(workshop, source_dir)
    assert not app.exception and not workshop.exists()
    selector = app.selectbox(key="course_case")
    assert len(selector.options) == 12
    for case in selector.options:
        app.selectbox(key="course_case").set_value(case).run()
        assert not app.error and not app.exception
        assert any(
            ("p. " in md.value and ".xlsx" in md.value) or "SimulationDB.db" in md.value
            for md in app.markdown
        )
    assert not workshop.exists()

    case = "ACP des plaquettes de silicium"
    app.selectbox(key="course_case").set_value(case).run()
    assert any("03 h 10" in item.value and "G6" in item.value for item in app.markdown)
    app.button(key="course_open").click().run()
    source, mode = app.session_state["activation"]
    assert source.parent == data_directory() and source.read_bytes() == book.read_bytes()
    assert mode == "Diagnostics ACP"
    app.checkbox(key="practice").check().run()
    app.checkbox(key="practice").uncheck().run()
    assert app.selectbox(key="course_case").value == case

    app.selectbox(key="course_case").set_value(
        "Connexion SQLite et surveillance des échangeurs"
    ).run()
    assert app.button(key="course_open").disabled
    assert app.file_uploader[0].label == "Base SQLite de cet exercice"


def test_tutorial_displays_each_function_and_energy_chapter_without_changing_sources(
    tmp_path: Path,
) -> None:
    source_dir, workshop = tmp_path / "datasets", tmp_path / "atelier"
    app = _tutorial_app(workshop, source_dir)
    assert app.button(key="course_open").disabled
    app.radio(key="tutorial_track").set_value("Fonctions de PlantMV").run()
    guide = Path(__file__).parents[1] / "docs" / "PROTOTYPE_WALKTHROUGH.md"
    guide_text = guide.read_text(encoding="utf-8")
    for topic in app.selectbox(key="tutorial_function").options:
        app.selectbox(key="tutorial_function").set_value(topic).run()
        assert not app.exception and any(item.value.strip() for item in app.markdown)
        after_heading = guide_text.split(f"## {topic}\n", 1)[1]
        chapter_text = re.split(r"(?m)^#{2,3} ", after_heading, maxsplit=1)[0]
        image_references = re.findall(r"^!\[([^\]]+)\]\((images/[^)]+)\)$", chapter_text, re.M)
        assert [img.caption for entry in app.get("image") for img in entry.proto.imgs] == [
            caption for caption, _ in image_references
        ]
        assert all((guide.parent / path).is_file() for _, path in image_references)
    app.radio(key="tutorial_track").set_value("Modèle énergétique dans PlantMV").run()
    select = app.selectbox(key="tutorial_energy")
    assert len(select.options) >= 4
    for chapter in select.options:
        app.selectbox(key="tutorial_energy").set_value(chapter).run()
        assert not app.exception and not app.error
        guide = Path(__file__).parents[1] / "docs" / "TUTORIEL_MODELE_ENERGETIQUE.md"
        section = guide.read_text(encoding="utf-8").split(f"## {chapter}\n")[1].split("\n## ")[0]
        assert any(item.value == section.strip() for item in app.markdown)
    app.radio(key="tutorial_track").set_value("Formation EXPLORE dans PlantMV").run()
    # When the course workbook is not installed the file supplied for this exercise is used.
    from io import BytesIO

    source = BytesIO()
    pd.DataFrame({"Time": ["2015-01-01"], "AI_SO2Chem": [8.1]}).to_excel(source, index=False)
    app.file_uploader[0].upload(
        "chaudiere-personnelle.xlsx",
        source.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert not app.button(key="course_open").disabled and not workshop.exists()
    app.button(key="course_open").click().run()
    stored, mode = app.session_state["activation"]
    assert stored.parent == data_directory() and stored.read_bytes() == source.getvalue()
    assert mode == "Séries temporelles"
