# ruff: noqa: RUF001
"""Independent numerical and end-to-end checks on synthetic observations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import set_project_source
from plant_energy_modeler.association import review_pair, sensor_coverage
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.project_catalog import create_project
from plant_energy_modeler.study import (
    Dictionary,
    Tag,
    archive_result,
    cohort_key,
    load_dictionary,
    save_dictionary,
    source_folder,
    tag_audit,
)


def example() -> pd.DataFrame:
    rng = np.random.default_rng(340)
    df = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"), index=np.arange(80) * 3)
    df["a"] += 2 * df.c
    df["b"] -= 3 * df.c
    return df


def test_one_cohort_with_ties_missing_and_source_rows() -> None:
    frame = example().round(1)
    frame.loc[6, "a"] = np.inf
    frame.loc[15, "c"] = np.nan
    review = review_pair(frame, "a", "b", ["c", "d"])
    valid = frame.drop(index=[6, 15])
    assert (review.available_pairs, review.common_rows) == (79, 78)
    assert review.points.index.equals(valid.index)
    assert review.raw_spearman == pytest.approx(valid.a.corr(valid.b, method="spearman"))
    assert review.raw_pearson == pytest.approx(valid.a.corr(valid.b))
    precision = np.linalg.inv(valid.corr().to_numpy())
    assert review.partial_pearson == pytest.approx(
        -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])
    )
    for name, residual in [("a", "x_residual"), ("b", "y_residual")]:
        design = np.column_stack([np.ones(len(valid)), valid.c, valid.d])
        res = valid[name] - design @ np.linalg.lstsq(design, valid[name], rcond=None)[0]
        np.testing.assert_allclose(review.points[residual], res, atol=1e-11)
    no_controls = review_pair(valid, "a", "b", [])
    assert no_controls.raw_pearson == pytest.approx(no_controls.partial_pearson)


@pytest.mark.parametrize("bad", ["duplicate", "alias", "singular", "constant", "short", "role"])
def test_undefined_cases_are_rejected(bad: str) -> None:
    df = example()
    if bad == "duplicate":
        df.index = [1] * len(df)
    elif bad == "alias":
        df["d"] = 2 * df.c
    elif bad == "singular":
        df["a"] = 3 * df.c - df.d
    elif bad == "constant":
        df["b"] = 2
    elif bad == "short":
        df = df.head(4)
    elif bad == "role":
        df["d"] = df.a > 0
    with pytest.raises(ValueError):
        review_pair(df, "a", "b", ["c", "d"])


def test_sensor_coverage_tracks_ranks_without_refitting() -> None:
    df = example()
    ref, holdout = df.iloc[:60], df.iloc[60:].copy()
    model = fit_exercise_pca(ref, list(df), 4)
    original = model.model_dump()
    scores = model.project(ref).scores
    holdout.loc[holdout.index[0], "a"] = np.nan
    for k in range(1, 5):
        actual = sensor_coverage(model, k, holdout)
        expected = [100 * sum(ref[c].corr(scores[v]) ** 2 for v in scores.columns[:k]) for c in df]
        np.testing.assert_allclose(actual["Variance représentée (%)"], expected)
        if k == 4:
            assert actual["Paires"].eq(0).all()
        else:
            assert actual.loc[0, "Paires"] == 19
    assert model.model_dump() == original
    with pytest.raises(ValueError):
        sensor_coverage(model, 5)


def test_dictionary_history_and_source_scope(tmp_path: Path) -> None:
    folder = source_folder(tmp_path, "source_1")
    tags = Dictionary(
        tags={"a": Tag(role="Mesure", unit="MW", low=0, high=1), "b": Tag(role="Code")}
    )
    save_dictionary(folder, Dictionary(), tags)
    assert load_dictionary(folder) == tags
    assert not load_dictionary(source_folder(tmp_path, "source_2")).tags
    with pytest.raises(ValueError):
        save_dictionary(folder, Dictionary(), tags)
    with pytest.raises(ValidationError):
        Tag(role="Mesure", low=9, high=8)
    frame = pd.DataFrame({"a": [0, None, 2, np.inf, -1], "b": ["A", None, "A", "B", "C"]})
    row = tag_audit(frame, tags).iloc[0]
    assert row["Présentes"] == 3 and row["Hors limites"] == 2 and row["Absentes ou invalides"] == 2
    assert cohort_key(frame) != cohort_key(frame.iloc[::-1])
    archive = {"note": "A", "version": 1}
    first = archive_result(folder, archive)
    assert first == archive_result(folder, archive)
    assert json.loads(first.read_bytes()) == archive
    assert first != archive_result(folder, {"note": "B"})


def test_application_saves_and_reopens_a_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("PLANTMV_DATA_DIR", str(data))
    project = create_project(tmp_path / "projects", "Test")
    csv = data / "test.csv"
    example().to_csv(csv, index=False)
    set_project_source(project, csv)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    path = Path(__file__).parents[1] / "app.py"

    def open_study() -> AppTest:
        app = AppTest.from_file(str(path), default_timeout=35).run()
        app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
        next(x for x in app.radio if x.label == "Espace de l’analyse").set_value(
            "Études statistiques"
        ).run()
        assert not app.exception and not app.error
        return app

    app = open_study()
    next(x for x in app.radio if x.label == "Outil statistique").set_value("Corrélation").run()
    next(x for x in app.multiselect if x.label == "Variables de contrôle").set_value(["c"]).run()
    next(x for x in app.button if x.label == "Archiver le résultat").click().run()
    assert not app.exception and not app.error
    saved = json.loads(next(project.rglob("resultat-*.json")).read_bytes())
    assert saved["contrôles"] == ["c"] and len(saved["ids"]) == 80
    app = open_study()
    next(x for x in app.radio if x.label == "Outil statistique").set_value("Archives").run()
    assert not app.exception and any(saved["interprétation"] in x.value for x in app.markdown)


def test_tutorial_and_images_match_installed_sections() -> None:
    import re

    from training_view import _DOCS, _FUNCTION_TOPICS, _chapters

    _, sections = _chapters(_DOCS / "PROTOTYPE_WALKTHROUGH.md", subchapters=True)
    assert not set(_FUNCTION_TOPICS).difference(sections)
    for name in _FUNCTION_TOPICS[-7:-1]:
        page = sections[name]
        images = re.findall(r"\((images/guide/[^)]+)\)", page)
        assert images and all((_DOCS / file).is_file() for file in images)


def test_guide_routes_to_event_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.essais_procede import example_frame

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("PLANTMV_DATA_DIR", str(data))
    project = create_project(tmp_path / "projects", "Test")
    csv = data / "test.csv"
    example_frame().to_csv(csv, index=False)
    set_project_source(project, csv)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(path), default_timeout=35).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    next(x for x in app.radio if x.label == "Espace de l’analyse").set_value(
        "Études statistiques"
    ).run()
    next(x for x in app.selectbox if x.label == "Décision à documenter").set_value(
        "Prévoir un événement"
    ).run()
    next(x for x in app.button if x.label == "Ouvrir Essais et événements").click().run()
    assert not app.exception
    assert (
        next(x for x in app.selectbox if x.label == "Analyse des campagnes").value
        == "Prédire un événement"
    )
