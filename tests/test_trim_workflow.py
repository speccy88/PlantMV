# ruff: noqa: RUF001
"""End-to-end identity of trim rules, projected source rows and training illustrations."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet, open_sheet
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_source_snapshot,
)

_ROOT = Path(__file__).parents[1]


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def _clean(app):
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def _open():
    app = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=45).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    _clean(app)
    return app


def _set(app, widgets, label, value):
    _widget(getattr(app, widgets), label).set_value(value).run()
    _clean(app)


def _by_caption(app, label, text):
    widget = _widget(app.selectbox, label)
    index = next(i for i, opt in enumerate(widget.options) if text in opt)
    widget.select_index(index).run()
    _clean(app)


def _click(app, label):
    _widget(app.button, label).click().run()
    _clean(app)


def _array(data):
    if isinstance(data, dict):
        values = np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"])
        return (
            values.reshape(tuple(map(int, data["shape"].split(",")))) if "shape" in data else values
        )
    return data


def _points(app):
    points = {}
    traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    for trace in traces:
        custom = trace.get("customdata")
        if custom is None:
            continue
        for row, x, y in zip(_array(custom), _array(trace["x"]), _array(trace["y"]), strict=True):
            points[int(row[0])] = (x, y)
    return points


def _lasso(app, ids):
    assert set(ids).issubset(_points(app))
    states = app._tree.get_widget_states()
    states.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps(
            {
                "selection": {
                    "points": [{"customdata": [i]} for i in ids],
                    "lasso": [{"x": [], "y": []}],
                }
            }
        ),
    )
    app._run(states)
    _clean(app)


def _stage(app, name, reason=None):
    _set(app, "radio", "Données à afficher", name)
    if reason is not None:
        _by_caption(app, "Étape de préparation à analyser", reason)


def _prepare(app, family="Rognage"):
    _set(app, "radio", "Espace de l’analyse", "Prétraitement")
    _set(app, "radio", "Rubrique de prétraitement", family)


def _back(app):
    _click(app, "Revenir à la feuille")


def _rule(app, reason):
    _prepare(app)
    _by_caption(app, "Rognage à modifier", reason)


def test_frozen_group_and_lasso_trims_preserve_source_and_stage_identities(tmp_path, monkeypatch):
    rows = np.arange(18)
    frame = pd.DataFrame(
        {
            "Lot": [f"L{i}" for i in rows],
            "Time": pd.date_range("2025-07-01", periods=len(rows), freq="h"),
            "Pression": 4 + np.sin(rows),
            "Vapeur": 10 + rows,
            "Air": 2 + (rows % 3),
        }
    )
    source = save_source_snapshot(tmp_path, "Lots.parquet", frame.to_parquet(index=False))
    original_source = source.read_bytes()
    create_analysis(tmp_path, "Témoin", source=source)
    study = create_analysis(tmp_path, "Conduite", source=source)
    key = analysis_observation_key(study, observation_source_key(source, None, None))
    root = study.workspace_root(tmp_path)
    # Install an actual pre-identity document, including a non-trim between rules.
    manifest = root / "exploration" / f"{key}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "0.1",
                "groups": [{"name": "Maintenance", "color": "#3978ac", "rows": [3, 5]}],
                "steps": [
                    {"kind": "selection", "rows": [1], "reason": "Historique"},
                    {
                        "kind": "calculated",
                        "operation": "difference",
                        "name": "Différence",
                        "reference": "Vapeur",
                        "operands": ["Air"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    old_rule_id = load_observation_groups(root, key).steps[0].trim_id
    pca = create_sheet(root, "Scores", "pca")
    diagnostics = create_sheet(root, "Diagnostics", "diagnostics")
    data = create_sheet(root, "Observations", "data")
    open_sheet(root, pca.id)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    all_rows = set(rows.tolist())
    _prepare(app)
    _set(app, "selectbox", "Opération", "Rognage par groupe")
    _set(app, "multiselect", "Groupes à rogner", ["Maintenance"])
    _widget(app.text_input, "Motif du rognage").set_value("Arrêt du four")
    _click(app, "Ajouter le rognage")
    _back(app)
    assert set(_points(app)) == all_rows - {1, 3, 5}

    # The group subsequently grows in the raw data. The existing rule must not grow with it.
    _stage(app, "Brutes")
    _lasso(app, [8])
    _set(app, "selectbox", "Groupe à modifier", "Maintenance")
    _widget(app.checkbox, "Ajouter la sélection à ce groupe").set_value(True)
    _click(app, "Enregistrer le groupe")
    assert load_observation_groups(root, key).groups[0].rows == [3, 5, 8]
    _stage(app, "Préparées")
    assert set(_points(app)) == all_rows - {1, 3, 5}

    _lasso(app, [6])
    _prepare(app)
    _set(app, "selectbox", "Opération", "Rognage de la sélection")
    _set(app, "radio", "Traitement des observations", "Masquer les cellules de certaines variables")
    _set(app, "multiselect", "Variables à masquer", ["Pression"])
    _widget(app.text_input, "Motif du rognage").set_value("Sonde en dérive")
    _click(app, "Ajouter le rognage")
    _back(app)
    prefix_rows = all_rows - {1, 3, 5, 6}
    assert set(_points(app)) == prefix_rows
    _lasso(app, [9])
    _prepare(app)
    _set(app, "radio", "Traitement des observations", "Retirer les lignes entières")
    _widget(app.text_input, "Motif du rognage").set_value("Arrêt ultérieur")
    _click(app, "Ajouter le rognage")
    _back(app)
    assert set(_points(app)) == prefix_rows - {9}
    _prepare(app, "Autres transformations")
    _set(app, "selectbox", "Opération", "Variable calculée")
    _widget(app.text_input, "Nom de la variable calculée").set_value("Ratio ultérieur")
    _widget(app.selectbox, "Numérateur").set_value("Pression")
    _widget(app.selectbox, "Dénominateur").set_value("Air")
    _click(app, "Ajouter la variable calculée")
    _back(app)

    # Four operations but only three trims precede this boundary.
    _stage(app, "Étape intermédiaire", "Sonde en dérive")
    coordinates = _points(app)
    assert set(coordinates) == prefix_rows
    np.testing.assert_allclose(np.mean(list(coordinates.values()), axis=0), [0, 0], atol=1e-12)
    _set(app, "selectbox", "Feuille active", diagnostics.id)
    _stage(app, "Étape intermédiaire", "Sonde en dérive")
    assert set(_points(app)) == prefix_rows
    assert any(
        f"Référence ajustée sur {len(prefix_rows)} observations complètes" in c.value
        for c in app.caption
    )
    _set(app, "selectbox", "Feuille active", data.id)
    _stage(app, "Étape intermédiaire", "Sonde en dérive")
    table = next(d.value for d in app.dataframe if {"Groupe", "Lot"} <= set(d.value)).set_index(
        "Lot"
    )
    assert set(table.index) == {f"L{i}" for i in all_rows - {1, 3, 5}}
    assert "Ratio ultérieur" not in table
    assert pd.isna(table.loc["L6", "Pression"]) and table.loc["L6", "Vapeur"] == 16
    assert table.loc["L8", "Groupe"] == "Maintenance"
    assert table.loc["L8", "Différence"] == frame.loc[8, "Vapeur"] - frame.loc[8, "Air"]

    # The management sheet changes the shared rules while the other two sheets keep a bookmark.
    _set(app, "selectbox", "Feuille active", pca.id)
    _stage(app, "Préparées")
    _rule(app, "Arrêt du four")
    _click(app, "Désactiver le rognage")
    _back(app)
    assert set(_points(app)) == all_rows - {1, 6, 9}
    _rule(app, "Arrêt du four")
    _click(app, "Réactiver le rognage")
    _back(app)
    assert set(_points(app)) == prefix_rows - {9}
    _rule(app, "Arrêt du four")
    _click(app, "Supprimer ce rognage")
    _back(app)
    assert set(_points(app)) == all_rows - {1, 6, 9}
    _set(app, "selectbox", "Feuille active", diagnostics.id)
    assert set(_points(app)) == all_rows - {1, 6}
    next(b for b in app.button if b.label.startswith("**Témoin**")).click().run()
    _clean(app)
    open_view(app, "ACP")
    assert set(_points(app)) == all_rows
    next(b for b in app.button if b.label.startswith("**Conduite**")).click().run()
    _clean(app)
    assert set(_points(app)) == all_rows - {1, 6}

    reopened = _open()
    assert _widget(reopened.selectbox, "Feuille active").value == diagnostics.id
    assert set(_points(reopened)) == all_rows - {1, 6}
    _set(reopened, "selectbox", "Feuille active", pca.id)
    _rule(reopened, "Sonde en dérive")
    _click(reopened, "Désactiver le rognage")
    _back(reopened)
    _set(reopened, "selectbox", "Feuille active", diagnostics.id)
    assert _widget(reopened.radio, "Données à afficher").value == "Étape intermédiaire"
    assert set(_points(reopened)) == all_rows - {1}
    assert any("désactivé" in notice.value for notice in reopened.info)
    _set(reopened, "selectbox", "Feuille active", pca.id)
    _rule(reopened, "Sonde en dérive")
    _click(reopened, "Supprimer ce rognage")
    _back(reopened)
    _set(reopened, "selectbox", "Feuille active", data.id)
    assert _widget(reopened.radio, "Données à afficher").value == "Brutes"
    assert any("supprimée" in notice.value and "brutes" in notice.value for notice in reopened.info)
    assert load_observation_groups(root, key).steps[0].trim_id == old_rule_id
    assert source.read_bytes() == original_source


def test_preparation_illustrations_are_rendered_in_their_tutorial_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    app = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=40)
    app.query_params["vue"] = "tutoriel"
    app.run()
    trim_images = {
        "rognage-selection.png",
        "rognage-groupe.png",
        "rognage-regles.png",
        "rognage-etape-acp.png",
    }
    for track, chooser, topic, filename, expected in [
        (
            "Formation EXPLORE dans PlantMV",
            "course_case",
            "Prétraitement de la chaudière",
            "EXERCICES_FORMATION.md",
            trim_images | {"lissage-ewma.png"},
        ),
        (
            "Fonctions de PlantMV",
            "tutorial_function",
            "Prétraitement et comparaison des données",
            "PROTOTYPE_WALKTHROUGH.md",
            trim_images,
        ),
        (
            "Fonctions de PlantMV",
            "tutorial_function",
            "Lisser une mesure et comparer l’aperçu",
            "PROTOTYPE_WALKTHROUGH.md",
            {"lissage-ewma.png"},
        ),
        (
            "Fonctions de PlantMV",
            "tutorial_function",
            "Organiser les feuilles de travail d’une analyse",
            "PROTOTYPE_WALKTHROUGH.md",
            {"pretraitement-navigation.png"},
        ),
        (
            "Fonctions de PlantMV",
            "tutorial_function",
            "Groupes et filtres communs aux vues d’une analyse",
            "PROTOTYPE_WALKTHROUGH.md",
            {"filtres-analyse.png"},
        ),
    ]:
        app.radio(key="tutorial_track").set_value(track).run()
        app.selectbox(key=chooser).set_value(topic).run()
        _clean(app)
        guide = (_ROOT / "docs" / filename).read_text(encoding="utf-8")
        section = re.split(r"(?m)^#{2,3} ", guide.split(f"## {topic}\n", 1)[1], maxsplit=1)[0]
        links = [
            (caption, Path(link))
            for caption, link in re.findall(r"!\[([^\]]+)\]\(([^)]+)\)", section)
        ]
        checked = {path.name: caption for caption, path in links if path.name in expected}
        assert set(checked) == expected
        rendered = {img.caption: img.url for item in app.get("image") for img in item.proto.imgs}
        for caption, path in links:
            if path.name in expected:
                assert rendered[caption]
                with Image.open(_ROOT / "docs" / path) as image:
                    assert image.format == "PNG"
                    image.verify()
