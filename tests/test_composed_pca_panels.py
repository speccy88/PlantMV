"""Check one fitted PCA and independently configured projections on a composed sheet."""

import json

from streamlit.testing.v1 import AppTest


def _sheet(
    root: str,
    extra_variable: bool = False,
    kinds: tuple[str, ...] = ("pca_scores", "pca_scores", "pca_indicators"),
) -> None:
    from dataclasses import replace
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import streamlit as st

    from analysis_display import AnalysisDisplayStore
    from observation_view import ObservationView
    from pca_sheet_panels import prepare_sheet_pca, render_pca_panel
    from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
    from plant_energy_modeler.sheet_layout import ScoreStyle

    x = np.arange(12)
    data = pd.DataFrame({"Débit": x, "Pression": np.cos(x)})
    if extra_variable:
        data["Température"] = np.sin(x)
    groups = ObservationGroups(
        groups=[
            ObservationGroup(name="Régime A", color="#123456", rows=[0, 1, 2]),
            ObservationGroup(name="Régime B", color="#ff0000", rows=[2, 3, 4]),
        ]
    )
    source = "a" * 64
    view = ObservationView(
        source,
        groups,
        frozenset(st.session_state.get(f"observation_selection_{source}", ())),
        data.index,
        0,
    )
    sheet = st.selectbox("Choisir la feuille", ["exemple", "autre"], key="active_sheet")
    store = AnalysisDisplayStore(Path(root), sheet, observation_key=source, named=True)
    context = prepare_sheet_pca(
        Path(root),
        data,
        data.index,
        view,
        data_key=(source, ()),
        display=store,
        model_key=sheet,
    )
    for index, kind in enumerate(kinds):
        identity = f"{sheet}{index}"
        panel = replace(view, key=identity, selection_scope=source)
        display = AnalysisDisplayStore(
            Path(root), identity, observation_key=source, named=True, series_key=identity
        )
        style = (
            ScoreStyle(groups=["Régime A"])
            if index == 0
            else ScoreStyle(groups=["Régime B", ""], color_mode="value", color_variable="Débit")
        )
        render_pca_panel(kind, context, panel, display, score_style=style)


def test_shared_model_selectable_groups_and_independent_axes(tmp_path):
    app = AppTest.from_function(_sheet, args=(str(tmp_path),), default_timeout=20).run()
    assert not app.exception
    assert len([button for button in app.button if button.label == "Ajuster le modèle ACP"]) == 1

    def scores():
        return [
            json.loads(chart.proto.spec)
            for chart in app.get("plotly_chart")
            if "advanced_scores_" in chart.proto.id
        ]

    first, second = scores()
    assert [trace["name"] for trace in first["data"][1:]] == ["Régime A"]
    assert first["data"][1]["marker"]["color"] == "#123456"
    assert [trace["name"] for trace in second["data"][1:]] == ["Sans groupe", "Régime B"]
    assert second["layout"]["coloraxis"]["colorbar"]["title"]["text"] == "Débit"
    app.selectbox(key="diag_axis1_exemple0").set_value("CP2").run()
    assert not app.exception
    first, second = scores()
    assert first["layout"]["xaxis"]["title"]["text"].startswith("CP2")
    assert second["layout"]["xaxis"]["title"]["text"].startswith("CP1")
    app.button(key="max_exemple2_SPE").click().run()
    assert not app.exception
    assert len(app.session_state["observation_selection_" + "a" * 64]) == 1
    assert "observation_selection_exemple2" not in app.session_state


def test_model_training_is_local_to_each_sheet_and_uses_saved_variables(tmp_path):
    from analysis_display import AnalysisDisplayStore

    store = AnalysisDisplayStore(tmp_path, "exemple", observation_key="a" * 64, named=True)
    store.save(pca_variables=["Débit", "Pression"])
    app = AppTest.from_function(_sheet, args=(str(tmp_path), True), default_timeout=20).run()
    assert not app.exception
    assert app.session_state["advanced_model_exemple"][1].variables == ["Débit", "Pression"]
    app.selectbox(key="advanced_fit_exemple_0_scope").set_value("Groupe · Régime A")
    next(w for w in app.button if w.label == "Ajuster le modèle ACP").click().run()
    assert not app.exception
    assert app.session_state["advanced_model_exemple"][1].training_rows == 3

    app.selectbox(key="active_sheet").set_value("autre").run()
    assert not app.exception
    assert app.session_state["advanced_model_autre"][1].training_rows == 12
    assert app.session_state["advanced_model_autre"][1].variables == [
        "Débit",
        "Pression",
        "Température",
    ]
    app.selectbox(key="active_sheet").set_value("exemple").run()
    assert app.session_state["advanced_model_exemple"][1].training_rows == 3
    assert app.selectbox(key="advanced_fit_exemple_0_scope").value == "Groupe · Régime A"


def test_reopening_keeps_loading_coordinates_and_biplot_scale(tmp_path):
    def launch():
        return AppTest.from_function(
            _sheet,
            args=(str(tmp_path), True, ("pca_loadings", "pca_loadings", "pca_biplot")),
            default_timeout=20,
        ).run()

    app = launch()
    figure = json.loads(app.get("plotly_chart")[0].proto.spec)
    model = app.session_state["advanced_model_exemple"][1]
    assert set(figure["data"][-1]["text"]) == set(model.variables)
    for index, axis in enumerate(("xaxis", "yaxis")):
        low, high = figure["layout"][axis]["range"]
        assert low == -high and high > 0
        assert all(low < row[index] < high for row in model.loadings)
        assert figure["layout"][axis]["zeroline"]
    app.radio(key="pca_vcoords_exemple1").set_value("Cercle des corrélations").run()
    app.slider(key="pca_plane_threshold_exemple1").set_value(0.25).run()
    app.selectbox(key="pca_scaling_exemple2").set_value("Distances des observations").run()
    app.multiselect(key="pca_vectors_exemple2_CP1_CP2").set_value(["Débit"]).run()
    again = launch()
    assert not again.exception
    assert again.radio(key="pca_vcoords_exemple0").value == "Vecteurs propres"
    assert again.radio(key="pca_vcoords_exemple1").value == "Cercle des corrélations"
    assert again.slider(key="pca_plane_threshold_exemple1").value == 0.25
    assert again.selectbox(key="pca_scaling_exemple2").value == "Distances des observations"
    assert again.multiselect(key="pca_vectors_exemple2_CP1_CP2").value == ["Débit"]


def test_model_summary_keeps_rank_and_percentages_after_reopening(tmp_path):
    def launch():
        return AppTest.from_function(
            _sheet, args=(str(tmp_path), True, ("pca_variance",)), default_timeout=20
        ).run()

    app = launch()
    app.number_input(key="advanced_fit_exemple_0_components").set_value(3)
    next(w for w in app.button if w.label == "Ajuster le modèle ACP").click().run()
    for page in (app, launch()):
        assert not page.exception
        assert page.number_input(key="advanced_fit_exemple_0_components").value == 3
        chart = json.loads(page.get("plotly_chart")[0].proto.spec)
        assert chart["layout"]["barmode"] == "group"
        explained, validated = chart["data"]
        assert (explained["name"], validated["name"]) == ("R²", "Q²")
        assert explained["x"] == validated["x"] == ["CP 1", "CP 2", "CP 3"]
        assert 0 < explained["y"][0] <= explained["y"][1] < 100
        assert abs(explained["y"][2] - 100) < 1e-8
        assert validated["y"][0] is not None and validated["y"][2] is None
