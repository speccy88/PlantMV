import base64
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.correlations import pairwise_pearson, reference_pearson
from plant_energy_modeler.scatter import visible_pairs


def test_matrix_counts_only_finite_paired_observations_and_detects_constant():
    data = pd.DataFrame(
        {
            "Air": [2.0, 4, 6, 8, np.inf, np.nan],
            "Vapeur": [80.0, 60, np.nan, 20, 5, 2],
            "Pression": [1.0, 1, 2, 1, 1, 1],
            "Vide": [np.nan, np.inf, -np.inf, np.nan, np.nan, np.nan],
        }
    )
    matrix = pairwise_pearson(data)
    rows = pd.Index(range(len(data)))
    assert matrix.counts.at["Air", "Air"] == 4
    assert matrix.counts.at["Vapeur", "Air"] == 3
    assert matrix.coefficients.at["Vapeur", "Air"] == pytest.approx(-1)
    assert matrix.counts.at["Vapeur", "Pression"] == 5
    assert np.isnan(matrix.coefficients.at["Vapeur", "Pression"])
    assert matrix.counts.at["Vide", "Air"] == 0
    for x in data:
        reference = reference_pearson(data, x)
        np.testing.assert_allclose(reference["r"], matrix.coefficients[x], equal_nan=True)
        np.testing.assert_array_equal(reference["n"], matrix.counts[x])
        for y in data:
            points = visible_pairs(data, rows, x, y)
            assert len(points) == matrix.counts.at[y, x]
            if min(points.nunique()) >= 2:
                assert matrix.coefficients.at[y, x] == pytest.approx(points.x.corr(points.y))
            else:
                assert np.isnan(matrix.coefficients.at[y, x])


@pytest.fixture
def correlations_app(tmp_path, monkeypatch):
    monkeypatch.setenv("CORR_PROJECT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    code = """
import os
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_display import AnalysisDisplayStore
from correlation_view import render_correlations
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups

data = pd.DataFrame(
    {
        "Date": pd.date_range("2026-01-01", periods=8, freq="h"),
        "Air": [1, 3, 5, 7, 9, 11, 13, 15],
        "Vapeur": [4.0, 2, np.nan, 3, 10, np.inf, 5, 3],
        **{f"Sonde {n}": [n] * 8 for n in range(80)},
    }
)
groups = ObservationGroups(
    groups=[
        ObservationGroup(name="Marche", color="#117733", marker="diamond", rows=[0, 1, 5, 7]),
        ObservationGroup(name="Relance", color="#aa4422", rows=[0, 4]),
    ]
)
view = ObservationView("obs", groups, frozenset([1]), pd.Index([0, 1, 2, 4, 5, 6]), 1)
store = AnalysisDisplayStore(
    Path(os.environ["CORR_PROJECT"]), "leaf", observation_key="obs", named=True
)
render_correlations(data[["Date", "Air", "Vapeur"]], view, store, project_frame=data)
"""

    def open_app():
        return AppTest.from_string(code, default_timeout=15).run()

    return open_app


def find(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_project_scope_all_variables_groups_pair_selection_and_reopen(correlations_app):
    app = correlations_app()
    assert not app.error and not app.exception
    assert find(app.selectbox, "Variable X").options == ["Air", "Vapeur"]
    find(app.radio, "Variables à comparer").set_value("project").run()
    assert len(find(app.selectbox, "Variable X").options) == 82
    assert any("3321 paires distinctes" in c.value for c in app.caption)
    (vega,) = app.get("vega_lite_chart")
    cells = pa.ipc.open_stream(vega.proto.datasets[0].data.data).read_all().to_pandas()
    assert len(cells) == 82**2
    # An undefined pair stays grey and clickable. Vega drops null scale inputs.
    color = json.loads(vega.proto.spec)["encoding"]["color"]["condition"]
    assert cells["r"].isna().any()
    assert cells[color["field"]].notna().all()
    find(app.multiselect, "Groupes inclus").set_value(["Marche"]).run()
    assert find(app.metric, "Paires finies").value == "2"
    assert find(app.metric, "r de Pearson").value == "-1.0000"
    points = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    ids = points["customdata"]
    assert np.frombuffer(base64.b64decode(ids["bdata"]), dtype=ids["dtype"]).tolist() == [0, 1]
    assert points["selectedpoints"] == [1]
    assert points["marker"]["symbol"] == "diamond"

    (vega,) = app.get("vega_lite_chart")
    event = app._tree.get_widget_states()
    event.widgets.add(
        id=vega.proto.id,
        string_value=json.dumps({"selection": {"paire": [{"X": "Sonde 31", "Y": "Vapeur"}]}}),
    )
    app._run(event)
    assert find(app.selectbox, "Variable X").value == "Sonde 31"
    assert find(app.metric, "r de Pearson").value == "Indéfini"
    assert any("Variance nulle" in c.value for c in app.caption)
    assert find(app.metric, "Paires finies").value == "2"
    reopened = correlations_app()
    assert find(reopened.radio, "Variables à comparer").value == "project"
    assert find(reopened.selectbox, "Variable X").value == "Sonde 31"
    assert find(reopened.multiselect, "Groupes inclus").value == ["Marche"]
    find(reopened.radio, "Variables à comparer").set_value("subset").run()
    assert find(reopened.multiselect, "Variables à corréler").options == ["Air", "Vapeur"]
    find(reopened.multiselect, "Variables à corréler").set_value(["Vapeur"]).run()
    assert (
        find(reopened.selectbox, "Variable X").value == find(reopened.selectbox, "Variable Y").value
    )
    assert find(reopened.metric, "r de Pearson").value == "1.0000"
    find(reopened.checkbox, "Limiter à une période").check().run()
    find(reopened.datetime_input, "Début").set_value(datetime(2026, 1, 1, 1)).run()
    find(reopened.datetime_input, "Fin").set_value(datetime(2026, 1, 1, 2)).run()
    assert find(reopened.metric, "Paires finies").value == "1"
    assert find(reopened.metric, "r de Pearson").value == "Indéfini"
    again = correlations_app()
    assert find(again.checkbox, "Limiter à une période").value
    assert find(again.metric, "Paires finies").value == "1"
    assert not reopened.error and not reopened.exception


def test_reference_chart_sort_scope_filters_drilldown_and_reopen(correlations_app):
    app = correlations_app()
    find(app.radio, "Vue des corrélations").set_value("reference").run()
    find(app.radio, "Variables à comparer").set_value("project").run()
    find(app.selectbox, "Variable de référence").select("Vapeur").run()
    find(app.multiselect, "Groupes inclus").set_value(["Marche"]).run()
    chart = app.get("vega_lite_chart")[0]
    bars = pa.ipc.open_stream(chart.proto.datasets[0].data.data).read_all().to_pandas()
    assert bars.variable.tolist() == ["Air", "Vapeur"]
    np.testing.assert_allclose(bars.valeur, [-1.0, 1.0])
    assert bars.n.tolist() == [2, 2]
    assert app.dataframe[0].value.loc["Sonde 10", "Paires finies"] == 2
    assert pd.isna(app.dataframe[0].value.loc["Sonde 10", "r de Pearson"])
    event = app._tree.get_widget_states()
    event.widgets.add(
        id=chart.proto.id,
        string_value=json.dumps({"selection": {"barre": [{"variable": "Vapeur"}]}}),
    )
    app._run(event)
    assert find(app.selectbox, "Variable comparée").value == "Vapeur"
    assert find(app.metric, "r de Pearson").value == "1.0000"
    find(app.multiselect, "Groupes inclus").set_value(["Marche", "Relance"]).run()
    assert find(app.metric, "Paires finies").value == "3"
    assert app.dataframe[0].value.loc["Air", "Paires finies"] == 3
    find(app.selectbox, "Ordre des coefficients").select("Décroissant").run()
    find(app.checkbox, "Valeur absolue |r|").check().run()
    app = correlations_app()
    chart = app.get("vega_lite_chart")[0]
    bars = pa.ipc.open_stream(chart.proto.datasets[0].data.data).read_all().to_pandas()
    assert bars.variable.tolist() == ["Vapeur", "Air"]
    np.testing.assert_allclose(bars.valeur, bars.r.abs())
    assert find(app.selectbox, "Variable de référence").value == "Vapeur"
    assert find(app.selectbox, "Variable comparée").value == "Vapeur"
    find(app.selectbox, "Variable de référence").select("Sonde 0").run()
    assert not app.get("vega_lite_chart")
    assert find(app.metric, "r de Pearson").value == "Indéfini"
    find(app.radio, "Variables à comparer").set_value("subset").run()
    find(app.multiselect, "Variables à corréler").set_value(["Air"]).run()
    assert find(app.selectbox, "Variable de référence").value == "Air"
    assert find(app.selectbox, "Variable comparée").value == "Air"
    assert not app.exception and not app.error
