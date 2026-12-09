import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.quartiles import summarize_quartiles
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_quartiles_use_observed_whiskers_and_keep_source_row_ids() -> None:
    sample = summarize_quartiles(
        pd.Series([1, 2, 2, 4, 5, 8, 60, np.nan, np.inf, -np.inf], index=range(11, 21))
    )
    assert sample.box is not None
    box = sample.box
    assert (box.q1, box.median, box.q3) == (2, 4, 6.5)
    assert (box.lower_bound, box.upper_bound) == (-4.75, 13.25)
    assert (box.lower_whisker, box.upper_whisker) == (1, 8)
    assert sample.finite[sample.outside].index.to_list() == [17]
    assert sample.missing == 3


@pytest.mark.parametrize("values,quartiles", [([8], (8, 8, 8)), ([1, 3], (1.5, 2, 2.5))])
def test_small_samples(values, quartiles) -> None:
    sample = summarize_quartiles(pd.Series(values))
    assert sample.box is not None
    assert (sample.box.q1, sample.box.median, sample.box.q3) == quartiles
    assert not sample.outside.any()


def test_empty_constant_and_exact_fence() -> None:
    empty = summarize_quartiles(pd.Series([None, np.inf, -np.inf], dtype=float))
    assert empty.box is None and empty.outside.empty and empty.missing == 3
    constant = summarize_quartiles(pd.Series([2, 2, 2, 2, 9]))
    assert (
        constant.box is not None and constant.box.lower_whisker == constant.box.upper_whisker == 2
    )
    assert constant.finite[constant.outside].tolist() == [9]
    assert not summarize_quartiles(pd.Series([0, 0, 0, 1, 1, 1, 2.5])).outside.any()


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def _ids(trace):
    data = trace["customdata"]
    if isinstance(data, dict):
        return np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"]).tolist()
    return [i[0] for i in data]


def test_named_and_categorical_boxes_share_outlier_ids_and_leave_assignments_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = pd.DataFrame(
        {
            "Vapeur": [3, 3, 3, 3, 40, 5, 5, 5, 5, 20, float("inf")],
            "Température": [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, np.nan],
            "Équipe": ["Jour"] * 5 + ["Nuit"] * 5 + [None],
        }
    )
    path = save_source_snapshot(tmp_path, "quartiles.parquet", data.to_parquet(index=False))
    key = observation_source_key(path, None, None)
    groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="Régime A", color="#6239aa", marker="diamond", rows=list(range(5))
            ),
            ObservationGroup(name="Régime B", color="#166659", rows=list(range(4, 10))),
        ]
    )
    save_observation_groups(tmp_path, key, groups)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Diagramme de quartiles")
    _widget(app.multiselect, "Variables des diagrammes de quartiles").set_value(
        ["Vapeur", "Température"]
    ).run()
    assert len(app.get("plotly_chart")) == 2
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    boxes = [t for t in plot["data"] if t["type"] == "box"]
    assert [b["median"] for b in boxes] == [[3.0], [5.0]]
    assert boxes[0]["line"]["color"] == "#6239aa"
    points = [t for t in plot["data"] if t["type"] == "scattergl"]
    assert [_ids(t) for t in points] == [[4], [4]]
    assert points[0]["marker"]["symbol"] == "diamond"
    event = app._tree.get_widget_states()
    event.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps(
            {"selection": {"points": [{"customdata": [4]}, {"customdata": [4]}]}}
        ),
    )
    app._run(event)
    assert app.session_state[f"observation_selection_{key}"] == (4,)
    _widget(app.radio, "Comparer selon").set_value("Une colonne").run()
    _widget(app.selectbox, "Colonne de comparaison").set_value("Équipe").run()
    assert set(_widget(app.multiselect, "Groupes à comparer").options) == {
        "Jour",
        "Nuit",
        "Valeur manquante",
    }
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert [t["name"] for t in plot["data"] if t["type"] == "box"] == ["Jour", "Nuit"]
    assert sorted(i for t in plot["data"] if t["type"] == "scattergl" for i in _ids(t)) == [4, 9]
    _widget(app.checkbox, "Afficher toutes les observations").check().run()
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert sorted(i for t in plot["data"] if t["type"] == "scattergl" for i in _ids(t)) == list(
        range(10)
    )
    assert load_observation_groups(tmp_path, key) == groups
    assert not app.exception and not app.error


def test_project_category_can_compare_variables_in_restricted_analysis_and_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    script = f"""
import pandas as pd
from pathlib import Path
from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroups
from quartiles_view import render_quartiles
full = pd.DataFrame({{
    "FIC_1": range(6), "FIC_2": range(20, 26), "Pression": range(6),
    "Équipe": ["Jour"] * 3 + ["Nuit"] * 3,
}})
display = AnalysisDisplayStore(
    Path({str(tmp_path)!r}), "feuille", observation_key="source", named=True
)
view = ObservationView("source", ObservationGroups(), frozenset(), pd.RangeIndex(6), 0)
render_quartiles(full[["FIC_1", "FIC_2"]], view, display, project_frame=full)
"""
    app = AppTest.from_string(script, default_timeout=15).run()
    measure = _widget(app.multiselect, "Variables des diagrammes de quartiles")
    assert measure.options == ["FIC_1", "FIC_2"]
    measure.set_value(["FIC_1", "FIC_2"]).run()
    _widget(app.radio, "Comparer selon").set_value("Une colonne").run()
    _widget(app.selectbox, "Colonne de comparaison").set_value("Équipe").run()
    _widget(app.checkbox, "Afficher toutes les observations").check().run()
    _widget(app.multiselect, "Groupes à comparer").set_value(["str/'Nuit'"]).run()
    assert not app.exception and not app.error
    reopened = AppTest.from_string(script, default_timeout=15).run()
    assert not reopened.exception and not reopened.error
    assert _widget(reopened.selectbox, "Colonne de comparaison").value == "Équipe"
    assert _widget(reopened.checkbox, "Afficher toutes les observations").value
    assert _widget(reopened.multiselect, "Variables des diagrammes de quartiles").value == [
        "FIC_1",
        "FIC_2",
    ]
    for chart in reopened.get("plotly_chart"):
        traces = json.loads(chart.proto.spec)["data"]
        assert [t["name"] for t in traces if t["type"] == "box"] == ["Nuit"]
