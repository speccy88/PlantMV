from pathlib import Path

import pandas as pd

from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.exploration import ObservationGroups


def test_calculation_panels_match_classic_tables_and_keep_observation_scope(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    import advanced_pca_view
    from advanced_pca_view import PCA_TABLE_LABELS, render_calculation_tables
    from observation_view import ObservationView
    from pca_sheet_panels import PCA_PANELS

    data = pd.DataFrame({"Débit": [1, 3, 1.5, 5, 9], "Pression": [4, 3, 2, 3, 10]})
    reference = data.index[:4]
    visible = pd.Index([2, 4])
    view = ObservationView("source", ObservationGroups(), frozenset(), visible, 0)
    model = fit_exercise_pca(data.loc[reference], list(data), 2)
    projection = model.project(data)
    tables = []
    monkeypatch.setattr(advanced_pca_view.st, "markdown", lambda _: None)
    monkeypatch.setattr(advanced_pca_view.st, "caption", lambda _: None)
    monkeypatch.setattr(
        advanced_pca_view, "diagnostic_table", lambda table, **kwargs: tables.append(table)
    )
    render_calculation_tables(model, projection, reference, view)
    assert len(tables) == 5
    classic = tables.copy()
    for kind, expected in zip(PCA_TABLE_LABELS, classic, strict=True):
        assert kind in PCA_PANELS
        tables.clear()
        render_calculation_tables(model, projection, reference, view, kind=kind)
        assert len(tables) == 1
        pd.testing.assert_frame_equal(tables[0], expected)
    pd.testing.assert_frame_equal(classic[1], projection.standardized.loc[reference].cov())
    assert list(classic[3].index) == list(classic[4].index) == [3, 5]
