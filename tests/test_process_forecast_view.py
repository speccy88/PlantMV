from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


def test_direct_forecast_view_recomputes_for_the_selected_history(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    app = AppTest.from_string(
        """
import numpy as np
import pandas as pd
from process_forecast_view import render_process_forecast

t = np.arange(180)
frame = pd.DataFrame({
    "Heure": pd.date_range("2025-01-01", periods=len(t), freq="h"),
    "Vapeur": np.cos(t / 5) + 11,
    "Débit": np.cos((t + 2) / 5),
})
render_process_forecast(frame, frame.index, ["Heure"], "source horaire", "test")
""",
        default_timeout=20,
    ).run()
    assert not app.exception
    assert not app.button
    app.multiselect(key="direct_test_predictors").set_value(["Débit"]).run()
    app.button(key="direct_test_compare").click().run()
    assert not app.error and not app.exception
    scores = app.dataframe[0].value
    assert set(scores["Période"]) == {"Validation 1", "Test"}
    assert {"MAE", "RMSE", "MASE", "Gain de MAE avec procédé"}.issubset(scores.columns)
    # A changed delay must invalidate the previous scores until the user estimates again.
    delay = next(w for w in app.number_input if w.label == "Délai de publication · Débit (min)")
    delay.set_value(5.0).run()
    assert not app.dataframe
    app.button(key="direct_test_future").click().run()
    assert not app.error and not app.exception
    future = app.dataframe[0].value
    assert set(future["Horizon"]) == {1, 6, 24}
    target_dates = future["Date origine"] + pd.to_timedelta(future["Horizon"], unit="h")
    pd.testing.assert_series_equal(future["Date cible"], target_dates, check_names=False)
