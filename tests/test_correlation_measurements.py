from datetime import date

import numpy as np
import pandas as pd

from plant_energy_modeler.correlations import correlation_measurements, pairwise_pearson


def test_mixed_historian_signals_keep_finite_pairs_in_original_source_order() -> None:
    frame = pd.DataFrame(
        {
            "Time": pd.date_range("2015-06-01", periods=5),
            "NOx": ["Error!", 2, "Error!", 4, "Error!"],
            "Débit": [1.0, 2.0, 3.0, 4.0, np.inf],
            "STR CSV": ["-3.5", "2.5", "[-11059] No Good Data For Calculation", "3.5", None],
            "Equipe": ["A", "B", "B", "A", "C"],
            "ID texte": ["001", "002", "003", "004", "005"],
            "État": [True, False, False, True, False],
            "Jour": [date(2015, 6, 1)] * 5,
        },
        index=[10, 8, 6, 4, 2],
    )
    measurements = correlation_measurements(frame)
    assert measurements.columns.tolist() == ["NOx", "Débit", "STR CSV"]
    assert measurements.index.equals(frame.index)
    assert frame["NOx"].iloc[0] == "Error!"
    assert measurements["STR CSV"].isna().tolist() == [False, False, True, False, True]
    result = pairwise_pearson(measurements)
    assert result.counts.at["NOx", "Débit"] == 2
    assert result.counts.at["Débit", "Débit"] == 4
    assert np.isclose(result.coefficients.at["NOx", "Débit"], 1)
