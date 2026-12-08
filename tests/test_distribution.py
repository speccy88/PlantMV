from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.distribution import measurement_distribution


def test_groups_share_exact_bins_and_include_the_last_boundary() -> None:
    values = pd.Series([0, 1, 2, 3, 4, 4, np.nan, np.inf, -np.inf], index=[5] * 9)
    labels = pd.Series(["A", "A", "A", "B", "B", None, "C", None, None])
    result = measurement_distribution(values, labels, bins=4)
    hist = result.histogram
    counts = hist.pivot(index="Groupe", columns="Borne inférieure", values="Effectif")
    assert counts.loc["A"].tolist() == [1, 1, 1, 0]
    assert counts.loc["B"].tolist() == [0, 0, 0, 2]
    assert counts.loc["Sans groupe"].tolist() == [0, 0, 0, 1]
    assert counts.columns.tolist() == [0, 1, 2, 3]
    assert hist["Borne supérieure"].unique().tolist() == [1, 2, 3, 4]
    assert hist["Effectif"].sum() == 6
    assert "C" not in counts.index
    stats = result.statistics.set_index("Groupe")
    assert stats.loc["Ensemble des observations", "Effectif"] == 6
    assert stats.loc["A"].tolist() == [3, 0, 2, 1, 1, 1, 1, 1]
    assert stats.loc["B", "Écart médian absolu"] == 0.5
    assert stats.loc["B", "Variance"] == 0.5
    assert np.isnan(stats.loc["Sans groupe", "Écart-type"])


@pytest.mark.parametrize("bins", [1, 10, 67])
@pytest.mark.parametrize("value", [-1e20, 0.0, 3.0])
def test_constant_series_has_exact_equal_width_bins(bins: int, value: float) -> None:
    result = measurement_distribution(pd.Series([value]), None, bins)
    hist = result.histogram
    widths = hist["Borne supérieure"] - hist["Borne inférieure"]
    assert len(hist) == bins
    assert (widths > 0).all()
    np.testing.assert_allclose(widths.to_numpy(), widths.iloc[0], rtol=1e-10)
    assert hist["Effectif"].sum() == result.statistics["Effectif"].sum() == 1
    assert result.statistics["Variance"].isna().all()


def test_empty_inputs_and_missing_groups_are_distinguished() -> None:
    result = measurement_distribution(pd.Series([np.inf, pd.NA], dtype="Float64"), None, 10)
    assert result.histogram.empty and result.statistics.empty
    result = measurement_distribution(pd.Series([1.0, 3.0]), pd.Series([None, "Sans groupe"]), 2)
    assert result.statistics.set_index("Groupe")["Effectif"].to_dict() == {
        "Ensemble des observations": 2,
        "Sans groupe (2)": 1,
        "Sans groupe": 1,
    }


def test_common_observations_count_per_group_and_once_in_overall_statistics() -> None:
    values = pd.Series([0, 1, 2, 3, np.inf], index=[5] * 5)
    names = pd.Series([("A",), ("A", "B"), ("B",), (), ("A", "B")])
    result = measurement_distribution(values, names, bins=2)
    assert result.shared_observations
    assert result.histogram.groupby("Groupe")["Effectif"].sum().to_dict() == {
        "A": 2,
        "B": 2,
        "Sans groupe": 1,
    }
    overall = result.statistics.set_index("Groupe").loc["Ensemble des observations"]
    assert overall["Effectif"] == 4
    assert overall["Moyenne"] == 1.5
