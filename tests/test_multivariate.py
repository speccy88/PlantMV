import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.multivariate import project_pca


def test_pca_keeps_complete_source_positions_and_standardizes_variables() -> None:
    frame = pd.DataFrame(
        {"vapeur": [1, 2, np.nan, 4, 8, 5], "air": [9, 3, 2, 2, np.inf, 7]},
        index=[10, 12, 14, 16, 18, 20],
    )
    result = project_pca(frame, ["vapeur", "air"])
    assert result.source_rows == 6
    assert result.scores.index.tolist() == [0, 1, 3, 5]
    assert result.loadings.index.tolist() == ["vapeur", "air"]
    assert sum(result.explained_variance_percent) == pytest.approx(100)
    standardized = frame.iloc[result.scores.index].to_numpy()
    standardized = (standardized - standardized.mean(axis=0)) / standardized.std(axis=0)
    np.testing.assert_allclose(result.scores, standardized @ result.loadings.to_numpy())
    selected = [1, 3]
    contributions = result.mean_score_contributions(selected)
    np.testing.assert_allclose(contributions.sum(), result.scores.loc[selected].mean())
    deviations = result.scores.to_numpy().std(axis=0, ddof=1)
    squared_radii = ((result.scores.to_numpy() / deviations) ** 2).sum(axis=1)
    boundary = result.ellipse.to_numpy() / deviations
    np.testing.assert_allclose((boundary**2).sum(axis=1), np.quantile(squared_radii, 0.95))


def test_pca_rejects_constant_variables_and_handles_a_rank_one_projection() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6], "constante": [5, 5, 5]})
    with pytest.raises(ConfigurationError, match="constante"):
        project_pca(frame, ["a", "constante"])
    result = project_pca(frame, ["a", "b"])
    assert result.explained_variance_percent == pytest.approx((100, 0))
    assert result.ellipse.empty


def test_component_count_controls_scores_and_summary_without_changing_first_plane():
    from plant_energy_modeler.exercise_pca import component_curve

    data = pd.DataFrame(np.random.default_rng(172).normal(size=(30, 4)), columns=list("ABCD"))
    plane = project_pca(data, list(data))
    for count in (1, 3, 4):
        result = project_pca(data, list(data), n_components=count)
        assert result.scores.shape == (30, count)
        assert result.loadings.shape == (4, count)
        if count >= 2:
            np.testing.assert_allclose(result.ellipse, plane.ellipse)
        curve = component_curve(data.to_numpy(), np.cumsum(result.explained_variance_percent) / 100)
        assert len(curve) == count and curve["R²"].is_monotonic_increasing
        if count == 4:
            assert pd.isna(curve["Q²"].iloc[-1])
