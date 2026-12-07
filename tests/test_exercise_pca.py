"""Verification against independent score distances and masked-variable prediction."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.decomposition import PCA

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import (
    ExploratoryPCA,
    component_validation,
    fit_exercise_pca,
)


def _measurements() -> pd.DataFrame:
    rng = np.random.default_rng(435)
    z = rng.normal(size=(72, 2))
    return pd.DataFrame(
        z @ np.array([[1.2, 2.2, 0.7, -0.5], [1.7, -2.4, 0.4, 0.6]]) + rng.normal(0, 0.03, (72, 4)),
        columns=["Signal A", "Signal B", "Signal C", "Signal D"],
        index=pd.Index(np.arange(101, 245, 2)),
    )


def test_projection_preserves_training_basis_and_source_row_identity() -> None:
    x = _measurements()
    train = x.iloc[:50]
    model = fit_exercise_pca(train, list(x), 2)
    held = x.iloc[50:].copy()
    held.iloc[0, 0] = np.inf
    held.iloc[1, 1] = np.nan
    projection = ExploratoryPCA.model_validate_json(model.model_dump_json()).project(held)
    assert projection.scores.index.equals(held.index[2:])
    z = (held.iloc[2:] - train.mean()) / train.std(ddof=1)
    np.testing.assert_allclose(projection.standardized, z)
    scores = projection.scores.to_numpy()
    t2 = (scores**2 / model.eigenvalues[:2]).sum(axis=1)
    spe = ((z.to_numpy() - scores @ np.asarray(model.loadings).T) ** 2).sum(axis=1)
    np.testing.assert_allclose(projection.indicators["T²"], t2)
    np.testing.assert_allclose(projection.indicators["SPE"], spe)
    np.testing.assert_allclose(projection.signed_t2.pow(2), projection.t2_contributions)
    np.testing.assert_allclose(projection.spe_contributions.sum(axis=1), spe)
    np.testing.assert_allclose(projection.t2_contributions.sum(axis=1), t2)
    assert model.training_rows == 50


def test_masked_q2_matches_explicit_leave_variable_out_least_squares() -> None:
    data = _measurements()
    model = fit_exercise_pca(data, list(data), 2)
    result = component_validation(data, model)
    press = np.zeros(2)
    total = 0.0
    for v in np.array_split(np.arange(len(data)), 5):
        train = data.iloc[np.setdiff1d(np.arange(len(data)), v)]
        fit = PCA().fit((train - train.mean()) / train.std(ddof=1))
        test = ((data.iloc[v] - train.mean()) / train.std(ddof=1)).to_numpy() - fit.mean_
        total += np.square(test).sum()
        for k in (1, 2):
            basis = fit.components_[:k].T
            for j in range(test.shape[1]):
                observed = np.arange(test.shape[1]) != j
                scores = np.linalg.lstsq(basis[observed], test[:, observed].T, rcond=None)[0]
                predicted = basis[j] @ scores
                press[k - 1] += np.square(test[:, j] - predicted).sum()
    np.testing.assert_allclose(result["Q²"], 1 - press / total, rtol=1e-11)
    np.testing.assert_allclose(
        result["R²"], np.cumsum(model.eigenvalues)[:2] / sum(model.eigenvalues)
    )
    assert result.iloc[1]["Q²"] > 0.9
    complete = fit_exercise_pca(data, list(data), 4)
    assert np.isnan(component_validation(data, complete)["Q²"].iloc[-1])


def test_reject_invalid_rank_constants_corrupt_basis_and_unknown_variable() -> None:
    frame = _measurements()
    with pytest.raises(ConfigurationError, match="constantes"):
        fit_exercise_pca(frame.assign(Constant=1), [*frame, "Constant"], 2)
    with pytest.raises(ConfigurationError, match="1 à 1"):
        fit_exercise_pca(pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]}), ["a", "b"], 2)
    with pytest.raises(ConfigurationError, match="trois"):
        fit_exercise_pca(frame.iloc[:2], list(frame), 1)
    model = fit_exercise_pca(frame, list(frame), 1)
    bad = {**model.model_dump(), "scale": [1.0, 0.0, 1.0, 1.0]}
    with pytest.raises(ValidationError):
        ExploratoryPCA.model_validate(bad)
    with pytest.raises(ConfigurationError, match="contient pas"):
        model.project(frame.iloc[:, :2])
    assert model.project(frame.head(0)).indicators.empty
