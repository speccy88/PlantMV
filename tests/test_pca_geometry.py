"""Checks against correlations, least squares and a directly truncated reconstruction."""

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import component_validation, fit_exercise_pca
from plant_energy_modeler.pca_geometry import (
    biplot_coordinates,
    component_sensitivity,
    projection_plane,
    spectrum_diagnostics,
    validation_blocks,
)


@pytest.fixture
def measures():
    rng = np.random.default_rng(109)
    x = rng.normal(size=(64, 5))
    x[:, 4] = x[:, 0] * 3 - x[:, 2] * 2
    return pd.DataFrame(x, columns=list("ABCDE"), index=np.arange(64) + 18)


def test_correlations_representation_and_inertia(measures):
    train = measures.iloc[:40]
    model = fit_exercise_pca(train, list(train), 3)
    # Use a row at the reference center to exercise the undefined cos².
    data = pd.concat([measures, pd.DataFrame([model.center], columns=train.columns, index=[999])])
    projected = model.project(data)
    axes = ("CP3", "CP1")
    plane = projection_plane(model, projected, train.index, axes)
    for axis in axes:
        direct = train.corrwith(projected.scores.loc[train.index, axis])
        np.testing.assert_allclose(plane.correlations[axis], direct)
    np.testing.assert_allclose(plane.variable_contributions.sum(), 100)
    np.testing.assert_allclose(plane.reference_contributions.sum(), 100)
    assert plane.reference_contributions.index.equals(train.index)
    assert np.isnan(plane.observation_quality[999])
    assert plane.observation_quality.dropna().between(0, 1).all()
    assert plane.variable_quality.between(0, 1).all()
    assert spectrum_diagnostics(model)[1:] == (4, np.inf)
    full = fit_exercise_pca(train, list(train), 4)
    result = full.project(train)
    np.testing.assert_allclose(
        result.scores.to_numpy() @ np.array(full.loadings).T, result.standardized, atol=1e-12
    )


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_biplot_reconstructs_for_each_scaling_and_sign_orientation(measures, alpha):
    model = fit_exercise_pca(measures.iloc[:40], list(measures), 3)
    axes = ("CP1", "CP3")
    original = model.project(measures)
    expected = original.scores[list(axes)].to_numpy() @ np.array(model.loadings)[:, [0, 2]].T
    reversed_model = model.model_copy(
        update={"loadings": (np.array(model.loadings) * [-1, 1, -1]).tolist()}
    )
    for fit in [model, reversed_model]:
        p = fit.project(measures)
        g, h = biplot_coordinates(fit, p.scores, axes, alpha)
        np.testing.assert_allclose((g @ h.T).to_numpy(), expected, atol=1e-12)
        np.testing.assert_allclose(p.indicators, original.indicators)


def test_independent_component_sensitivity_and_rank(measures):
    train, held = measures.iloc[:43], measures.iloc[43:]
    model = fit_exercise_pca(train, list(train), 3)
    p = model.project(measures)
    compare = component_sensitivity(model, p, train.index, held.index)
    assert compare["Observations"].eq(len(held)).all()
    for count in (1, 2, 3):
        shorter = fit_exercise_pca(train, list(train), count)
        direct = shorter.project(held)
        result = compare.iloc[count - 1]
        assert result["T² moyen"] == pytest.approx(direct.indicators["T²"].mean())
        assert result["SPE moyen"] == pytest.approx(direct.indicators["SPE"].mean())
    with pytest.raises(ConfigurationError, match="distincte"):
        component_sensitivity(model, p, train.index, measures.index)


def test_time_and_batch_validation_keep_replicates_together(measures):
    # Deliberately mix time order and group records in the source file.
    order = np.random.default_rng(32).permutation(len(measures))
    times = pd.Series(pd.date_range("2024-01-01", periods=32, freq="h").repeat(2)[order])
    blocks = validation_blocks(times, chronological=True)
    for train, test in blocks:
        assert times.iloc[train].max() < times.iloc[test].min()
    phases = times.dt.hour % 3
    for train, test in validation_blocks(phases, chronological=False):
        assert set(phases.iloc[train]).isdisjoint(phases.iloc[test])
    model = fit_exercise_pca(measures, list(measures), 2)
    output = component_validation(measures, model, blocks=blocks)
    # Explicit predictions from models fitted only on the training part of each fold.
    press, baseline = 0.0, 0.0
    for train, test in blocks:
        fitted = fit_exercise_pca(measures.iloc[train], list(measures), 2)
        held = (measures.iloc[test].to_numpy() - fitted.center) / fitted.scale
        baseline += (held**2).sum()
        for j in range(held.shape[1]):
            keep = np.arange(held.shape[1]) != j
            basis = np.asarray(fitted.loadings)
            scores = np.linalg.lstsq(basis[keep], held[:, keep].T, rcond=None)[0]
            press += np.sum((held[:, j] - basis[j] @ scores) ** 2)
    assert output["Q²"].iloc[-1] == pytest.approx(1 - press / baseline)


def test_roundoff_does_not_create_spe_alarms_or_hide_a_resolvable_break():
    from plant_energy_modeler.pca_reconstruction import reconstruct_variable
    from plant_energy_modeler.pca_thresholds import empirical_limits

    rng = np.random.default_rng(43)
    x = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    model = fit_exercise_pca(x.iloc[:100], list(x), 4)
    projection = model.project(x)
    assert empirical_limits(projection.indicators.iloc[:100], 95)["SPE"] == 0
    assert projection.indicators["SPE"].eq(0).all()
    assert projection.standardized_residuals.eq(0).all().all()
    for var in x:
        result = reconstruct_variable(model, x, var, masked=False)
        np.testing.assert_array_equal(result["Valeur reconstruite"], x[var])
        np.testing.assert_array_equal(result["Contribution SPE classique"], 0)

    # Rank one in two variables. Rows in the subspace have zero SPE, while a small
    # but numerically resolvable shift perpendicular to it must remain detectable.
    values = np.arange(-50.0, 51)
    frame = pd.DataFrame({"X": values, "Y": 2 * values})
    reference = fit_exercise_pca(frame, list(frame), 1)
    frame.loc[100, "Y"] += 1e-8
    projected = reference.project(frame)
    assert projected.indicators["SPE"].iloc[:-1].eq(0).all()
    assert projected.indicators["SPE"].iloc[-1] > 0
    for var in frame:
        compare = reconstruct_variable(reference, frame, var, masked=False)
        np.testing.assert_allclose(
            compare["Contribution SPE classique"], projected.spe_contributions[var], rtol=1e-5
        )


def test_short_chronological_validation_has_an_estimable_initial_window():
    days = pd.Series(pd.date_range("2025-01-01", periods=6, freq="D"))
    blocks = validation_blocks(days, chronological=True, retained=2)
    assert len(blocks[0][0]) >= 3
    assert blocks[-1][1].tolist() == [5]
    with pytest.raises(ConfigurationError, match="trois observations"):
        validation_blocks(days.iloc[:3], chronological=True)
