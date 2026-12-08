"""Numerical acceptance checks on the measurements distributed with the diagnostic exercise."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import ExploratoryPCA, fit_exercise_pca

EXERCISE = Path(__file__).resolve().parents[1] / "examples/fixtures/diagnostics_acp.csv"
MEASURES = [f"X{i:02}" for i in range(1, 7)]


def test_known_scenarios_on_independent_reference_calibration_and_analysis() -> None:
    frame = pd.read_csv(EXERCISE)
    train = frame[frame.Ensemble == "Apprentissage"]
    calibration = frame[frame.Ensemble == "Calibration"]
    analysis = frame[frame.Ensemble == "Analyse"]
    model = fit_exercise_pca(train, MEASURES, 1)
    thresholds = model.project(calibration).indicators.quantile(0.95)
    projection = model.project(analysis)
    ratios = projection.indicators.div(thresholds)
    assert train[MEASURES].corr().abs().min().min() > 0.99
    assert projection.indicators.index.equals(analysis.dropna(subset=MEASURES).index)
    assert len(projection.indicators) == len(analysis) - 1
    for scenario, expected in (
        ("Déplacement positif", [True, False]),
        ("Déplacement négatif", [True, False]),
        ("Rupture des relations", [False, True]),
        ("Déplacement et rupture", [True, True]),
        ("Retour au centre", [False, False]),
    ):
        observations = analysis.index[analysis.Scénario == scenario]
        assert (ratios.loc[observations].gt(1).to_numpy() == expected).all()
    opposing = analysis.index[
        analysis.Scénario.isin(["Déplacement positif", "Déplacement négatif"])
    ]
    signed = projection.signed_t2.loc[opposing]
    mean_sq = signed.pow(2).mean()
    assert (mean_sq > 100 * signed.mean().pow(2)).all()
    assert mean_sq.sum() == pytest.approx(projection.indicators.loc[opposing, "T²"].mean())
    drift = ratios[analysis.Scénario.eq("Dérive progressive").reindex(ratios.index)]
    assert drift["SPE"].tail(4).min() > drift["SPE"].head(4).max()
    temporary = ratios.loc[analysis.index[analysis.Scénario == "Perturbation temporaire"]]
    assert temporary["SPE"].iloc[5:10].min() > 50
    assert temporary["SPE"].iloc[10:].median() < 1
    central = ratios.loc[analysis.index[analysis.Scénario == "Retour au centre"]]
    assert central["T²"].max() < 0.01
    assert projection.t2_contributions.loc[central.index].mean().max() < (
        model.project(train).t2_contributions.mean().min()
    )


def test_full_rank_reconstruction_and_invariance_to_component_signs() -> None:
    frame = pd.read_csv(EXERCISE)
    train = frame[frame.Ensemble == "Apprentissage"]
    validation = frame[frame.Ensemble == "Validation"]
    complete = fit_exercise_pca(train, MEASURES, len(MEASURES))
    result = complete.project(validation)
    reconstructed = result.scores.to_numpy() @ np.asarray(complete.loadings).T
    np.testing.assert_allclose(reconstructed, result.standardized, atol=2e-14)

    fitted = fit_exercise_pca(train, MEASURES, 2)
    projection = fitted.project(validation)
    weights = np.asarray(fitted.loadings)
    flipped = weights * [-1, 1]
    alternative = ExploratoryPCA.model_validate({**fitted.model_dump(), "loadings": flipped})
    equivalent = alternative.project(validation)
    np.testing.assert_allclose(projection.scores * [-1, 1], equivalent.scores)
    np.testing.assert_allclose(equivalent.indicators, projection.indicators)
    np.testing.assert_allclose(
        projection.scores.to_numpy() @ weights.T, equivalent.scores.to_numpy() @ flipped.T
    )
    for i, component in enumerate(projection.scores):
        total = (projection.standardized * weights[:, i]).sum(axis=1)
        np.testing.assert_allclose(total, projection.scores[component], atol=1e-14)


def test_many_variables_and_undated_campaigns_from_the_public_generator() -> None:
    # Run the documented generation command independently of the installed numerical package.
    import runpy

    generate = runpy.run_path(str(EXERCISE.parents[1] / "generate_pca_diagnostics.py"))[
        "diagnostic_observations"
    ]
    frame = generate(measures=120, with_time=False, constant=True)
    variables = [c for c in frame if c.startswith("X")]
    assert len(variables) == 120 and "Horodatage" not in frame and frame.Campagne.nunique() == 2
    train = frame[frame.Ensemble == "Apprentissage"]
    with pytest.raises(ConfigurationError, match="constantes"):
        fit_exercise_pca(train, [*variables, "Constante"], 2)
    model = fit_exercise_pca(train, variables, 2)
    projection = model.project(frame)
    assert projection.scores.index.equals(frame.dropna(subset=variables).index)
    np.testing.assert_allclose(
        projection.indicators["T²"],
        (projection.scores.pow(2) / model.eigenvalues[:2]).sum(axis=1),
    )
    residuals = (
        projection.standardized - projection.scores.to_numpy() @ np.asarray(model.loadings).T
    )
    np.testing.assert_allclose(
        residuals.pow(2).sum(axis=1), projection.indicators["SPE"], atol=1e-14
    )


def test_masked_sensors_and_episode_boundaries_in_synthetic_campaigns() -> None:
    from plant_energy_modeler.pca_episodes import EpisodeOptions, episode_table
    from plant_energy_modeler.pca_reconstruction import reconstruct_variable

    frame = pd.read_csv(EXERCISE, parse_dates=["Horodatage"])
    train = frame[frame.Ensemble == "Apprentissage"]
    model = fit_exercise_pca(train, MEASURES, 1)
    analysis = frame[frame.Ensemble == "Analyse"]
    model_scores = model.project(analysis)
    limits = model.project(frame[frame.Ensemble == "Calibration"]).indicators.quantile(0.95)
    biased = analysis[analysis.Scénario == "Mesure biaisée"]
    residuals = reconstruct_variable(model, biased, "X01", masked=True)
    assert residuals["Résidu signé"].median() > 1.4
    stuck = analysis[analysis.Scénario == "Mesure bloquée"]
    estimate = reconstruct_variable(model, stuck, "X02", masked=True)
    assert estimate["Valeur mesurée"].nunique() == 1
    assert estimate["Valeur reconstruite"].std() > 0.5
    ordinary = analysis.index[analysis.Scénario == "Régime représenté"]
    assert model_scores.indicators.loc[ordinary].gt(limits).any(axis=1).mean() < 0.25
    episodes = episode_table(
        model_scores.indicators,
        analysis.Horodatage,
        limits,
        campaign=analysis.Campagne,
        options=EpisodeOptions(max_gap_minutes=15),
    )
    invalid = analysis.index[analysis["X03"].isna()][0]
    assert len(episodes) > 3
    for rows in episodes["Lignes"]:
        segment = frame.loc[list(rows)]
        assert segment.Campagne.nunique() == 1
        assert segment.Horodatage.diff().dt.total_seconds().dropna().le(900).all()
        assert max(rows) < invalid or min(rows) > invalid
