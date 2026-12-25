# ruff: noqa: RUF001
"""Campaign independence, matching, common support and multiplicity."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats  # type: ignore[import-untyped]
from statsmodels.stats.anova import AnovaRM

from examples.essais_procede import example_frame
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.trial_analysis import TrialRecipe, compare_campaigns


def recipe() -> TrialRecipe:
    return TrialRecipe(
        campaign="campagne",
        condition="configuration",
        outcome="kwh_t",
        unit="kWh/t",
        levels=("0", "1"),
        aggregation="mean",
    )


def test_welch_invariant_to_sampling_frequency() -> None:
    frame = example_frame()
    spec = recipe()
    result = compare_campaigns(frame, spec)
    duplicate = compare_campaigns(pd.concat([frame, frame]), spec)
    pd.testing.assert_frame_equal(result.tables["Contrastes"], duplicate.tables["Contrastes"])
    assert result.tables["Conditions"]["Unités"].tolist() == [32, 32]
    g = frame.groupby("campagne").mean(numeric_only=True)
    a, b = g.loc[g.configuration == 0, "kwh_t"], g.loc[g.configuration == 1, "kwh_t"]
    expected = stats.ttest_ind(b, a, equal_var=False)
    pair = result.tables["Contrastes"].iloc[0]
    assert pair.p == pytest.approx(expected.pvalue)
    assert pair["IC 95 % bas"] == pytest.approx(expected.confidence_interval().low)
    assert pair["Écart moyen"] == pytest.approx(-8.2946157351)
    assert TrialRecipe.model_validate(result.export()["recipe"]) == spec
    json.dumps(result.export(), allow_nan=False)


def test_ratio_of_sums_and_incomplete_campaign() -> None:
    df = example_frame().iloc[:144].copy()
    df["tonnes"] = np.arange(1, len(df) + 1)
    df.loc[0, "kwh_t"] = np.nan
    spec = recipe().model_copy(update={"aggregation": "ratio", "denominator": "tonnes"})
    result = compare_campaigns(df, spec)
    assert result.tables["Conditions"]["Unités"].to_list() == [2, 3]
    second = df.iloc[24:48]
    assert result.tables["Unités analysées"]["Valeur"].iloc[0] == pytest.approx(
        second.kwh_t.sum() / second.tonnes.sum()
    )
    df.loc[30, "tonnes"] = 0
    with pytest.raises(ConfigurationError, match="positif"):
        compare_campaigns(df, spec)


def paired_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "campagne": np.repeat(list("abcdefg"), 3),
            "configuration": np.tile(["0", "1", "2"], 7),
            "kwh_t": [10, 12, 15, 9, 10, 9, 8, 7, 10, 3, 5, 6, 2, 4, 7, 5, 3, 6, 8, 11, 10],
        }
    )


def test_pairing_and_duplicate_rejection() -> None:
    frame = paired_frame().iloc[:-2]
    single = recipe().model_copy(update={"aggregation": "one"})
    with pytest.raises(ConfigurationError, match="communes"):
        compare_campaigns(frame, single)
    paired = single.model_copy(update={"design": "paired"})
    with pytest.raises(ConfigurationError, match="double"):
        compare_campaigns(pd.concat([frame, frame.iloc[:1]]), paired)
    result = compare_campaigns(frame.sample(frac=1, random_state=3), paired)
    assert result.tables["Blocs incomplets"].Bloc.tolist() == ["g"]
    p = stats.ttest_rel([12, 10, 7, 5, 4, 3], [10, 9, 8, 3, 2, 5]).pvalue
    assert result.tables["Contrastes"].p.iloc[0] == pytest.approx(p)


@pytest.mark.parametrize(
    "paired,ranks", [(False, False), (True, False), (False, True), (True, True)]
)
def test_multiple_groups_and_holm(paired: bool, ranks: bool) -> None:
    frame = paired_frame()
    if not paired:
        frame["campagne"] = frame.index
    spec = recipe().model_copy(
        update={
            "design": "paired" if paired else "independent",
            "levels": ("0", "1", "2"),
            "ranks": ranks,
        }
    )
    result = compare_campaigns(frame, spec)
    groups = [part.kwh_t.to_numpy() for _, part in frame.groupby("configuration")]
    omnibus = result.tables["Test global"].iloc[0]
    if paired and not ranks:
        test = AnovaRM(frame, "kwh_t", "campagne", within=["configuration"]).fit()
        assert omnibus["F"] == pytest.approx(test.anova_table["F Value"].iloc[0])
        assert 0.5 <= omnibus.epsilon <= 1
    elif ranks:
        expected = (stats.friedmanchisquare if paired else stats.kruskal)(*groups)
        assert omnibus.p == pytest.approx(expected.pvalue)
    else:
        assert omnibus.Test == "ANOVA de Welch"
    table = result.tables["Contrastes"]
    assert (table["p Holm"] >= table.p).all() and len(table) == 3


def test_grade_adjustment_no_extrapolation_and_reversed_effects() -> None:
    df = example_frame()
    spec = recipe().model_copy(
        update={
            "grade": "grade",
            "design": "adjusted",
            "baseline": "charge",
            "different_slopes": True,
        }
    )
    result = compare_campaigns(df, spec)
    by_grade = result.tables["Contrastes par grade"]
    assert by_grade["Écart estimé"].values == pytest.approx([-22.004688, 5.415457])
    assert by_grade["Charge cible"].eq(53.5).all()
    assert result.tables["Interaction configuration × grade"].p.iloc[0] < 0.001
    assert "p Holm interaction charge" in by_grade
    df.loc[df.configuration.eq(1) & df.grade.eq(0), "charge"] += 100
    unsupported = compare_campaigns(df, spec)
    assert unsupported.tables["Contrastes par grade"].Grade.to_list() == ["1"]
    assert "Aucune plage" in unsupported.tables["Couverture par grade"]["État"].iloc[0]
    df.loc[0, "charge"] = -10
    with pytest.raises(ConfigurationError, match="initiale"):
        compare_campaigns(df, spec)


def test_sparse_load_trimming_does_not_extrapolate() -> None:
    df = pd.DataFrame(
        {
            "campagne": range(8),
            "configuration": [0] * 4 + [1] * 4,
            "grade": "A",
            "charge": [1, 2, 10, 101, 0, 99, 100, 101],
            "kwh_t": [13, 14, 12, 16, 12, 14, 16, 18],
        }
    )
    spec = recipe().model_copy(
        update={"grade": "grade", "design": "adjusted", "baseline": "charge"}
    )
    result = compare_campaigns(df, spec)
    assert "Contrastes par grade" not in result.tables
    assert "Charge cible" in result.tables["Couverture par grade"]["État"].iloc[0]
