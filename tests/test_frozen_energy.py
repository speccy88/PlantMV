import numpy as np
import pandas as pd
import pytest
from frozen_energy_sample import frozen_energy_sample

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.frozen_energy import evaluate_frozen_energy, validate_frozen_definition


def test_followup_uses_frozen_terms_dst_and_all_eligibility_statuses():
    spec, filters, _, frame = frozen_energy_sample()
    frame["Essai_pred_MWh"] = frame["statut_R4"] = frame["retenu_R4"] = 99
    result = evaluate_frozen_energy(frame.iloc[::-1], spec, filters)
    assert result.model_name == "Essai"
    assert result.daily.statut.tolist() == [1, 2, 3, 4, 5]
    predicted = 23 * (1 + 0.5 * 95 - 2)
    assert result.daily.reference_MWh.iloc[0] == pytest.approx(predicted)
    assert result.daily.reference_MWh.iloc[1:].isna().all()
    residual = predicted - 1100
    assert result.summary["economie_MWh"] == pytest.approx(residual)
    assert residual < 0 and result.summary["subvention_CAD"] == pytest.approx(100 * residual)
    assert result.summary["couverture_pct"] == pytest.approx(
        100 * 1100 / (1100 + 460 + 500 + 600 + 700)
    )
    assert result.summary["incertitude_MWh"] > 0
    assert np.isnan(result.summary["FSU_pct"])
    assert result.daily.cumul_GWh.tolist() == pytest.approx([residual / 1000] * 5)
    assert result.monthly.loc[0, "mois"] == "2026-03"


def test_reference_residual_and_followup_coverage_when_partial_column_is_missing():
    spec, filters, ref, followup = frozen_energy_sample()
    result = evaluate_frozen_energy(ref, spec, filters, period="reference")
    assert result.summary["jours_retenus"] == 4
    assert result.daily.economie_MWh.iloc[0] == (1 + 0.5 * 100 - 2) * 24 - 1210
    assert np.isnan(result.summary["FSU_pct"]) and result.daily.subvention_CAD.isna().all()
    followup.loc[0, "Y"] = 1000
    followup.loc[0, "E_observee_MWh"] = np.nan
    result = evaluate_frozen_energy(followup, spec, filters)
    assert result.daily.observee_MWh.iloc[0] == 1000
    assert result.summary["FSU_pct"] == pytest.approx(
        100 * result.summary["incertitude_MWh"] / result.summary["economie_MWh"]
    )
    followup.loc[0, "E_observee_MWh"] = 500
    with pytest.raises(ConfigurationError, match="énergies"):
        evaluate_frozen_energy(followup, spec, filters)


def test_empty_slice_and_no_retained_day_have_no_fabricated_savings():
    spec, filters, _, frame = frozen_energy_sample()
    for subset in [frame.iloc[:0], frame.iloc[1:]]:
        result = evaluate_frozen_energy(subset, spec, filters)
        assert result.summary["jours"] == len(subset)
        assert result.summary["jours_retenus"] == 0
        assert np.isnan(result.summary["economie_MWh"]) and np.isnan(result.summary["FSU_pct"])
    frame.loc[4, "heures_MP5_alimentee"] = np.nan
    frame.loc[4, "MP5_determinee"] = True
    assert evaluate_frozen_energy(frame, spec, filters).daily.statut.iloc[4] == 5


def test_reject_bad_units_dates_term_lists_and_durations():
    spec, filters, _, frame = frozen_energy_sample()
    for invalid in [frame.assign(H=24), frame.assign(date_locale=pd.NaT), frame.drop(columns="Q")]:
        with pytest.raises(ConfigurationError):
            evaluate_frozen_energy(invalid, spec, filters)
    model = spec["models"]["Essai"]
    for key, value in [
        ("prediction_unit", "kW"),
        ("terms", ["Q", "Q"]),
        ("coefficients", {"Constante": 15, "Q": 1}),
        ("additional_intercept", True),
    ]:
        changed = {**spec, "models": {"Essai": {**model, key: value}}}
        with pytest.raises(ConfigurationError):
            validate_frozen_definition(changed, filters)
