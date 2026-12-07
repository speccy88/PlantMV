import pandas as pd


def frozen_energy_sample():
    """Small invented data with all five follow-up statuses and a local clock change."""
    model = {
        "terms": ["Q", "Z_Q_1"],
        "coefficients": {"Constante": 1.0, "Q": 0.5, "Z_Q_1": -2.0},
        "fit_target": "Y MWh",
        "design": "H * [1, terms]",
        "additional_intercept": False,
        "reference_mask": "retenu_reference_2025",
        "n": 4,
        "n_terms": 2,
        "prediction_unit": "MW mean x H -> MWh",
        "reference_stats": {"R2": 0.8, "CV_pct": 3.0, "rho": 0.0, "n_effectif": 4.0},
    }
    spec = {"primary_model": "Essai", "timezone": "America/Toronto", "models": {"Essai": model}}
    filters = {
        "reference": {
            "start_local_inclusive": "2025-01-01",
            "end_local_exclusive": "2026-01-01",
            "timezone": "America/Toronto",
            "fit_mask_column": "retenu_reference_2025",
        },
        "R4": {
            "Q_daily_min_t_j_inclusive": 100,
            "Q_hourly_min_t_j_inclusive": 100,
            "V_MP5_hourly_min_m_min_exclusive": 500,
            "D_MP5_hourly_min_t_j_exclusive": 100,
            "minimum_qualifying_hours_each": 1,
            "PTM_and_MP5_need_not_be_simultaneous": True,
            "MP5_speed_and_feed_must_be_simultaneous": True,
            "no_imputation": True,
        },
        "followup_archive": {
            "start_local_inclusive": "2026-01-01",
            "end_local_exclusive": "2027-01-01",
            "tariff_CAD_per_kWh": 0.1,
            "closed_days_only": True,
            "keep_negative_savings": True,
            "coefficients_frozen": True,
        },
    }
    reference = pd.DataFrame(
        {
            "date_locale": pd.date_range("2025-01-01", periods=5),
            "H": [24] * 5,
            "Q": [100, 90, 95, 105, 65],
            "Z_Q_1": [1.0, 0, 0, 0, 0],
            "Y": [1210, 1120, 1190, 1280, 700],
            "retenu_reference_2025": [True] * 4 + [False],
        }
    )
    followup = pd.DataFrame(
        {
            "date_locale": pd.date_range("2026-03-08", periods=5),
            "H": [23, 24, 24, 24, 24],
            "Q": [95.0, 40, None, 110, 50],
            "Y": [1100, 460, 500, None, 700],
            "E_observee_MWh": [1100, 460, 500, 600, 700],
            "Z_Q_1": [1.0, 1, 1, None, 0],
            "Q_max": [100, 65, 50, 160, 110],
            "heures_MP5_alimentee": [1, 0, 1, 0, 0],
            "Q_complet": [True, True, False, True, True],
            "MP5_determinee": [True, False, True, True, False],
        }
    )
    return spec, filters, reference, followup
