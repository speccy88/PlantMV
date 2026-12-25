# ruff: noqa: RUF001
"""Explain the retention criteria shared by tabular sensors and energy candidates."""

import pandas as pd

from plant_energy_modeler.predictor_reduction import (
    COEFFICIENT,
    GAIN,
    PERMUTATION,
    TRY_REMOVAL,
    VIP,
    review_predictors,
)
from plant_energy_modeler.reporting import ReportTables
from plantmv_ui import st


def review_table(evidence: pd.DataFrame, key: str) -> list[str]:
    controls = st.columns(len(evidence.columns) + int(VIP in evidence))
    fields = {
        COEFFICIENT: ("Minimum du coefficient normalisé absolu", 0.1),
        VIP: ("IVP minimale", 0.8),
        GAIN: ("Gain normalisé minimal", 0.0),
        PERMUTATION: ("Hausse minimale de RMSE normalisée", 0.0),
    }
    thresholds = {}
    for field, column in zip(evidence.columns, controls, strict=False):
        label, default = fields[field]
        thresholds[field] = column.number_input(
            label, value=default, min_value=0.0, step=0.01, key=f"{key}_{field}"
        )
    require_all = True
    if VIP in evidence:
        require_all = (
            controls[-1].selectbox(
                "Combiner les critères de conservation", ["ET", "OU"], key=f"{key}_logic"
            )
            == "ET"
        )
        st.caption(
            "Avec ET, une variable doit atteindre les deux seuils pour être proposée à la "
            "conservation. Avec OU, un seul suffit. Les valeurs 0,1 et 0,8 sont des repères "
            "de formation ajustables."
        )
    if GAIN in evidence:
        st.caption(
            "Le gain mesure l’amélioration des découpages des arbres à l’apprentissage. "
            "Au seuil zéro, un prédicteur de gain nul est proposé au retrait."
        )
    if PERMUTATION in evidence:
        st.caption(
            "Une faible hausse de l’erreur après permutation suggère une entrée à tester. "
            "Le calcul utilise trois permutations sur au plus 512 observations "
            "d’apprentissage et exprime la hausse en écarts-types de la cible."
        )
    reviewed = review_predictors(evidence, thresholds, require_all=require_all)
    candidates = reviewed["Proposition"].eq(TRY_REMOVAL)
    st.dataframe(
        reviewed.sort_values("Proposition", key=lambda s: s.ne(TRY_REMOVAL), kind="stable")
        .rename_axis("Prédicteur")
        .reset_index(),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Deux capteurs corrélés peuvent se partager l’information. Testez d’abord un "
        "retrait à la fois et vérifiez la précision sur des observations ultérieures."
    )
    return reviewed.index[~candidates].tolist()


def review_energy_predictors(view: ReportTables, key: str) -> None:
    """Use training scales to compare raw energy-model coefficients across units."""
    with st.expander("Quels termes X tester au retrait ?", on_change="rerun") as panel:
        if not panel.open:
            return
        method = st.radio(
            "Modèle énergétique à examiner",
            ["PLS", "OLS"],
            horizontal=True,
            key=f"energy_reduce_method_{key}",
        )
        terms = view.pls_terms.set_index("term")
        training = view.predictions.loc[view.predictions["split"].eq("train"), "actual"]
        sigma = training.std(ddof=1)
        if pd.isna(sigma) or sigma <= 0 or "x_scale_sample_std_training" not in terms:
            st.info("Les échelles d’apprentissage nécessaires au calcul sont indisponibles.")
            return
        raw = (
            terms["coefficient_original_space"]
            if method == "PLS"
            else view.ols_coefficients.set_index("term")["estimate"].reindex(terms.index)
        )
        evidence = (raw * terms["x_scale_sample_std_training"] / sigma).abs().to_frame(COEFFICIENT)
        if method == "PLS":
            evidence[VIP] = terms["vip"]
        review_table(evidence, f"energy_review_{method}_{key}")
        st.write(
            "Pour tester un retrait, ouvrez **Modèles OLS et PLS**, ajustez les **Termes X** "
            "et enregistrez un nouveau candidat avec la même cible, les mêmes filtres et "
            "les mêmes périodes. Dans **Résultats et export**, comparez les erreurs après "
            "avoir vérifié que les dates d’apprentissage et de validation coïncident."
        )
