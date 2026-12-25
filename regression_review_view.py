# ruff: noqa: RUF001
"""French, opt-in OLS diagnostics for the energy results workspace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.features import PERIOD_START_UTC as TIME
from plant_energy_modeler.regression_review import (
    RegressionOptions,
    RegressionReview,
    review_regression,
)
from plant_energy_modeler.workbench import SavedCandidate
from plantmv_ui import st, translate

_ERRORS = (PlantEnergyModelerError, KeyError, ValueError, TypeError, np.linalg.LinAlgError)
_HEADERS = {
    "stage": "Étape",
    "terms": "Prédicteurs cumulés",
    "n_train": "N entraîn.",
    "n_validation": "N valid.",
    "r2_train": "R² entraîn.",
    "delta_r2": "Gain de R²",
    "rmse_validation": "RMSE valid.",
    "delta_rmse": "Variation RMSE",
    "bias_validation": "Biais valid.",
    "local": "Heure locale",
    "observation_index": "ID",
    "actual": "Réel",
    "fitted": "Prédit",
    "residual": "Résidu",
    "leverage": "Levier",
    "studentized": "Résidu studentisé",
    "cook_d": "D de Cook",
    "term": "Terme",
    "estimate": "Coefficient",
    "se_ols": "ET classique",
    "se_hc3": "ET HC3",
    "se_hac": "ET HAC",
    "lag": "Retard",
    "hours": "Heures écoulées",
    "pairs": "Paires",
    "correlation": "Corrélation",
    "first_utc": "Début UTC",
    "last_utc": "Dernière période UTC",
    "n": "Périodes",
    "reference": "Candidat",
    "sensitivity": "Sensibilité",
    "change": "Écart de prévision",
    TIME: "Période UTC",
}


def _table(df: pd.DataFrame) -> None:
    display = df.rename(columns=_HEADERS)
    if "Étape" in display:
        display["Étape"] = display["Étape"].map(translate)
    st.dataframe(display, width="stretch", hide_index=True)


def _scatter(frame: pd.DataFrame, row: int, x: str, y: str, label: str, key: str) -> None:
    fig = go.Figure()
    for data, colour, size in [
        (frame, "#18756F", 6),
        (frame.loc[[row]], "#C65313", 12),
    ]:
        fig.add_scatter(
            x=data[x],
            y=data[y],
            text=data["local"],
            mode="markers",
            marker={"size": size, "color": colour},
            hovertemplate="%{text}<br>%{x} · %{y:.5g}<extra></extra>",
        )
    fig.update_layout(
        showlegend=False,
        height=250,
        title=label,
        margin={"l": 12, "r": 12, "t": 50, "b": 14},
        xaxis_title="Quantile normal" if x == "normal_quantile" else _HEADERS[x],
        yaxis_title=_HEADERS[y],
    )
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def _observation(candidate: SavedCandidate, review: RegressionReview, key: str) -> int:
    frame = review.influence
    ranked = frame.sort_values("cook_d", ascending=False, kind="stable")

    def option(row: int) -> str:
        value = frame.at[row, "cook_d"]
        cook = f"{value:.5g}" if pd.notna(value) else "indéfini"
        return f"{frame.at[row, 'local']}  ·  D de Cook {cook}  ·  ID {row}"

    selected = st.selectbox(
        "Période d’entraînement par influence décroissante",
        ranked.index.tolist(),
        format_func=option,
        key=f"{key}_point",
    )
    row = int(selected)
    if frame["cook_d"].isna().any():
        st.warning(
            "Une variance résiduelle négligeable ou un levier unitaire rend certains "
            "diagnostics indéfinis. Une cellule vide ne signifie pas zéro."
        )
    st.caption(
        "Le levier mesure le caractère inhabituel des entrées. La distance de Cook mesure "
        "l’effet d’un retrait sur l’ajustement. Le point orange correspond à la période choisie."
    )
    metrics = st.columns(4)
    for col, name in zip(metrics, ["residual", "leverage", "studentized", "cook_d"], strict=True):
        value = frame.at[row, name]
        col.metric(_HEADERS[name], f"{value:.4g}" if pd.notna(value) else "Indéfini")
    _scatter(frame, row, TIME, "residual", "Résidus d’entraînement", f"{key}_time")
    left, right = st.columns(2)
    with left:
        _scatter(frame, row, "fitted", "residual", "Dispersion des résidus", f"{key}_fit")
    with right:
        _scatter(
            frame, row, "normal_quantile", "residual", "Diagramme quantile-quantile", f"{key}_qq"
        )
    st.caption(
        "Une dispersion en éventail suggère une variance instable. Des écarts à une droite "
        "sur le diagramme des quantiles invitent à vérifier la distribution des résidus."
    )
    with st.expander("Mesures de la période et classement complet"):
        features = candidate.report_inputs.prepared_features
        source = features.loc[features[TIME].eq(frame.at[row, TIME])].iloc[0]
        _table(pd.DataFrame({"Mesure": source.index, "Valeur": source.astype(str).to_numpy()}))
        _table(ranked.drop(columns=[TIME, "normal_quantile"]))
    return row


def _sensitivity(
    candidate: SavedCandidate,
    review: RegressionReview,
    row: int,
    options: RegressionOptions,
    key: str,
) -> RegressionReview:
    if not st.checkbox("Simuler le retrait de la période choisie", key=f"{key}_simulate"):
        return review
    reason = st.text_input(
        "Motif de la simulation",
        key=f"{key}_reason_{row}",
        help="Décrivez un événement de procédé ou une vérification de données.",
    ).strip()
    if not reason:
        st.info("Précisez le motif avant la simulation. Le candidat reste inchangé.")
        return review
    try:
        scenario = review_regression(
            candidate,
            RegressionOptions(
                blocks=options.blocks,
                max_lag=options.max_lag,
                omitted_utc=review.influence.at[row, TIME].to_pydatetime(),
                reason=reason,
            ),
        )
    except _ERRORS as exc:
        st.warning(f"Simulation indisponible. {exc}")
        return review
    st.markdown("**Effet du retrait sur les mêmes périodes de validation**")
    _table(scenario.stages.tail(2).drop(columns=["terms", "delta_r2", "r2_train"]))
    st.caption(
        "Le dernier bloc correspond au candidat complet. Une variation de RMSE positive "
        "signale une dégradation. Le retrait simulé ne modifie ni le filtre ni le candidat."
    )
    with st.expander("Prévisions de validation avec et sans retrait"):
        _table(scenario.validation)
    return scenario


def _blocks(review: RegressionReview) -> None:
    sample = review.metadata["sample"]
    st.write(
        f"{sample['input_row_count']} périodes initiales, "
        f"{sample['feature_002_included_count']} après filtrage. "
        f"{sample['complete_case_excluded_from_included_count']} ligne(s) incomplète(s) "
        f"et {sample['outside_split_count']} hors des plages. "
        "Tous les blocs utilisent les mêmes dates."
    )
    stages = review.stages
    _table(stages.drop(columns="terms"))
    st.caption(
        "Chaque bloc ajoute ses termes aux précédents. La variation de RMSE est calculée "
        "par rapport au bloc précédent. Le biais vaut la moyenne du réel moins le prédit."
    )
    if len(stages) > 1:
        change = stages.iloc[-1]["rmse_validation"] - stages.iloc[0]["rmse_validation"]
        st.write(f"Du premier au dernier bloc, la RMSE de validation varie de {change:+.5g}.")
    st.markdown("**Évolution des coefficients dans les unités d’origine**")
    _table(
        review.coefficients.pivot(index="term", columns="stage", values="estimate")
        .reindex(columns=stages["stage"])
        .reset_index()
    )
    st.caption(
        "La constante est nommée intercept. Une case vide indique un terme absent du bloc. "
        "Le gain de R² dépend de l’ordre de saisie. Les effets ne sont pas forcément causaux."
    )
    _table(stages[["stage", "terms"]])


def _dependence(review: RegressionReview) -> None:
    st.markdown("**Erreurs-types des coefficients du candidat complet**")
    _table(review.errors)
    st.write(review.metadata["hac_note"])
    st.caption(
        "HC3 tient compte d’une variance non constante, sauf en cas de levier unitaire. "
        "HAC tient aussi compte de la dépendance temporelle sur une série régulière. "
        "Ces estimations de sensibilité sont fragiles sur de petits échantillons et ne "
        "modifient aucun test enregistré."
    )
    st.markdown("**Corrélation de Pearson entre résidus d’entraînement décalés**")
    st.caption(
        "Aucune paire ne traverse une lacune. Les jours de 23 ou 25 heures sont distingués. "
        "La corrélation reste vide avec moins de trois paires ou une série constante. "
        "Les paires peuvent se chevaucher."
    )
    _table(review.lags)
    with st.expander("Séquences d’entraînement continues"):
        _table(review.segments)


def render_regression_review(candidate: SavedCandidate) -> None:
    """Compute nothing when browsing an archived result without opting into diagnostics."""
    key = f"regression_review_{candidate.candidate_id}"
    if not st.checkbox(
        "Examiner la régression OLS",
        key=key,
        help="Recalcul exploratoire à partir des données archivées du candidat.",
    ):
        return
    st.markdown("### Diagnostic de la régression OLS")
    st.info(
        "Les ajustements exploratoires utilisent les lignes archivées du candidat. "
        "Si ces comparaisons orientent le choix du modèle, réservez une nouvelle période "
        "pour le test final. Le modèle PLS et les contrôles enregistrés restent inchangés."
    )
    try:
        terms = candidate.manifest["recipe"]["model_terms"]
        with st.expander("Ordre des blocs et retard maximal"):
            st.caption(
                "Attribuez le même numéro aux termes à introduire ensemble. "
                "Les blocs sont ajoutés par numéro croissant."
            )
            blocks = {}
            for i, term in enumerate(terms):
                blocks[term] = st.selectbox(
                    f"Bloc de {term}",
                    list(range(1, len(terms) + 1)),
                    index=i,
                    key=f"{key}_block_{i}",
                )
            lag = int(
                st.number_input(
                    "Retard maximal en périodes",
                    min_value=1,
                    max_value=168,
                    value=7,
                    key=f"{key}_lag",
                )
            )
        options = RegressionOptions(blocks=blocks, max_lag=lag)
        review = review_regression(candidate, options)
    except _ERRORS as exc:
        st.warning(f"Diagnostic OLS indisponible. {exc}")
        return
    target = review.metadata["target"]
    unit = "MWh" if target == "target_energy_mwh" else "unité de la cible"
    st.caption(
        f"Cible {target} · Erreurs en {unit} · Heure locale {review.metadata['timezone']} · "
        "Résidu = réel − prédit"
    )
    influence, blocks_tab, dependence = st.tabs(
        ["Influence des observations", "Blocs de prédicteurs", "Dépendance des résidus"]
    )
    with influence:
        row = _observation(candidate, review, key)
        exported = _sensitivity(candidate, review, row, options, key)
    with blocks_tab:
        _blocks(review)
    with dependence:
        _dependence(review)
    st.download_button(
        "Télécharger le diagnostic OLS en JSON",
        data=exported.to_json(),
        file_name=f"diagnostic-ols-{candidate.candidate_id}.json",
        mime="application/json",
        key=f"{key}_download",
    )
    st.caption(
        "Le fichier contient les dates, les résultats, les paramètres et, le cas échéant, "
        "le motif de la simulation. Conservez-le avec les données du projet."
    )
