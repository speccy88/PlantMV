"""Rank Pearson coefficients for one reference and select a pair for inspection."""

from __future__ import annotations

import altair as alt
import pandas as pd

from analysis_display import AnalysisDisplayStore
from plant_energy_modeler.correlations import reference_pearson
from plantmv_ui import st


def render_reference_correlations(
    measurements: pd.DataFrame, display: AnalysisDisplayStore, key: str
) -> tuple[str, str, float]:
    variables = measurements.columns.tolist()
    settings = display.settings
    reference_key, compared_key = f"{key}_reference", f"{key}_compared"
    if st.session_state.get(reference_key) not in variables:
        saved = settings.correlation_reference
        st.session_state[reference_key] = saved if saved in variables else variables[0]
    ref_col, sort_col, value_col = st.columns([2, 1, 1.25], vertical_alignment="bottom")
    reference = ref_col.selectbox("Variable de référence", variables, index=None, key=reference_key)
    orders = ["Croissant", "Décroissant"]
    order = sort_col.selectbox(
        "Ordre des coefficients",
        orders,
        index=int(settings.correlation_descending),
        key=f"{key}_order",
    )
    absolute = value_col.checkbox(
        "Valeur absolue |r|",
        value=settings.correlation_absolute,
        key=f"{key}_absolute",
        help="Classe et affiche les barres selon |r|. La couleur indique le signe de r.",
    )
    descending = order == "Décroissant"
    display.save(
        correlation_reference=reference,
        correlation_descending=descending,
        correlation_absolute=absolute,
    )
    ranked = reference_pearson(measurements, reference)
    ranked["valeur"] = ranked.r.abs() if absolute else ranked.r
    ranked.sort_values("valeur", ascending=not descending, kind="stable", inplace=True)
    valid = ranked.dropna(subset=["r"]).reset_index()
    missing = len(ranked) - len(valid)
    if not valid.empty:
        st.caption(
            "Le bleu indique un lien négatif et le rouge un lien positif. "
            "Cliquez sur une barre pour examiner les observations de la paire."
        )
        pick = alt.selection_point(
            name="barre", fields=["variable"], on="click", toggle=False, clear=False
        )
        chart = (
            alt.Chart(valid)
            .mark_bar()
            .encode(
                x=alt.X(
                    "variable:N",
                    title=None,
                    sort=valid.variable.tolist(),
                    axis=alt.Axis(labelAngle=-55, labelLimit=210, labelOverlap=False),
                ),
                y=alt.Y(
                    "valeur:Q",
                    title="|r| de Pearson" if absolute else "r de Pearson",
                    scale=alt.Scale(domain=[0 if absolute else -1, 1]),
                ),
                color=alt.condition(alt.datum.r < 0, alt.value("#2166ac"), alt.value("#b2182b")),
                tooltip=[
                    alt.Tooltip("variable:N", title="Variable"),
                    alt.Tooltip("r:Q", title="r signé", format=".4f"),
                    alt.Tooltip("n:Q", title="Paires finies", format="d"),
                ],
            )
            .add_params(pick)
        )
        chart_key = f"{key}_bars"

        def choose_bar() -> None:
            selected = st.session_state.get(chart_key, {}).get("selection", {}).get("barre", [])
            if selected and selected[-1].get("variable") in variables:
                st.session_state[compared_key] = selected[-1]["variable"]

        wide = len(valid) > 30
        with st.container(height=370 if wide else "content", border=False):
            st.altair_chart(
                chart.properties(height=320, **({"width": alt.Step(27)} if wide else {})),
                width="content" if wide else "stretch",
                theme=None,
                key=chart_key,
                selection_mode="barre",
                on_select=choose_bar,
            )
    if missing:
        st.caption(
            f"Coefficients indéfinis dans le tableau ({missing}). Le calcul exige au moins "
            "deux paires finies et une variance non nulle pour chacune des deux mesures."
        )
    with st.expander("Tableau des corrélations avec la référence"):
        table = ranked.rename(columns={"r": "r de Pearson", "n": "Paires finies"})
        if absolute:
            table = table.rename(columns={"valeur": "|r|"})
        else:
            table = table.drop(columns="valeur")
        st.dataframe(table.rename_axis("Variable"), width="stretch")
    st.markdown("#### Nuage de points de la paire")
    if st.session_state.get(compared_key) not in variables:
        saved = settings.correlation_compared
        default = next((name for name in variables if name != reference), reference)
        st.session_state[compared_key] = saved if saved in variables else default
    compared = st.selectbox("Variable comparée", variables, index=None, key=compared_key)
    display.save(correlation_compared=compared)
    return reference, compared, ranked.at[compared, "r"]
