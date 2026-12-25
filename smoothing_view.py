# ruff: noqa: RUF001
"""Preview the same trailing smoothing operation that the analysis will apply."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]

from plant_energy_modeler.preprocessing import (
    ExponentialSmooth,
    PreparedObservations,
    RollingSmooth,
    prepare_exploration,
)
from plant_energy_modeler.timebase import display_timestamps
from plantmv_ui import st

_METHODS = {"EWMA": "ewma", "Moyenne mobile": "mean", "Médiane mobile": "median"}


def _series_controls(prepared: PreparedObservations, key: str) -> tuple[str, str] | None:
    frame = prepared.frame
    numeric: list[str] = frame.select_dtypes(include="number").columns.tolist()
    if not numeric:
        st.info("Le lissage nécessite une variable numérique.")
        return None
    columns: list[str] = frame.columns.tolist()
    dates = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    date_names = {"time", "date", "temps", "horodatage", "datetime", "timestamp"}
    named = [c for c in columns if c.casefold() in date_names]
    default = next(iter(dates or named or columns))
    left, right = st.columns(2)
    variable = left.selectbox("Variable à lisser", numeric, key=key + "_variable")
    clock = right.selectbox(
        "Horodatage du lissage", columns, index=columns.index(default), key=key + "_clock"
    )
    return variable, clock


def _preview(
    frame: pd.DataFrame,
    rows: pd.Index,
    step: ExponentialSmooth | RollingSmooth,
) -> tuple[pd.DataFrame, bool]:
    # Reset only after recording the original source positions. This also handles duplicate dates.
    ordered = frame.iloc[rows][list(dict.fromkeys([step.time_column, step.variable]))].reset_index(
        drop=True
    )
    dates, utc = display_timestamps(ordered[step.time_column])
    if dates.isna().all():
        return pd.DataFrame(columns=["date", "source", "before", "after"]), utc
    smoothed = prepare_exploration(ordered, [step]).frame[step.variable]
    values = pd.to_numeric(ordered[step.variable], errors="coerce").astype(float)
    result = pd.DataFrame(
        {
            "date": dates,
            "source": rows.to_numpy(),
            "before": values.where(np.isfinite(values)),
            "after": smoothed,
        }
    )
    return result.dropna(subset=["date"]).sort_values("date", kind="stable").reset_index(
        drop=True
    ), utc


def _format_value(value: float) -> str:
    return f"{value:.6g}".replace(".", ",") if np.isfinite(value) else "manquante"


@st.fragment
def _preview_chart(
    data: pd.DataFrame,
    variable: str,
    window: int,
    key: str,
    *,
    utc: bool,
) -> None:
    count = len(data)
    st.markdown("#### Aperçu du lissage")
    if count == 1:
        start = end = position = 1
        st.caption("Une observation datée.")
    else:
        bounds_key = key + "_bounds"
        old_start, old_end = st.session_state.get(bounds_key, (1, min(count, 240)))
        start = min(count, max(1, old_start))
        end = min(count, max(start, old_end))
        if bounds_key in st.session_state and (old_start, old_end) != (start, end):
            st.session_state[bounds_key] = (start, end)
        start, end = st.slider(
            "Observations affichées",
            1,
            count,
            value=(1, min(count, 240)),
            key=bounds_key,
            help="Les deux poignées limitent le graphique aux rangs chronologiques choisis.",
        )
        cursor_key = key + "_cursor"
        position = min(end, max(start, st.session_state.get(cursor_key, (start + end) // 2)))
        if start < end:
            if st.session_state.get(cursor_key) != position:
                st.session_state[cursor_key] = position
            position = st.slider("Observation repère", start, end, key=cursor_key)
        else:
            st.caption(f"Observation repère · {position}")
    cursor = position - 1
    region = data.iloc[start - 1 : end]
    current = data.iloc[cursor]
    # A missing measurement interrupts the trailing window, as it does in the core.
    previous = data.iloc[max(0, position - window) : position]
    missing = previous.index[previous["before"].isna()]
    history = previous if missing.empty else previous.loc[previous.index > missing[-1]]
    figure = go.Figure()
    detail_mode = "lines+markers" if len(region) <= 600 else "lines"
    for col, label, color in [
        ("before", "Entrée", "#247596"),
        ("after", "Après lissage", "#bd653b"),
    ]:
        figure.add_scattergl(
            x=region["date"],
            y=region[col],
            customdata=region["source"].to_numpy().reshape(-1, 1),
            text=(region["source"] + 1).astype(str),
            mode=detail_mode,
            name=label,
            line={"color": color, "width": 1.8 if col == "before" else 2.7},
            marker={"size": 5},
            connectgaps=False,
            hovertemplate="%{y:.6g}<br>Ligne source %{text}<extra>%{fullData.name}</extra>",
        )
    date = current["date"]
    if not history.empty:
        figure.add_vrect(
            x0=max(history["date"].iloc[0], region["date"].iloc[0]),
            x1=date,
            fillcolor="#247596",
            opacity=0.10,
            line_width=0,
            layer="below",
        )
    figure.add_vline(x=date, line_width=1.5, line_dash="dot", line_color="#465e68")
    figure.update_layout(
        xaxis_title="Temps (UTC)" if utc else "Temps",
        yaxis_title=variable,
        height=390,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        margin={"l": 45, "r": 18, "t": 48, "b": 40},
    )
    st.plotly_chart(
        figure,
        width="stretch",
        key=key + "_plot",
        config={"displayModeBar": True, "displaylogo": False},
    )
    zone = " UTC" if utc else ""
    st.caption(
        f"Repère du {date:%d/%m/%Y %H:%M:%S}{zone} · ligne source {int(current['source']) + 1} · "
        f"entrée {_format_value(current['before'])} · "
        f"après lissage {_format_value(current['after'])} · "
        f"{len(history)} observation{'s' if len(history) > 1 else ''} dans la fenêtre de calcul."
    )


def smoothing_controls(
    prepared: PreparedObservations, key: str
) -> ExponentialSmooth | RollingSmooth | None:
    pending = key + "_submitted_preview"
    submitted = st.session_state.pop(pending, None)
    chosen = _series_controls(prepared, key)
    if chosen is None:
        return None
    variable, clock = chosen
    method = st.selectbox("Méthode de lissage", list(_METHODS), key=key + "_method")
    slider_key = f"{key}_window_{_METHODS[method]}"
    number_key = slider_key + "_exact"
    default = 120 if method == "EWMA" else 5
    maximum = max(len(prepared.rows), 120, st.session_state.get(number_key) or default)
    settings = st.columns([2, 1, 1.5] if method == "EWMA" else [2, 1])

    def synchronize(source: str, target: str) -> None:
        value = st.session_state.get(source)
        if value is None:
            st.session_state[source] = st.session_state.get(target) or default
        else:
            st.session_state[target] = value

    window = settings[0].slider(
        "Fenêtre de lissage (observations)",
        1,
        maximum,
        value=None if slider_key in st.session_state else default,
        key=slider_key,
        on_change=synchronize,
        args=(slider_key, number_key),
    )
    settings[1].number_input(
        "Fenêtre exacte",
        min_value=1,
        value=None if number_key in st.session_state else default,
        step=1,
        key=number_key,
        on_change=synchronize,
        args=(number_key, slider_key),
        help="Nombre exact d’observations dans la fenêtre de calcul.",
    )
    if method == "EWMA":
        alpha = settings[2].slider(
            "Poids de la dernière valeur",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.0001,
            format="%.4f",
            key=key + "_alpha",
        )
        step: ExponentialSmooth | RollingSmooth = ExponentialSmooth(
            variable=variable,
            time_column=clock,
            window=window,
            alpha=alpha,
        )
    else:
        step = RollingSmooth(
            variable=variable,
            time_column=clock,
            window=window,
            method="mean" if method == "Moyenne mobile" else "median",
        )
    guidance = {
        "EWMA": "Une fenêtre plus longue conserve davantage d’historique. "
        "Un poids élevé suit plus rapidement les variations de la dernière mesure.",
        "Moyenne mobile": "Chaque mesure de la fenêtre reçoit le même poids. "
        "Une fenêtre plus longue atténue davantage les fluctuations rapides.",
        "Médiane mobile": "La médiane atténue les pics isolés. "
        "Une fenêtre plus longue tient compte d’un plus grand nombre de mesures.",
    }
    st.caption(guidance[method])
    if prepared.rows.empty:
        st.info("Aucune observation retenue à cette étape.")
        return None
    preview, utc = _preview(prepared.frame, prepared.rows, step)
    if preview.empty:
        st.info(
            f"La colonne « {clock} » ne contient aucun horodatage lisible parmi les "
            "observations retenues. Choisissez une colonne de dates et heures."
        )
        return None
    if not preview["before"].notna().any():
        st.info("Aucune mesure finie à un horodatage lisible pour cette variable.")
        return None
    st.caption(
        f"{len(preview)} observations datées sur {len(prepared.rows)} lignes retenues. "
        "La fenêtre suit l’ordre chronologique et redémarre après une mesure manquante."
    )
    preview_key = key + "_" + hashlib.sha256(f"{clock}/{variable}".encode()).hexdigest()[:12]
    _preview_chart(preview, variable, window, preview_key, utc=utc)
    st.caption(
        "L’enregistrement ajoute le lissage à la préparation sur toutes les lignes retenues. "
        "Les poignées des observations affichées limitent seulement l’aperçu."
    )
    # A click belongs to the preview that was visible before Streamlit's rerun.
    # Another session can change the preparation between that preview and this click.
    signature = hashlib.sha256(step.model_dump_json().encode())
    signature.update(pd.util.hash_pandas_object(preview, index=False).to_numpy().tobytes())
    preview_id = signature.digest()
    st.button(
        "Enregistrer le lissage",
        type="primary",
        key=key + "_save",
        on_click=st.session_state.update,
        args=({pending: preview_id},),
    )
    if submitted is not None and submitted != preview_id:
        st.warning(
            "Les données ou les réglages ont changé. Vérifiez le nouvel aperçu "
            "avant de l’enregistrer."
        )
    return step if submitted == preview_id else None
