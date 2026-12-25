"""Color controls shared by the observation score plots."""

from __future__ import annotations

import pandas as pd

from analysis_display import AnalysisDisplayStore
from plantmv_ui import st

_GROUP = "Par groupe"
_VALUE = "Par valeur de variable"


def score_color_title(frame: pd.DataFrame, column: str) -> str:
    unit = frame.attrs.get("plantmv_units", {}).get(column)
    return f"{column} ({unit})" if unit else column


def score_color_variable(
    frame: pd.DataFrame, display: AnalysisDisplayStore | None, *, key: str = "pca"
) -> str | None:
    columns: list[str] = [
        name
        for name, values in frame.items()
        if (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values))
        or (
            pd.api.types.is_string_dtype(values.dtype)
            and pd.to_numeric(values, errors="coerce").notna().any()
        )
    ]
    if not columns:
        return None
    saved = display.settings if display else None
    variable = saved.pca_color if saved else None
    # Older sheets stored only the variable name when a continuous scale was active.
    previous_mode = (saved.pca_color_mode if saved else None) or (
        _VALUE if variable in columns else _GROUP
    )
    mode_key = f"{key}_color_mode"
    column_key = f"{key}_color"
    if display:
        mode_key, column_key = display.widget(mode_key), display.widget(column_key)
    mode = st.radio(
        "Couleur des observations",
        [_GROUP, _VALUE],
        index=int(previous_mode == _VALUE),
        horizontal=True,
        key=mode_key,
    )
    if mode == _GROUP:
        if display and previous_mode != _GROUP:
            display.save(pca_color_mode=mode)
        st.caption("Chaque groupe utilise sa couleur. Les observations sans groupe sont bleues.")
        return None
    variable = st.selectbox(
        "Variable de coloration",
        columns,
        index=columns.index(variable) if variable in columns else 0,
        key=column_key,
    )
    if display:
        display.save(pca_color_mode=mode, pca_color=variable)
    st.caption(
        "Le dégradé va du rouge (valeurs faibles) au vert (valeurs élevées), en passant par "
        "le jaune. Le gris indique une valeur manquante. Survolez un point pour lire la mesure "
        "et son groupe."
    )
    return variable
