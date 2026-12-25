# ruff: noqa: RUF001
"""Run an optional batch of linear soft-sensor predictions on the browser device."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.components.v2.types import ComponentRenderer
from streamlit.runtime import Runtime

from plant_energy_modeler.exercise_predictive import PredictiveArtifact
from plantmv_ui import language, st


@lru_cache(maxsize=1)
def _renderer(_runtime: Runtime) -> ComponentRenderer:
    return st.components.v2.component(
        "plantmv_browser_inference",
        html="""
        <section aria-label="Calcul local des prédictions">
          <button type="button" data-engine="gpu">Calculer avec WebGPU</button>
          <button type="button" data-engine="ml">Calculer avec WebNN</button>
          <p role="status" aria-live="polite"></p>
          <a hidden download="predictions-navigateur.csv">Télécharger les prédictions (CSV)</a>
        </section>""",
        css="""
        button {font:inherit; color:inherit; background:transparent; border-radius:.5rem;
                border:1px solid #8291a0; padding:.45rem .8rem; margin:.1rem .4rem .3rem 0}
        button:not(:disabled), a {cursor:pointer} p {margin:.35rem 0}
        """,
        js=(Path(__file__).with_name("ui_assets") / "browser_inference.js").read_text("utf-8"),
    )


def _batch(artifact: PredictiveArtifact, frame: pd.DataFrame) -> dict:
    """Center before float32 conversion and preserve the identity of incomplete observations."""
    x = frame[artifact.predictors].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(x).all(axis=1)
    positions = np.flatnonzero(keep)
    coefs = np.asarray(artifact.coefficients)
    with np.errstate(over="ignore", invalid="ignore"):
        standardized = np.ascontiguousarray(
            (x[keep] - artifact.x_center) / artifact.x_scale, dtype="<f4"
        )
        weights = np.asarray(coefs * artifact.x_scale / artifact.y_scale, dtype="<f4")
        offset = float(artifact.intercept + np.dot(coefs, artifact.x_center))
    if not all(np.isfinite(v).all() for v in (standardized, weights, offset)):
        raise ValueError("L’échelle de ces données dépasse la précision du calcul local.")
    sample = np.linspace(0, len(positions) - 1, min(len(positions), 64), dtype=int)
    reference = artifact.predict(frame.iloc[positions[sample]]).to_numpy()
    if not np.isfinite(reference).all():
        raise ValueError("Les prédictions de référence de ce lot dépassent la plage numérique.")
    return {
        "input": base64.b64encode(standardized).decode("ascii"),
        "weights": weights.tolist(),
        "scale": artifact.y_scale,
        "offset": offset,
        "ids": [str(v) for v in frame.index],
        "positions": positions.tolist(),
        "sample": sample.tolist(),
        "reference": reference.tolist(),
    }


def render_browser_inference(
    artifact: PredictiveArtifact, frame: pd.DataFrame, key: str, *, opened: bool = False
) -> None:
    if artifact.kind not in {"pls", "ols", "ridge"} or frame.empty:
        return
    with st.expander(
        "Calculer les prédictions dans le navigateur",
        expanded=opened,
        on_change="rerun",
        key=f"local_panel_{key}",
    ) as panel:
        if not panel.open:
            return
        st.caption(
            f"Cible · {artifact.target}. WebGPU utilise l’adaptateur graphique du navigateur. "
            "WebNN demande un accélérateur basse consommation et peut utiliser le NPU selon "
            "Edge et les pilotes. Le périphérique physique choisi par WebNN reste à vérifier "
            "dans le Gestionnaire des tâches de Windows. L’ajustement a lieu dans Python."
        )
        first, second = st.columns(2)
        start = first.number_input(
            "Première observation du lot", 1, len(frame), 1, key=f"local_start_{key}"
        )
        limit = min(len(frame) - start + 1, max(1, 1_000_000 // len(artifact.predictors)), 65536)
        size = second.number_input(
            "Nombre d’observations du lot",
            min_value=1,
            max_value=limit,
            value=min(limit, 8192),
            key=f"local_size_{key}_{limit}",
            help="Le lot suit l’ordre des lignes dans la table à laquelle le capteur est appliqué.",
        )
        try:
            batch = _batch(artifact, frame.iloc[start - 1 : start - 1 + size])
        except ValueError as exc:
            st.warning(str(exc))
            return
        count = len(batch["positions"])
        st.caption(f"{count} observations avec entrées complètes sur {size}.")
        if count:
            batch["language"] = language()
            _renderer(Runtime.instance())(key=f"local_predict_{key}_{start}_{size}", data=batch)
