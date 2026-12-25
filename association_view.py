# ruff: noqa: RUF001
"""Common-sample correlations and per-sensor diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.association import review_pair, sensor_coverage
from plant_energy_modeler.exercise_pca import ExploratoryPCA
from plant_energy_modeler.study import (
    QUANTITATIVE,
    archive_result,
    cohort_key,
    load_dictionary,
    source_folder,
)
from plantmv_ui import st
from scatter_view import render_pair_plot


def snapshot_controls(folder: Path, key: str, snapshot: dict[str, object]) -> None:
    left, right = st.columns(2)
    with left:
        if st.button("Archiver le résultat", key=key + "_archive"):
            archive_result(folder, snapshot)
            st.success("Résultat enregistré dans Études statistiques → Archives.")
    right.download_button(
        "Télécharger le résultat JSON",
        json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
        "etude-plantmv.json",
        "application/json",
        key=key + "_json",
    )


def render_pair_review(
    data: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    x: str,
    y: str,
    key: str,
    *,
    standalone: bool = False,
    stage: str | None = None,
) -> None:
    folder = source_folder(display.file.parent.parent, display.observation_key)
    book = load_dictionary(folder)
    eligible = [c for c in data if c not in book.tags or book.tags[c].role in QUANTITATIVE]
    if x not in eligible or y not in eligible or x == y:
        st.warning("Utilisez deux mesures quantitatives distinctes selon le dictionnaire.")
        return
    options = [c for c in eligible if c not in (x, y)]
    saved = display.settings.correlation_controls
    controls = st.multiselect(
        "Variables de contrôle",
        options,
        default=[c for c in saved if c in options],
        key=f"{key}_adjust_{x}_{y}",
        help="Choisissez des facteurs antérieurs. Ne traitez pas un code comme une charge.",
    )
    if list(controls) != saved:
        display.save(correlation_controls=list(controls))
    try:
        result = review_pair(data, x, y, controls)
    except ValueError as exc:
        st.warning(str(exc))
        return
    a, b, c, d = st.columns(4)
    a.metric("Pearson brut", f"{result.raw_pearson:+.4f}")
    b.metric("Spearman", f"{result.raw_spearman:+.4f}")
    c.metric("Pearson partiel", f"{result.partial_pearson:+.4f}" if controls else "Sans contrôle")
    d.metric("Lignes communes", f"{result.common_rows} / {result.available_pairs}")
    text = (
        f"Sur {len(data)} lignes visibles, {result.available_pairs} paires sont finies. "
        f"Les {result.common_rows} lignes communes donnent r = {result.raw_pearson:+.4f} "
        f"et ρ = {result.raw_spearman:+.4f}. "
    )
    if controls:
        text += (
            f"Après contrôle de {', '.join(controls)}, r = {result.partial_pearson:+.4f}. "
            f"Degrés de liberté du test partiel : {result.common_rows - len(controls) - 2}. "
        )
    text += "Lectures possiblement dépendantes. Association sans conclusion causale."
    st.write(text)

    def label(name: str) -> str:
        unit = (
            book.tags[name].unit
            if name in book.tags
            else data.attrs.get("plantmv_units", {}).get(name, "")
        )
        return name + (f" ({unit})" if unit else "")

    pts = result.points
    if standalone or controls:
        left, right = st.columns(2) if controls else (st.container(), st.container())
        with left:
            st.markdown("**Mesures sur les lignes communes**")
            render_pair_plot(
                pts[["x", "y"]],
                view,
                label(x),
                label(y),
                regression=False,
                key=key + "_same",
                show_count=False,
            )
        if controls:
            with right:
                st.markdown("**Résidus après ajustement**")
                render_pair_plot(
                    pts[["x_residual", "y_residual"]].set_axis(["x", "y"], axis=1),
                    view,
                    "Résidu " + label(x),
                    "Résidu " + label(y),
                    regression=False,
                    key=key + "_adjusted",
                    show_count=False,
                )
    snapshot = {
        "version": 1,
        "méthode": "Corrélation",
        "étape": stage or display.settings.stage,
        "X": x,
        "Y": y,
        "contrôles": controls,
        "r": result.raw_pearson,
        "rho": result.raw_spearman,
        "partiel": result.partial_pearson if controls else None,
        "interprétation": text,
        "n": result.common_rows,
        "cohorte": cohort_key(data),
        "variables": {c: book.tags[c].model_dump() for c in [x, y, *controls] if c in book.tags},
        "ids": pts.index.tolist(),
        "filtres": display.settings.model_dump(mode="json"),
    }
    snapshot_controls(folder, key, snapshot)
    st.download_button(
        "Exporter les mesures et les résidus",
        pts.rename_axis("id_source").to_csv().encode("utf-8-sig"),
        "correlation.csv",
        "text/csv",
        key=key + "_points",
    )


def render_coverage(
    model: ExploratoryPCA,
    frame: pd.DataFrame,
    reference: pd.Index,
    validation: pd.Index | None,
    key: str,
) -> None:
    with st.expander(
        "Variance représentée par capteur", key="coverage_" + key, on_change="rerun"
    ) as exp:
        if not exp.open:
            return
        k = len(model.loadings[0])
        rank = st.selectbox(
            "Composantes incluses dans le diagnostic",
            list(range(1, k + 1)),
            index=k - 1,
            key="rank_" + key,
        )
        held = None
        if validation is not None and len(validation):
            if len(validation.intersection(reference)) or not validation.is_unique:
                st.warning("La validation doit être distincte de la référence et sans doublons.")
                return
            held = frame.loc[validation]
        else:
            st.caption(
                "Définissez un groupe de validation distinct pour obtenir les erreurs masquées."
            )
        try:
            table = sensor_coverage(model, int(rank), held)
        except ValueError as exc:
            st.warning(str(exc))
            return
        metric = "Variance représentée (%)"
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                metric: st.column_config.ProgressColumn(
                    metric, min_value=0, max_value=100, format="%.2f %%"
                )
            },
        )
        low = table.loc[table[metric].idxmin()]
        st.write(
            f"La variable la moins représentée sur {model.training_rows} lignes est "
            f"{low['Variable']} ({low[metric]:.2f} %). La couverture seule ne prouve pas une panne."
        )
        st.caption(
            "Somme des corrélations au carré avec les composantes retenues. "
            "La validation masque chaque capteur avant de l’estimer dans son unité. "
            "Le rang affiché ne modifie ni le modèle ni les seuils T² et SPE."
        )
        st.download_button(
            "Exporter la couverture CSV",
            table.to_csv(index=False).encode("utf-8-sig"),
            f"couverture-acp-{rank}.csv",
            "text/csv",
            key="coverage_csv_" + key,
        )
