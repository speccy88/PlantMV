# ruff: noqa: RUF001
"""Predictive process analysis and virtual-sensor controls."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from observation_view import ObservationView, add_observation_points, draw_selectable
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_predictive import (
    PredictiveArtifact,
    PredictiveResult,
    PredictiveSettings,
    SavedPredictiveModel,
    fit_predictive,
    reconcile_turbine,
    save_predictive_model,
)
from plot_view import display_plotly


def _defaults(columns: list[str]) -> list[str]:
    names = {column.casefold(): column for column in columns}
    if "y6" in names and "y8" in names:
        return [names["y6"], names["y8"]]
    for target in ["xd", "écart", "efficacité", "ai_so2chem", "kappa"]:
        if target in names:
            return [names[target]]
    return columns[-1:]


def _fit_panel(
    frame: pd.DataFrame, defaults: list[str], numeric: list[str], key: str
) -> PredictiveSettings | None:
    columns = frame.columns.tolist()
    dates = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    choices = st.columns([2, 1])
    targets = choices[0].multiselect(
        "Variables à prédire (Y)", numeric, default=defaults, key=f"targets_{key}"
    )
    clock = choices[1].selectbox(
        "Colonne de temps",
        columns,
        index=columns.index(dates[0]) if dates else 0,
        key=f"clock_{key}",
    )
    excluded = {*targets, clock}
    if "xd" in {name.casefold() for name in targets}:
        excluded.update(col for col in numeric if col.casefold() == "xdcalc")
        st.caption("Le capteur logiciel de distillation exclut la fraction calculée xDcalc.")
    if {"Débit HP", "Débit MP", "Débit BP"}.issubset(columns) and any(
        v.casefold().startswith(("écart", "ecart")) for v in targets
    ):
        excluded.update(col for col in numeric if "puissance" in col.casefold())
        st.caption(
            "Les deux puissances sont exclues du modèle de l’écart. "
            "Les trois débits définissent cet écart. Retirez-les pour examiner "
            "les autres mesures qui peuvent l’expliquer."
        )
    if any(v.casefold() in {"efficacité", "efficacite"} for v in targets):
        measured = {"fic_vapeur", "fic_air1", "fic_air2", "fic_air3"}
        excluded.update(c for c in numeric if c.casefold() in measured)
        st.caption("Le modèle d’efficacité exclut le débit de vapeur et les trois débits d’air.")
    available = [c for c in numeric if c not in excluded]
    initial = [c for c in available if c.casefold() not in {"equipe", "équipe"}]
    features = st.multiselect(
        "Variables explicatives (X)",
        available,
        default=initial,
        key=f"features_{key}_{tuple(targets)}_{clock}",
    )
    mode = st.radio(
        "Méthode prédictive",
        ["Projection sur les structures latentes (PSL)", "Réseau neuronal"],
        horizontal=True,
        key=f"method_{key}",
    )
    cols = st.columns(3)
    fraction = cols[0].number_input(
        "Validation chronologique (%)", min_value=5, max_value=70, value=20, key=f"fraction_{key}"
    )
    comps, neurons, iterations, folds = 1, 8, 150, 3
    if mode.startswith("Projection"):
        comps = cols[1].number_input(
            "Composantes PSL",
            min_value=1,
            max_value=max(1, len(features)),
            value=min(2, max(1, len(features))),
            key=f"components_{key}_{len(features)}",
        )
        folds = cols[2].number_input(
            "Blocs de validation croisée", min_value=2, max_value=8, value=3, key=f"folds_{key}"
        )
    else:
        neurons = cols[1].number_input(
            "Neurones de la couche cachée",
            min_value=1,
            max_value=256,
            value=min(256, len(features) // 2 + 1),
            key=f"neurons_{key}_{len(features)}",
        )
        iterations = cols[2].number_input(
            "Itérations maximales", min_value=1, max_value=5000, value=150, key=f"iterations_{key}"
        )
    if not features or not targets:
        st.info("Choisissez au moins une entrée et une sortie.")
        return None
    return PredictiveSettings(
        predictors=features,
        targets=targets,
        time_column=clock,
        method="pls" if mode.startswith("Projection") else "mlp",
        components=comps,
        hidden_neurons=neurons,
        iterations=iterations,
        validation_fraction=fraction / 100,
        folds=folds,
    )


def _predictions(result: PredictiveResult, target: str, view: ObservationView, key: str) -> None:
    table = result.predictions
    actual, pred = f"Mesure · {target}", f"Prédiction · {target}"
    choose = st.radio(
        "Observations du graphique",
        ["Validation", "Apprentissage", "Toutes"],
        horizontal=True,
        key=f"pred_period_{key}",
    )
    values = table.loc[table.index.isin(view.visible)]
    if choose != "Toutes":
        values = values.loc[values["Période"] == choose]
    xy = values[[actual, pred]].dropna()
    if len(xy):
        xy = xy.rename(columns={actual: "x", pred: "y"})
        xy["info"] = (
            values.loc[xy.index, "Horodatage"].astype(str)
            + "<br>Mesure "
            + xy["x"].round(4).astype(str)
            + " · Prédiction "
            + xy["y"].round(4).astype(str)
        )
        plot = go.Figure()
        add_observation_points(plot, xy, view, name=choose)
        line = [float(xy[["x", "y"]].min().min()), float(xy[["x", "y"]].max().max())]
        plot.add_scatter(
            x=line,
            y=line,
            mode="lines",
            name="Égalité mesure–prédiction",
            line={"dash": "dash", "color": "#61727c"},
        )
        plot.update_layout(
            xaxis_title=f"{target} mesuré", yaxis_title=f"{target} prédit", height=360
        )
        draw_selectable(plot, view, key=f"predict_xy_{key}")
    time = values.dropna(subset=["Horodatage", pred]).sort_values("Horodatage", kind="stable")
    if not time.empty:
        st.markdown("#### Mesures et prédictions au cours du temps")
        figure = go.Figure()
        for name in [actual, pred]:
            figure.add_scattergl(
                x=time["Horodatage"],
                y=time[name],
                mode="lines+markers",
                marker={"size": 3},
                name=name,
                connectgaps=False,
            )
        figure.update_layout(xaxis_title="Temps", yaxis_title=target, height=310)
        if pd.api.types.is_datetime64_any_dtype(time["Horodatage"]):
            figure.update_xaxes(type="date")
        display_plotly(figure, width="stretch", key=f"predict_trace_{key}")
        with st.expander("Résidus au cours du temps"):
            residual = f"Résidu · {target}"
            residual_chart = px.scatter(time, x="Horodatage", y=residual, render_mode="webgl")
            if pd.api.types.is_datetime64_any_dtype(time["Horodatage"]):
                residual_chart.update_xaxes(type="date")
            display_plotly(
                residual_chart,
                width="stretch",
                key=f"predict_residuals_{key}",
            )


def _interpret(result: PredictiveResult, target: str, key: str) -> None:
    st.markdown("#### Validation croisée chronologique")
    curve = result.component_metrics.query("Sortie == @target")
    chart = curve.melt(
        id_vars=["Composantes"],
        value_vars=["R² apprentissage", "Q² chronologique"],
        var_name="Indicateur",
        value_name="Valeur",
    )
    display_plotly(
        px.bar(chart, x="Composantes", y="Valeur", color="Indicateur", barmode="group"),
        width="stretch",
        key=f"predict_curve_{key}",
    )
    st.caption(
        "Le Q² compare les erreurs de prédiction des blocs futurs à la moyenne de leur "
        "apprentissage. Il est disponible lorsque chaque bloc permet l’ajustement."
    )
    with st.expander("Détail par nombre de composantes"):
        st.dataframe(curve, hide_index=True, width="stretch")
    table = result.coefficients.query("Sortie == @target")
    if len(result.settings.targets) > 1:
        st.caption(
            "Les coefficients correspondent à la sortie affichée. "
            "L’IVP combine la variation expliquée de toutes les sorties du modèle PSL."
        )
    left, right = st.columns(2)
    for area, metric in [(left, "Coefficient normalisé"), (right, "IVP")]:
        with area:
            st.markdown(f"#### {metric}")
            order = table.sort_values(metric)
            display_plotly(
                px.bar(
                    order,
                    x=metric,
                    y="Variable",
                    orientation="h",
                    height=max(280, min(900, 23 * len(order) + 80)),
                ),
                width="stretch",
                key=f"predict_{metric}_{key}",
            )
    with st.expander("Coefficients physiques et loadings PSL"):
        st.caption(f"Constante en unités physiques : {result.artifacts[target].intercept:.6g}")
        st.dataframe(table, hide_index=True, width="stretch")
        pivot = result.loadings.pivot(index="Variable", columns="Composante", values="Loading X")
        if pivot.shape[1] >= 2:
            a, b = st.columns(2)
            first = a.selectbox("Axe horizontal PSL", pivot.columns, key=f"pred_load_x_{key}")
            second = b.selectbox(
                "Axe vertical PSL", pivot.columns, index=1, key=f"pred_load_y_{key}"
            )
            if first != second:
                diagram = pd.DataFrame(
                    {"Axe X": pivot[first], "Axe Y": pivot[second], "Variable": pivot.index}
                )
                fig = px.scatter(diagram, x="Axe X", y="Axe Y", text="Variable")
                fig.update_traces(textposition="top center")
                display_plotly(fig, width="stretch", key=f"predict_loadings_{key}_{first}_{second}")
        st.dataframe(pivot, width="stretch")


def _reduce(
    result: PredictiveResult,
    frame: pd.DataFrame,
    target: str,
    key: str,
    root: Path,
    source_key: str,
) -> None:
    with st.expander("Réduire le modèle et comparer"):
        a, b, c = st.columns(3)
        coef = a.number_input(
            "Minimum du coefficient normalisé absolu",
            min_value=0.0,
            value=0.1,
            step=0.05,
            key=f"predict_co_{key}",
        )
        vip = b.number_input(
            "IVP minimale", min_value=0.0, value=0.8, step=0.1, key=f"predict_vip_{key}"
        )
        logic = c.selectbox("Combiner les critères", ["ET", "OU"], key=f"pred_logic_{key}")
        table = result.coefficients.query("Sortie == @target")
        cond1 = table["Coefficient normalisé"].abs().ge(coef)
        cond2 = table["IVP"].ge(vip)
        suggested = table.loc[
            (cond1 & cond2) if logic == "ET" else (cond1 | cond2), "Variable"
        ].tolist()
        reduced = st.multiselect(
            "Variables conservées après révision",
            result.settings.predictors,
            default=suggested,
            key=f"pred_keep_{key}_{coef}_{vip}_{logic}",
        )
        k = st.number_input(
            "Composantes du modèle réduit",
            min_value=1,
            max_value=max(1, len(reduced)),
            value=max(1, min(result.settings.components, len(reduced))),
            key=f"pred_reduced_k_{key}_{len(reduced)}",
        )
        if st.button(
            "Reconstruire le modèle réduit", disabled=not reduced, key=f"pred_reduce_{key}"
        ):
            try:
                refit = fit_predictive(
                    frame.loc[result.cohort],
                    result.settings.model_copy(update={"predictors": reduced, "components": k}),
                )
                st.session_state[f"pred_refit_{key}"] = refit
            except (PlantEnergyModelerError, ValueError) as exc:
                st.error(str(exc))
        refit = st.session_state.get(f"pred_refit_{key}")
        if refit is not None:
            st.caption(
                "Les deux ajustements utilisent les mêmes lignes et la même date de séparation."
            )
            st.write("Entrées du modèle réduit", refit.settings.predictors)
            st.dataframe(
                pd.concat(
                    [
                        result.metrics.assign(Modèle="Initial"),
                        refit.metrics.assign(Modèle="Réduit"),
                    ],
                    ignore_index=True,
                ),
                hide_index=True,
                width="stretch",
            )
            _save_result(refit, root, key + "_reduit", source_key)
            _export(refit, target, key + "_reduit")


def _export(result: PredictiveResult, target: str, key: str) -> None:
    artifact = result.artifacts[target]
    data = artifact.model_dump_json(indent=2)
    a, b = st.columns(2)
    a.download_button(
        "Télécharger le capteur logiciel",
        data,
        file_name=f"modele-{artifact.kind}-{target}.json",
        mime="application/json",
        key=f"pred_json_{key}",
    )
    if b.button("Utiliser pour la surveillance", key=f"pred_transfer_{key}"):
        st.session_state["monitor_pending_prediction"] = data
        st.session_state["monitor_pending_predictions"] = {
            name: model.model_dump_json() for name, model in result.artifacts.items()
        }
        st.success("Le modèle est disponible dans la configuration de surveillance.")


def _save_result(result: PredictiveResult, root: Path, key: str, source_key: str) -> None:
    with st.form(f"save_pred_form_{key}"):
        name = st.text_input("Nom du modèle à conserver", value=" + ".join(result.settings.targets))
        if st.form_submit_button("Enregistrer le modèle dans le projet"):
            try:
                record = save_predictive_model(root, source_key, name, result)
                st.success(f"Modèle enregistré dans le projet « {record.name} ».")
            except (OSError, ValueError, PlantEnergyModelerError) as exc:
                st.error(str(exc))


def _library(root: Path, data: pd.DataFrame, key: str) -> None:
    with st.expander("Utiliser un capteur logiciel enregistré"):
        files = sorted((root / "predictive").glob("*.json"), reverse=True)
        models = {}
        for path in files:
            try:
                models[path.name] = SavedPredictiveModel.model_validate_json(path.read_bytes())
            except (OSError, ValueError) as exc:
                st.warning(f"Lecture du modèle {path.name} impossible ({exc}).")
        if len(models) >= 2:
            comparisons = st.multiselect(
                "Comparer les validations de modèles enregistrés",
                list(models),
                format_func=lambda item: models[item].name + " · " + models[item].created,
                key=f"pred_compare_{key}",
            )
            rows = [
                {
                    "Modèle": record.name,
                    "Méthode": record.settings.method.upper(),
                    "Sortie": name,
                    "Observations": record.validation_count,
                    **metrics,
                }
                for selected in comparisons
                for record in [models[selected]]
                for name, metrics in record.validation_metrics.items()
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption(
                    "Chaque résultat utilise les observations de validation du modèle "
                    "enregistré. Le nombre de lignes peut différer entre groupes."
                )
        saved = st.selectbox(
            "Modèles du projet",
            list(models),
            index=None,
            format_func=lambda item: models[item].name + " · " + models[item].created,
            key=f"pred_saved_{key}",
        )
        upload = st.file_uploader(
            "Importer un capteur logiciel JSON", type=["json"], key=f"pred_import_{key}"
        )
        artifacts = []
        if saved:
            record = models[saved]
            artifacts = record.outputs
            st.caption(
                f"{record.train_count:,} observations d’apprentissage "
                f"et {record.validation_count:,} observations de validation."
            )
        if upload is not None:
            try:
                artifacts = [PredictiveArtifact.model_validate_json(upload.getvalue())]
            except ValueError as exc:
                st.error(f"Format du capteur logiciel invalide ({exc}).")
                return
        if not artifacts:
            return
        missing = set().union(*(model.predictors for model in artifacts)).difference(data.columns)
        if missing:
            st.info("Entrées requises dans cette feuille : " + ", ".join(sorted(missing)))
            return
        predicted = pd.DataFrame(index=data.index)
        for artifact in artifacts:
            predicted["Prédiction · " + artifact.target] = artifact.predict(data)
        st.dataframe(predicted, width="stretch")
        st.download_button(
            "Télécharger les estimations de cette source",
            pd.concat([data, predicted], axis=1)
            .rename_axis("Ligne source (base 0)")
            .to_csv()
            .encode("utf-8-sig"),
            file_name="estimations.csv",
            mime="text/csv",
            key=f"pred_applied_{key}",
        )
        if st.button("Charger ces sorties pour la surveillance", key=f"pred_send_saved_{key}"):
            st.session_state["monitor_pending_predictions"] = {
                model.target: model.model_dump_json() for model in artifacts
            }
            st.success("Les sorties du modèle sont disponibles en surveillance.")


def render_predictive(
    frame: pd.DataFrame, included: pd.Index, view: ObservationView, *, data_key: object, root: Path
) -> None:
    st.subheader("Modélisation prédictive")
    active = frame.iloc[included].copy()
    active.index = included
    _library(root, active, view.key)
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if len(numeric) < 2:
        st.info("La modélisation nécessite au moins une entrée et une sortie numériques.")
        return
    key = view.key
    options = {
        "Toutes les observations": included,
        "Observations visibles après filtrage": view.visible,
    }
    if view.selection:
        options["Sélection active"] = included.intersection(list(view.selection), sort=False)
    for group in view.groups.groups:
        options[f"Groupe · {group.name}"] = included.intersection(group.rows, sort=False)
    choice = st.selectbox("Observations pour l’ajustement", list(options), key=f"pred_scope_{key}")
    rows = options[choice]
    data = frame.iloc[rows].copy()
    data.index = rows
    st.caption(
        f"{len(rows):,} observations dans le périmètre choisi. "
        "Les lignes complètes les plus récentes servent à la validation externe."
    )
    settings = _fit_panel(frame, _defaults(numeric), numeric, key)
    signature = sha256(
        (repr(data_key) + choice).encode() + rows.to_numpy(dtype=np.int64).tobytes()
    ).hexdigest()
    if st.button("Ajuster le modèle", disabled=settings is None, key=f"pred_fit_{key}"):
        try:
            with st.spinner("Ajustement et validation du modèle…"):
                fitted = fit_predictive(data, settings)
            st.session_state[f"pred_result_{key}"] = (signature, fitted)
        except (PlantEnergyModelerError, ValueError, np.linalg.LinAlgError) as exc:
            st.error(str(exc))
    saved = st.session_state.get(f"pred_result_{key}")
    if saved is None or saved[0] != signature or settings != saved[1].settings:
        return
    result = saved[1]
    target = st.selectbox("Sortie à examiner", settings.targets, key=f"pred_show_{key}")
    detail_key = sha256((signature + settings.model_dump_json() + target).encode()).hexdigest()[:22]
    for note in result.notes:
        st.warning(note)
    st.markdown("#### Performance de l’apprentissage et de la validation")
    st.dataframe(result.metrics, hide_index=True, width="stretch")
    counts = result.predictions["Période"].value_counts()
    st.caption(
        f"{len(result.cohort):,} lignes complètes pour l’apprentissage et la validation. "
        f"{counts.get('Prédiction seule', 0):,} lignes avec prédiction seule. "
        f"{counts.get('Entrées ou date manquantes', 0):,} lignes sans prédiction."
    )
    _predictions(result, target, view, detail_key)
    with st.expander("Corrélations des entrées avec la sortie sur l’apprentissage"):
        st.dataframe(
            result.correlations.query("Sortie == @target").sort_values("r de Pearson"),
            hide_index=True,
            width="stretch",
        )
    if settings.method == "pls":
        _interpret(result, target, detail_key)
        _reduce(result, data, target, detail_key, root, key)
    _save_result(result, root, detail_key, key)
    _export(result, target, detail_key)
    st.download_button(
        "Télécharger les mesures, prédictions et résidus",
        result.predictions.rename_axis("Ligne source (base 0)").to_csv().encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
        key=f"pred_csv_{detail_key}",
    )
    if target.casefold().startswith(("écart", "ecart")) and {
        "Débit HP",
        "Débit MP",
        "Débit BP",
    }.issubset(data):
        with st.expander("Réconciliation du bilan vapeur de la turbine"):
            st.caption(
                "Choisissez le capteur auquel attribuer l’écart prédit. "
                "La correction le soustrait au débit HP ou l’ajoute au débit MP ou BP."
            )
            sensor = st.selectbox(
                "Débit à corriger",
                ["Débit HP", "Débit MP", "Débit BP"],
                key=f"pred_sensor_{detail_key}",
            )
            prediction = result.predictions[f"Prédiction · {target}"]
            refit = st.session_state.get(f"pred_refit_{detail_key}")
            if refit is not None:
                selected_fit = st.radio(
                    "Modèle pour estimer l’écart",
                    ["Initial", "Réduit"],
                    index=1,
                    horizontal=True,
                    key=f"pred_correction_model_{detail_key}",
                )
                if selected_fit == "Réduit":
                    prediction = (
                        refit.artifacts[target]
                        .predict(data)
                        .where(result.predictions["Horodatage"].notna())
                    )
            try:
                reconstructed = reconcile_turbine(data, prediction, sensor)
                st.dataframe(
                    reconstructed[
                        [sensor, "Écart prédit", sensor + " corrigé", "Écart après correction"]
                    ],
                    width="stretch",
                )
                st.download_button(
                    "Télécharger les données réconciliées",
                    reconstructed.rename_axis("Ligne source (base 0)").to_csv().encode("utf-8-sig"),
                    file_name="turbine-reconciliee.csv",
                    mime="text/csv",
                    key=f"pred_turbine_{detail_key}",
                )
            except PlantEnergyModelerError as exc:
                st.error(str(exc))
