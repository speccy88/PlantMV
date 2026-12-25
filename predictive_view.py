# ruff: noqa: RUF001
"""Predictive process analysis and virtual-sensor controls."""

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analysis_display import time_columns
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
from plant_energy_modeler.preprocessing import PreprocessingStep
from plantmv_ui import st
from plot_view import center_loading_axes, display_plotly


def _defaults(columns: list[str]) -> list[str]:
    names = {column.casefold(): column for column in columns}
    if "y6" in names and "y8" in names:
        return [names["y6"], names["y8"]]
    for target in ["xd", "écart", "efficacité", "ai_so2chem", "kappa"]:
        if target in names:
            return [names[target]]
    return columns[-1:]


_METHODS = {
    "Projection sur les structures latentes (PSL)": "pls",
    "Réseau neuronal": "mlp",
    "Régression linéaire (OLS)": "ols",
    "Régression Ridge": "ridge",
    "XGBoost": "xgboost",
}
_NAMES = {method: name for name, method in _METHODS.items()}


def _tabular_inputs(
    frame: pd.DataFrame,
    defaults: list[str],
    numeric: list[str],
    dates: list[str],
    key: str,
    *,
    single_target: bool = False,
) -> tuple[list[str], str, list[str]]:
    columns = frame.columns.tolist()
    choices = st.columns([2, 1])
    target_box = choices[0].container(key="predictive_target_inputs")
    st.html("""<style>
    .st-key-predictive_target_inputs [data-tag] {
        background-color: #743c90; color: white;
    }
    .st-key-predictive_feature_inputs [data-tag] {background-color: #146692; color: white}
    .st-key-predictive_target_inputs label {
        border-inline-start: 3px solid #743c90; padding-inline-start: .4rem;
    }
    .st-key-predictive_target_inputs [data-tag] svg,
    .st-key-predictive_feature_inputs [data-tag] svg {color: white}
    </style>""")
    if single_target:
        target = target_box.selectbox(
            "Variable à prédire (Y)",
            numeric,
            index=numeric.index(defaults[0]),
            help="Mesure numérique à estimer avec le modèle Kumo Tabular de régression.",
            key=f"kumo_target_{key}",
        )
        targets = [target]
    else:
        targets = target_box.multiselect(
            "Variables à prédire (Y)",
            numeric,
            default=defaults,
            help=(
                "Mesures que le modèle doit estimer. Chaque sortie Y est repérée en violet et peut "
                "être évaluée séparément."
            ),
            key=f"targets_{key}",
        )
    clock = choices[1].selectbox(
        "Colonne de temps",
        dates,
        help=(
            "Les observations sont ordonnées par cette colonne pour séparer apprentissage et "
            "validation."
        ),
        key=f"clock_{key}",
    )
    excluded = {*targets, clock}
    if "xd" in {name.casefold() for name in targets}:
        excluded.update(col for col in columns if col.casefold() == "xdcalc")
        st.caption("Le capteur logiciel de distillation exclut la fraction calculée xDcalc.")
    if {"Débit HP", "Débit MP", "Débit BP"}.issubset(columns) and any(
        v.casefold().startswith(("écart", "ecart")) for v in targets
    ):
        excluded.update(col for col in columns if "puissance" in col.casefold())
        st.caption(
            "Les deux puissances sont exclues du modèle de l’écart. "
            "Les trois débits définissent cet écart. Retirez-les pour examiner "
            "les autres mesures qui peuvent l’expliquer."
        )
    if any(v.casefold() in {"efficacité", "efficacite"} for v in targets):
        measured = {"fic_vapeur", "fic_air1", "fic_air2", "fic_air3"}
        excluded.update(c for c in columns if c.casefold() in measured)
        st.caption("Le modèle d’efficacité exclut le débit de vapeur et les trois débits d’air.")
    available = [c for c in numeric if c not in excluded]
    initial = [c for c in available if c.casefold() not in {"equipe", "équipe"}]
    if single_target:
        other_columns = frame.columns.difference([*available, *excluded, *dates], sort=False)
        available.extend(
            c
            for c in other_columns
            if (
                pd.api.types.is_string_dtype(frame[c].dtype)
                or isinstance(frame[c].dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(frame[c].dtype)
            )
        )
    features = st.container(key="predictive_feature_inputs").multiselect(
        "Variables explicatives (X)",
        available,
        default=initial,
        help=(
            "Mesures fournies au modèle pour estimer Y. Choisissez des capteurs disponibles au "
            "moment de la prédiction."
        ),
        key=f"features_{key}_{tuple(targets)}_{clock}",
    )
    return targets, clock, features


def _fit_panel(
    frame: pd.DataFrame,
    defaults: list[str],
    numeric: list[str],
    dates: list[str],
    key: str,
    *,
    compare: bool,
) -> list[PredictiveSettings]:
    if not dates:
        st.info("La validation chronologique nécessite une colonne de dates dans cette feuille.")
        return []
    targets, clock, features = _tabular_inputs(frame, defaults, numeric, dates, key)
    if compare:
        chosen = st.multiselect(
            "Méthodes à comparer",
            list(_METHODS),
            default=[_NAMES["ols"], _NAMES["ridge"]],
            key=f"comparators_{key}",
        )
    else:
        chosen = [
            st.radio("Méthode prédictive", list(_METHODS), horizontal=True, key=f"method_{key}")
        ]
    methods = [_METHODS[label] for label in chosen]
    cols = st.columns(3)
    fraction = cols[0].number_input(
        "Validation chronologique (%)",
        min_value=5,
        max_value=70,
        value=20,
        help=(
            "Part des observations datées et complètes les plus récentes réservée à "
            "l’évaluation finale. Les dates antérieures servent à ajuster le modèle."
        ),
        key=f"fraction_{key}",
    )
    options = {}
    if "pls" in methods:
        components = cols[1].number_input(
            "Composantes PSL",
            min_value=1,
            max_value=max(1, len(features)),
            value=min(2, max(1, len(features))),
            help=(
                "Nombre de combinaisons des entrées X utilisées pour expliquer Y. Comparez R² "
                "et Q² pour voir si une composante supplémentaire améliore la prédiction."
            ),
            key=f"components_{key}_{len(features)}",
        )
        folds = cols[2].number_input(
            "Blocs de validation croisée",
            min_value=2,
            max_value=8,
            value=3,
            help=(
                "Nombre de blocs successifs utilisés pour calculer Q² dans la période "
                "d’apprentissage. Chaque bloc est prédit à partir des dates qui le précèdent."
            ),
            key=f"folds_{key}",
        )
        options["pls"] = {"components": components, "folds": folds}
    if "mlp" in methods:
        neurons = cols[1].number_input(
            "Neurones de la couche cachée",
            min_value=1,
            max_value=256,
            value=min(256, len(features) // 2 + 1),
            help=(
                "Nombre d’unités dans la couche intermédiaire du réseau. Une couche plus large "
                "peut représenter des relations plus complexes et demande davantage de données."
            ),
            key=f"neurons_{key}_{len(features)}",
        )
        iterations = cols[2].number_input(
            "Itérations maximales",
            min_value=1,
            max_value=5000,
            value=150,
            help=(
                "Nombre maximal de passages sur les données d’apprentissage pour ajuster les "
                "poids du réseau. L’ajustement peut s’arrêter plus tôt si le critère de "
                "convergence est atteint."
            ),
            key=f"iterations_{key}",
        )
        options["mlp"] = {"hidden_neurons": neurons, "iterations": iterations}
    if "ridge" in methods:
        penalty = cols[1].number_input(
            "Pénalité Ridge (alpha)",
            min_value=0.01,
            value=1.0,
            step=0.1,
            help=(
                "Intensité de la pénalisation des coefficients. Un alpha plus élevé réduit "
                "davantage leur amplitude, ce qui peut stabiliser un modèle aux entrées "
                "corrélées."
            ),
            key=f"ridge_alpha_{key}",
        )
        options["ridge"] = {"ridge_alpha": penalty}
    if "xgboost" in methods:
        if find_spec("xgboost") is None:
            st.info("Pour utiliser XGBoost, exécutez `uv sync --extra ui --extra xgboost`.")
        a, b, c = st.columns(3)
        trees = a.number_input(
            "Arbres XGBoost",
            1,
            2000,
            100,
            help=(
                "Nombre d’arbres ajustés successivement pour corriger les erreurs de "
                "prédiction. Comparez l’erreur de validation en faisant varier ce nombre."
            ),
            key=f"xgb_trees_{key}",
        )
        depth = b.number_input(
            "Profondeur maximale XGBoost",
            1,
            12,
            3,
            help=(
                "Nombre maximal de niveaux de décision par arbre. Un arbre plus profond peut "
                "représenter des interactions plus complexes et accroître le surajustement."
            ),
            key=f"xgb_depth_{key}",
        )
        rate = c.number_input(
            "Taux d’apprentissage XGBoost",
            0.001,
            1.0,
            0.1,
            help=(
                "Poids donné à la correction de chaque nouvel arbre. Un taux plus faible "
                "demande souvent davantage d’arbres."
            ),
            key=f"xgb_rate_{key}",
        )
        options["xgboost"] = {
            "xgb_estimators": trees,
            "xgb_max_depth": depth,
            "xgb_learning_rate": rate,
        }
    if not features or not targets:
        st.info("Choisissez au moins une entrée et une sortie.")
        return []
    if compare and len(methods) < 2:
        st.info("Choisissez au moins deux méthodes pour la comparaison.")
        return []
    return [
        PredictiveSettings(
            predictors=features,
            targets=targets,
            time_column=clock,
            method=method,
            validation_fraction=fraction / 100,
            **options.get(method, {}),
        )
        for method in methods
    ]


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
    st.markdown(
        "**Coefficient normalisé.** Une hausse d’un écart-type de X fait varier la prédiction "
        "de Y du coefficient indiqué, en écarts-types de Y, les autres entrées étant fixes. "
        "Le signe donne le sens de la variation prédite. Vérifiez les coefficients physiques "
        "pour écrire l’équation dans les unités du procédé."
    )
    st.markdown(
        "**Influence des variables sur la projection (IVP, ou VIP).** Cet indice positif ou nul "
        "résume le poids de chaque entrée dans les composantes, pondéré par la variation de Y "
        "expliquée. Des capteurs corrélés peuvent avoir une IVP élevée et un coefficient "
        "faible. Vérifiez sur la validation l’effet du retrait d’un capteur."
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
        coordinates = pd.concat(
            [pivot, result.target_loadings],
            keys=["Prédicteur (X)", "Cible (Y)"],
            names=["Rôle", "Variable"],
        )
        st.markdown(
            "#### Projection des variables (loadings) PSL",
            help=(
                "Chaque point représente une variable. Ses coordonnées sont les loadings X ou Y "
                "du modèle ajusté sur les données standardisées. Chaque quadrant correspond à une "
                "combinaison de signes sur les deux composantes."
            ),
        )
        if pivot.shape[1] >= 2:
            a, b = st.columns(2)
            first = a.selectbox("Axe horizontal PSL", pivot.columns, key=f"pred_load_x_{key}")
            second = b.selectbox(
                "Axe vertical PSL", pivot.columns, index=1, key=f"pred_load_y_{key}"
            )
            if first != second:
                diagram = coordinates[[first, second]].set_axis(
                    [f"Composante {first}", f"Composante {second}"], axis=1
                )
                x, y = diagram.columns
                fig = px.scatter(
                    diagram.reset_index(),
                    x=x,
                    y=y,
                    text="Variable",
                    color="Rôle",
                    symbol="Rôle",
                    color_discrete_map={"Prédicteur (X)": "#146692", "Cible (Y)": "#743c90"},
                    symbol_map={"Prédicteur (X)": "circle", "Cible (Y)": "diamond"},
                )
                fig.update_traces(textposition="top center", marker_size=10, cliponaxis=False)
                fig.update_traces(
                    selector={"name": "Cible (Y)"},
                    textposition="bottom center",
                    marker_size=13,
                )
                center_loading_axes(fig, diagram)
                display_plotly(
                    fig,
                    width="stretch",
                    key=f"predict_loadings_{key}_{first}_{second}",
                    numeric_axes=(x, y),
                )
            else:
                st.info("Choisissez deux composantes différentes pour afficher le plan.")
        else:
            st.caption(
                "Le plan à quatre quadrants nécessite au moins deux composantes. Le tableau "
                "présente les loadings sur la première composante."
            )
        st.dataframe(coordinates, width="stretch")


def _reduce(
    result: PredictiveResult,
    frame: pd.DataFrame,
    target: str,
    key: str,
    root: Path,
    source_key: str,
) -> None:
    with st.expander("Réduire le modèle et comparer"):
        from plant_energy_modeler.predictor_reduction import predictor_evidence
        from predictor_reduction_view import review_table

        if result.settings.method == "mlp" and not st.checkbox(
            "Évaluer les prédicteurs par permutation", key=f"pred_permutation_{key}"
        ):
            return
        evidence_key = f"pred_reduction_evidence_{key}"
        if evidence_key not in st.session_state:
            st.session_state[evidence_key] = predictor_evidence(result, frame)
        evidence = st.session_state[evidence_key]
        if len(result.settings.targets) > 1:
            st.caption(
                "Le guide utilise l’importance maximale sur les sorties du modèle. "
                "Examinez les erreurs de chaque sortie après le réajustement."
            )
        suggested = review_table(evidence, f"pred_review_terms_{key}")
        selection_key = sha256(repr(suggested).encode()).hexdigest()[:16]
        reduced = st.multiselect(
            "Variables conservées après révision",
            result.settings.predictors,
            default=suggested,
            key=f"pred_keep_{key}_{selection_key}",
        )
        if reduced and len(reduced) < len(result.settings.predictors):
            finite = np.isfinite(
                frame[result.settings.predictors].apply(pd.to_numeric, errors="coerce")
            )
            available = int(finite[reduced].all(axis=1).sum())
            initial = int(finite.all(axis=1).sum())
            st.caption(
                f"Observations avec toutes les entrées disponibles dans le périmètre choisi "
                f"· modèle initial {initial} sur {len(frame)} · sélection {available} sur "
                f"{len(frame)}. La comparaison des erreurs conserve la cohorte initiale."
            )
        k = result.settings.components
        if result.settings.method == "pls":
            k = st.number_input(
                "Composantes du modèle réduit",
                min_value=1,
                max_value=max(1, len(reduced)),
                value=max(1, min(k, len(reduced))),
                key=f"pred_reduced_k_{key}_{len(reduced)}",
            )
        if st.button(
            "Reconstruire le modèle réduit",
            disabled=not reduced
            or (reduced == result.settings.predictors and k == result.settings.components),
            key=f"pred_reduce_{key}",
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
        if refit is not None and (
            refit.settings.predictors != reduced or refit.settings.components != k
        ):
            st.session_state.pop(f"pred_refit_{key}", None)
            refit = None
        if refit is not None:
            st.caption(
                "Les deux ajustements utilisent les mêmes lignes et la même date de séparation. "
                "Comparez la MAE, la RMSE et le biais, sortie par sortie. Si la validation a servi "
                "à choisir les prédicteurs, confirmez le choix sur une période indépendante."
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
        st.success(
            "Dans l’espace Surveillance, choisissez Résidu de prédiction pour examiner la formule."
        )


def _save_result(result: PredictiveResult, root: Path, key: str, source_key: str) -> None:
    targets = " + ".join(result.settings.targets)
    suffix = " réduit" if key.endswith("_reduit") else ""
    method = "PSL" if result.settings.method == "pls" else result.settings.method.upper()
    suggested = f"{method}{suffix} · {targets}"[:150].rstrip()
    with st.form(f"save_pred_form_{key}"):
        name = st.text_input("Nom du modèle à conserver", value=suggested, max_chars=150)
        if st.form_submit_button("Enregistrer le modèle dans le projet"):
            try:
                record = save_predictive_model(root, source_key, name.strip() or suggested, result)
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
        execution = st.radio(
            "Exécuter les prédictions sur",
            ["Serveur Python", "Navigateur"],
            horizontal=True,
            key=f"pred_execution_{key}",
            help="Le navigateur peut appliquer un capteur linéaire OLS, Ridge ou PSL "
            "sur les lignes de cette source avec WebGPU ou WebNN.",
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
        if execution == "Navigateur":
            from browser_inference_view import render_browser_inference

            compatible = {m.target: m for m in artifacts if m.kind in {"ols", "pls", "ridge"}}
            if compatible:
                name = st.selectbox(
                    "Sortie à calculer dans le navigateur",
                    list(compatible),
                    key=f"pred_saved_local_target_{key}",
                )
                render_browser_inference(compatible[name], data, f"saved_{key}_{name}", opened=True)
            else:
                st.info(
                    "Le calcul local prend en charge OLS, Ridge et PSL. "
                    "Pour ce capteur, choisissez « Serveur Python »."
                )
        else:
            predicted = pd.DataFrame(index=data.index)
            try:
                for artifact in artifacts:
                    predicted["Prédiction · " + artifact.target] = artifact.predict(data)
            except (PlantEnergyModelerError, ValueError, ImportError, OSError, RuntimeError) as exc:
                st.warning(f"Application du capteur logiciel impossible ({exc}).")
                return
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
            st.success("Les cibles sont disponibles sous Surveillance → Résidu de prédiction.")


def render_predictive(
    frame: pd.DataFrame,
    included: pd.Index,
    view: ObservationView,
    *,
    data_key: object,
    root: Path,
    presentation_id: str | None = None,
    measured_source: pd.DataFrame | None = None,
    steps: list[PreprocessingStep] | None = None,
    section: str | None = None,
) -> None:
    if section is None:
        st.subheader("Modélisation prédictive")
    key = presentation_id or view.key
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
    signature = sha256(
        (repr(data_key) + choice).encode() + rows.to_numpy(dtype=np.int64).tobytes()
    ).hexdigest()
    dates = time_columns(frame, None)
    if section == "predictive":
        _estimate(frame, data, included, dates, view, key, root, signature, measured_source, steps)
    elif section == "forecast":
        _forecast_options(frame, rows, dates, signature, key, root)
    else:
        tabular, chronological = st.tabs(["Estimation tabulaire", "Prévision chronologique"])
        with tabular:
            _estimate(
                frame, data, included, dates, view, key, root, signature, measured_source, steps
            )
        with chronological:
            _forecast_options(frame, rows, dates, signature, key, root)


def _forecast_options(
    frame: pd.DataFrame, rows: pd.Index, dates: list[str], signature: str, key: str, root: Path
) -> None:
    information = st.radio(
        "Informations utilisées",
        [
            "Historique de la cible",
            "Historiques de la cible et du procédé",
            "Historiques multicanaux avec Granite TTM",
        ],
        key=f"forecast_inputs_{key}",
        horizontal=True,
    )
    if information == "Historique de la cible":
        from forecast_view import render_forecast

        render_forecast(frame, rows, dates, signature, key, root=root)
    elif information == "Historiques multicanaux avec Granite TTM":
        from multichannel_forecast_view import render_multichannel

        render_multichannel(frame, rows, dates, signature, key)
    else:
        from process_forecast_view import render_process_forecast

        render_process_forecast(frame, rows, dates, signature, key)


def _compare_results(results: dict[str, PredictiveResult], key: str) -> None:
    reference = next(iter(results.values()))
    for result in results.values():
        if not result.predictions["Période"].equals(reference.predictions["Période"]):
            st.error(
                "Les modèles utilisent des périodes différentes. La comparaison est indisponible."
            )
            return
    metrics = pd.concat(
        [r.metrics.assign(Méthode=name) for name, r in results.items()], ignore_index=True
    )
    columns = ["Méthode", *reference.metrics.columns]
    metrics = metrics[columns]
    st.markdown("#### Comparaison sur les mêmes observations")
    st.dataframe(metrics.loc[metrics["Période"].eq("Validation")], hide_index=True, width="stretch")
    st.caption(
        "La validation contient les mêmes dates et les mêmes lignes pour toutes les méthodes."
    )
    y = st.selectbox("Sortie à comparer", reference.settings.targets, key=f"pred_compare_y_{key}")
    p = reference.predictions.query("Période == 'Validation'").sort_values(
        "Horodatage", kind="stable"
    )
    chart = go.Figure()
    chart.add_scattergl(
        x=p["Horodatage"], y=p[f"Mesure · {y}"], mode="lines+markers", name="Mesure"
    )
    tables = []
    for name, result in results.items():
        chart.add_scattergl(
            x=p["Horodatage"],
            y=result.predictions.loc[p.index, f"Prédiction · {y}"],
            name=name,
            mode="lines",
        )
        tables.append(
            result.predictions.rename_axis("Ligne source (base 0)")
            .reset_index()
            .assign(Méthode=name)
        )
    chart.update_layout(xaxis_title="Temps de validation", yaxis_title=y, height=350)
    display_plotly(chart, width="stretch", key=f"pred_comparison_chart_{key}")
    a, b = st.columns(2)
    a.download_button(
        "Télécharger la comparaison (CSV)",
        metrics.to_csv(index=False).encode("utf-8-sig"),
        "comparaison-estimations.csv",
        "text/csv",
        key=f"pred_compare_csv_{key}",
    )
    b.download_button(
        "Télécharger les prédictions comparées (CSV)",
        pd.concat(tables, ignore_index=True).to_csv(index=False).encode("utf-8-sig"),
        "predictions-tabulees.csv",
        "text/csv",
        key=f"pred_compare_rows_{key}",
    )


def _estimate(
    frame: pd.DataFrame,
    data: pd.DataFrame,
    included: pd.Index,
    dates: list[str],
    view: ObservationView,
    key: str,
    root: Path,
    signature: str,
    measured_source: pd.DataFrame | None,
    steps: list[PreprocessingStep] | None,
) -> None:
    st.caption(
        f"{len(data):,} observations dans le périmètre choisi. Les X estiment les Y au même "
        "instant. Les lignes complètes les plus récentes servent à la validation."
    )
    numeric = frame.select_dtypes(include="number").columns.tolist()
    objective = st.radio(
        "Objectif",
        [
            "Ajuster un capteur logiciel",
            "Comparer les modèles",
            "Simuler une panne de capteur",
            "Évaluer Kumo Tabular",
        ],
        key=f"pred_objective_{key}",
        horizontal=True,
    )
    if objective == "Simuler une panne de capteur":
        from sensor_outage_view import render_sensor_outages

        render_sensor_outages(frame, data.index, dates, signature, key, measured_source, steps)
        return
    if objective == "Évaluer Kumo Tabular":
        from kumo_view import render_kumo

        if not numeric or not dates:
            st.info("Choisissez une source avec une cible numérique et une colonne de dates.")
            return
        targets, clock, features = _tabular_inputs(
            frame, _defaults(numeric), numeric, dates, f"{key}_kumo", single_target=True
        )
        render_kumo(data, targets[0], clock, features, signature, key)
        return
    compare = objective == "Comparer les modèles"
    if not compare:
        _library(root, frame.iloc[included].set_axis(included), key)
    if len(numeric) < 2:
        st.info("L’estimation tabulaire nécessite au moins une entrée et une sortie numériques.")
        return
    settings_list = _fit_panel(frame, _defaults(numeric), numeric, dates, key, compare=compare)
    label = "Comparer les estimations" if compare else "Ajuster le modèle"
    cache = f"pred_results_{key}_{compare}"
    run_signature = (signature, tuple(s.model_dump_json() for s in settings_list))
    if st.button(
        label, disabled=not settings_list, key=f"pred_{'compare_fit' if compare else 'fit'}_{key}"
    ):
        results, errors = {}, {}
        for settings in settings_list:
            name = _NAMES[settings.method]
            try:
                with st.spinner(f"Ajustement du modèle · {name}"):
                    results[name] = fit_predictive(data, settings)
            except (PlantEnergyModelerError, ValueError, ImportError, np.linalg.LinAlgError) as exc:
                errors[name] = str(exc)
        st.session_state[cache] = (run_signature, results, errors)
    saved = st.session_state.get(cache)
    if saved is None or saved[0] != run_signature:
        return
    _, results, errors = saved
    for method, message in errors.items():
        st.warning(f"{method} · {message}")
    if not results:
        return
    if compare:
        if len(results) > 1:
            _compare_results(results, key)
        else:
            st.info("Une seule méthode a abouti. Les résultats ci-dessous concernent ce modèle.")
        model_name = st.selectbox("Modèle à examiner", list(results), key=f"pred_review_{key}")
    else:
        model_name = next(iter(results))
    result = results[model_name]
    settings = result.settings
    target = st.selectbox("Sortie à examiner", settings.targets, key=f"pred_show_{key}")
    detail_key = sha256(
        repr((key, signature, settings.model_dump_json(), target)).encode()
    ).hexdigest()[:22]
    for name, model in results.items():
        for note in model.notes:
            st.warning(f"{name} · {note}" if compare else note)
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
    elif settings.method in {"ols", "ridge"}:
        st.markdown("#### Coefficients de régression")
        st.dataframe(
            result.coefficients.query("Sortie == @target"), hide_index=True, width="stretch"
        )
    elif settings.method == "xgboost":
        st.markdown("#### Importance des variables")
        st.dataframe(
            result.feature_importances.query("Sortie == @target"), hide_index=True, width="stretch"
        )
    _reduce(result, data, target, detail_key, root, view.key)
    _save_result(result, root, detail_key, view.key)
    _export(result, target, detail_key)
    if settings.method in {"ols", "ridge", "pls"}:
        from browser_inference_view import render_browser_inference

        render_browser_inference(result.artifacts[target], data, detail_key)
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
