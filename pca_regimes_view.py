# ruff: noqa: RUF001
"""Group profiles, comparable historical observations and operating-condition studies."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
    set_observation_selection,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.pca_episodes import sampling_minutes
from plant_energy_modeler.regime_profiles import (
    class_transitions,
    classify_scores,
    group_profile,
    historical_neighbors,
)
from plant_energy_modeler.regime_validation import compare_supervised, evaluate_pca_variant
from plantmv_ui import st
from plot_view import diagnostic_table, display_plotly


def _numeric_fingerprint(values: pd.DataFrame | pd.Series | pd.Index) -> bytes:
    # Include every observation, including the index and exact column order. Streamlit's
    # default large-frame sampling can miss a correction to a single historical observation.
    h = sha256(pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes())
    fields = (
        list(zip(values.columns, values.dtypes.astype(str), strict=True))
        if isinstance(values, pd.DataFrame)
        else [values.name, str(values.dtype)]
    )
    h.update(repr(fields).encode())
    return h.digest()


_cache = st.cache_data(
    show_spinner=False,
    max_entries=4,
    hash_funcs={
        pd.Index: _numeric_fingerprint,
        pd.RangeIndex: _numeric_fingerprint,
        pd.Series: _numeric_fingerprint,
        pd.DataFrame: _numeric_fingerprint,
        pd.Timedelta: lambda duration: duration.value,
    },
)
_classify = _cache(classify_scores)
_neighbors = _cache(historical_neighbors)
_variant = _cache(evaluate_pca_variant)
_supervised = _cache(compare_supervised)


def _group_chart(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    a: pd.Index,
    b: pd.Index,
    reference: pd.Index,
    key: str,
) -> None:
    graph = st.selectbox(
        "Graphique comparatif",
        [
            "Différences standardisées",
            "Diagrammes de quartiles",
            "Histogrammes superposés",
            "Carte thermique des moyennes",
            "Coordonnées parallèles des moyennes",
        ],
        key=f"{key}_graph",
    )
    figure = go.Figure()
    if graph == "Différences standardisées":
        differences = summary["Différence / écart-type de référence"].dropna()
        figure.add_bar(x=differences.index, y=differences.values)
        figure.update_yaxes(title="Différence A − B en écarts-types de référence")
    elif graph in {"Diagrammes de quartiles", "Histogrammes superposés"}:
        variable = st.selectbox("Variable à comparer", summary.index, key=f"{key}_dist")
        units = frame.attrs.get("plantmv_units", {})
        axis_label = f"{variable} ({units[variable]})" if units.get(variable) else variable
        for name, rows in (("A", a), ("B", b)):
            v = (
                pd.to_numeric(frame.loc[rows, variable], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if graph == "Diagrammes de quartiles":
                figure.add_box(y=v, name=name, boxpoints="outliers")
                figure.update_yaxes(title=axis_label)
            else:
                figure.add_histogram(
                    x=v,
                    name=name,
                    opacity=0.55,
                    bingroup="comparaison",
                    histnorm="probability density",
                )
                figure.update_layout(
                    barmode="overlay", yaxis_title="Densité", xaxis_title=axis_label
                )
    else:
        variables = summary.index.tolist()
        ref = (
            frame.loc[reference, variables]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        scale = ref.std()
        means = (
            summary[["Moyenne A", "Moyenne B"]]
            .sub(ref.mean(), axis=0)
            .div(scale.where(scale.gt(0)), axis=0)
        )
        if graph == "Carte thermique des moyennes":
            figure.add_heatmap(
                x=variables,
                y=["A", "B"],
                z=means.T.to_numpy(),
                colorscale="RdBu_r",
                zmid=0,
                colorbar_title="Écarts-types",
            )
        else:
            for col in means.columns:
                figure.add_scatter(x=variables, y=means[col], mode="lines+markers", name=col)
            figure.update_yaxes(title="Moyenne en écarts-types de référence")
    display_plotly(figure, key=f"{key}_comparison_chart", width="stretch")


def _profiles(
    frame: pd.DataFrame,
    a: pd.Index,
    b: pd.Index,
    ref: pd.Index,
    variables: list[str],
    key: str,
    analysis_key: str,
    roles: dict[str, str] | None = None,
) -> None:
    overlap = len(a.intersection(b))
    st.caption(
        f"{len(a):,} observations dans A et {len(b):,} dans B, dont {overlap:,} communes. "
        "Les statistiques utilisent les mesures finies de chaque variable."
    )
    if a.empty or b.empty or not variables:
        st.info("Choisissez deux ensembles non vides et au moins une variable.")
        return
    with st.expander("Différences relatives et méthode de calcul"):
        ratio = st.multiselect(
            "Variables pour lesquelles le zéro physique est significatif",
            variables,
            key=f"{key}_ratio",
        )
        st.caption(
            "La différence relative vaut 100 × (moyenne A − moyenne B) / moyenne B. "
            "Le d de Cohen divise la différence des moyennes par l’écart-type groupé. "
            "Il est indéterminé en cas de mesures communes, de dispersion nulle ou "
            "d’effectif insuffisant. Ces comparaisons sont descriptives."
        )
    summary = group_profile(frame, a, b, ref, variables, ratio)
    sort_col = st.selectbox(
        "Classer les variables par",
        [
            "Amplitude en écarts-types de référence",
            "Différence absolue",
            "Amplitude du d de Cohen",
            "Ordre des variables",
        ],
        key=f"{key}_sort",
    )
    sort = {
        "Amplitude en écarts-types de référence": "Différence / écart-type de référence",
        "Différence absolue": "Différence absolue",
        "Amplitude du d de Cohen": "d de Cohen",
    }.get(sort_col)
    if sort:
        summary = summary.sort_values(sort, key=lambda v: v.abs(), ascending=False, kind="stable")
    _group_chart(frame, summary, a, b, ref, key)
    if roles:
        summary.insert(0, "Rôle déclaré", summary.index.map(roles).fillna(""))
    diagnostic_table(summary, width="stretch")
    st.download_button(
        "Exporter les profils (CSV)",
        summary.to_csv().encode("utf-8-sig"),
        file_name="profils-groupes.csv",
        key=f"{key}_csv",
    )
    left, right = st.columns(2)
    for panel, name, rows in ((left, "A", a), (right, "B", b)):
        panel.button(
            f"Sélectionner les observations de {name}",
            key=f"{key}_choose_{name}",
            on_click=set_observation_selection,
            args=(analysis_key, tuple(rows)),
        )


def _matched(
    frame: pd.DataFrame,
    options: dict[str, pd.Index],
    numeric: list[str],
    time: pd.Series | None,
    view: ObservationView,
) -> None:
    key = view.key + "::voisins"
    left, right = st.columns(2)
    a = options[left.selectbox("Ensemble à examiner", options, key=key + "a")]
    b = options[right.selectbox("Ensemble historique admissible", options, key=key + "b")]
    target = st.selectbox("Mesure à expliquer", numeric, key=key + "target")
    controls = st.multiselect(
        "Mesures définissant les conditions comparables",
        [c for c in numeric if c != target],
        key=key + "controls",
    )
    categories = st.multiselect(
        "Catégories devant être identiques",
        [
            c
            for c in frame
            if c not in [*controls, target] and not pd.api.types.is_datetime64_any_dtype(frame[c])
        ],
        key=key + "cats",
    )
    k = st.number_input("Nombre maximal de voisins par observation", 1, 1000, 5, key=key + "k")
    if not controls:
        st.info("Choisissez les mesures définissant les conditions de comparaison.")
        return
    tolerances = {}
    with st.expander("Tolérances en unités d’origine"):
        for c in st.multiselect("Mesures avec tolérance", controls, key=key + "tol"):
            tolerances[c] = st.number_input(
                f"Écart maximal pour {c}", min_value=0.0, format="%.6g", key=key + "tol_" + c
            )
    st.caption(
        "Les voisins respectent les tolérances et les catégories choisies. La distance "
        "euclidienne est calculée en écarts-types du bassin historique. La cible est exclue "
        "de la distance. Chaque observation examinée est exclue du bassin."
    )
    if time is not None:
        st.caption("Seules les dates antérieures à la première observation examinée sont admises.")
    if not st.toggle("Rechercher les observations comparables", key=key + "run"):
        return
    pairs = _neighbors(
        frame[[*controls, *categories]],
        a,
        b,
        controls,
        categories=categories,
        tolerances=tolerances,
        k=int(k),
        time=time,
    )
    covered = pairs["Observation examinée"].nunique()
    st.caption(
        f"{covered:,} observations appariées sur {len(a):,}. "
        f"{pairs['Voisin historique'].nunique():,} voisins distincts."
    )
    if pairs.empty:
        st.info("Aucun voisin admissible. Vérifiez les périodes, les catégories et les tolérances.")
        return
    pairs = pairs.copy()
    values = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    pairs["Mesure du voisin"] = pairs["Voisin historique"].map(values)
    agg = pairs.groupby("Observation examinée").agg(
        **{
            "Voisins avec mesure": ("Mesure du voisin", "count"),
            "Mesure historique médiane": ("Mesure du voisin", "median"),
            "Distance maximale": ("Distance", "max"),
        }
    )
    agg["Mesure examinée"] = values.reindex(agg.index)
    agg["Écart à la médiane des voisins"] = (
        agg["Mesure examinée"] - agg["Mesure historique médiane"]
    )
    diagnostic_table(agg.set_axis(agg.index + 1), width="stretch")
    shown = pairs.copy()
    shown[["Observation examinée", "Voisin historique"]] += 1
    diagnostic_table(shown, hide_index=True, width="stretch")
    st.button(
        "Sélectionner les voisins historiques",
        on_click=set_observation_selection,
        args=(view.selection_key, tuple(pairs["Voisin historique"].unique())),
        key=key + "select",
    )


def _clusters(
    frame: pd.DataFrame,
    scores: pd.DataFrame,
    options: dict[str, pd.Index],
    time: pd.Series | None,
    model: ExploratoryPCA,
    view: ObservationView,
) -> None:
    key = view.key + "::classes"
    scope = st.selectbox("Ensemble à classer", options, key=key + "set")
    rows = scores.index.intersection(options[scope], sort=False)
    method = st.selectbox(
        "Méthode de classification",
        ["K-means", "Hiérarchique (Ward)", "DBSCAN"],
        key=key + "method",
    )
    count, radius, min_samples = 2, 0.5, 5
    if method == "DBSCAN":
        left, right = st.columns(2)
        radius = left.number_input(
            "Rayon dans l’espace des scores",
            min_value=0.000001,
            value=0.5,
            format="%.6g",
            key=key + "radius",
        )
        min_samples = right.number_input(
            "Observations minimales par voisinage", 1, value=5, key=key + "min"
        )
    else:
        count = st.number_input("Nombre de classes", 2, max(2, len(rows)), 2, key=key + "n")
    st.caption(
        "Les distances utilisent toutes les composantes retenues dans leur échelle de score. "
        "Les classes décrivent une proximité statistique. Leur interprétation physique demande "
        "des informations d’exploitation."
    )
    if not st.toggle("Calculer la classification", key=key + "run"):
        return
    labels = _classify(
        scores.loc[rows], method, count=int(count), radius=radius, min_samples=int(min_samples)
    )
    fig = go.Figure()
    visible = rows.intersection(view.visible, sort=False)
    for name, sub in labels.loc[visible].groupby(labels.loc[visible], sort=False):
        subset = scores.loc[sub.index]
        fig.add_scattergl(
            x=subset.iloc[:, 0],
            y=subset.iloc[:, 1] if scores.shape[1] > 1 else subset.index + 1,
            name=name,
            mode="markers",
            customdata=sub.index.to_numpy().reshape(-1, 1),
            text=sub.index + 1,
            hovertemplate=(
                "Observation %{text}<br>%{x:.4g} · %{y:.4g}<extra>%{fullData.name}</extra>"
            ),
        )
    fig.update_layout(
        xaxis_title=scores.columns[0],
        yaxis_title=(scores.columns[1] if scores.shape[1] > 1 else "Observation"),
    )
    draw_selectable(fig, view, key="classification_scores")
    typical = frame.loc[labels.index, model.variables].apply(pd.to_numeric, errors="coerce")
    diagnostic_table(
        typical.groupby(labels).mean().join(labels.value_counts().rename("Effectif")),
        width="stretch",
    )
    variable = st.selectbox("Distribution par classe", model.variables, key=key + "dist")
    boxes = go.Figure()
    for label, group in typical[variable].groupby(labels, sort=False):
        boxes.add_box(y=group, name=str(label))
    boxes.update_yaxes(title=variable)
    display_plotly(boxes, key=key + "boxes", width="stretch")
    if time is not None:
        with st.expander("Transitions entre classes dans l’ordre temporel"):
            campaign = st.selectbox(
                "Campagne pour les transitions",
                frame.columns.tolist(),
                index=None,
                key=key + "trans_campaign",
            )
            cadence = sampling_minutes(time)
            gap = st.number_input(
                "Écart temporel maximal des transitions (minutes)",
                min_value=0.000001,
                value=max(0.000001, 3 * (cadence or 1.0)),
                format="%.6g",
                key=key + "trans_gap",
            )
            transitions = class_transitions(
                labels, time, campaign=frame[campaign] if campaign else None, max_gap_minutes=gap
            )
            diagnostic_table(transitions, hide_index=True, width="stretch")
            st.caption(
                "Une transition relie deux relevés adjacents de classes différentes "
                "dans une séquence continue et datée de la même campagne."
            )
    name = st.selectbox("Classe à convertir en groupe", list(pd.unique(labels)), key=key + "class")
    st.button(
        "Sélectionner la classe pour créer un groupe",
        on_click=set_observation_selection,
        args=(view.selection_key, tuple(labels.index[labels.eq(name)])),
        key=key + "choose",
    )
    st.caption("Dans « Sélection et groupes », donnez un nom au groupe puis enregistrez-le.")


def _performance(
    frame: pd.DataFrame,
    model: ExploratoryPCA,
    scores: pd.DataFrame,
    ref: pd.Index,
    options: dict[str, pd.Index],
    numeric: list[str],
    view: ObservationView,
) -> None:
    key = view.key + "::performance"
    performance = st.multiselect("Variables de performance", numeric, key=key + "ys")
    if not performance:
        st.info("Choisissez une ou plusieurs mesures de performance, même absentes du modèle ACP.")
        return
    target = st.selectbox("Performance à examiner", performance, key=key + "y")
    scope = st.selectbox("Population de comparaison", options, key=key + "pop")
    values = (
        pd.to_numeric(frame.loc[options[scope], target], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if len(values) < 2:
        st.info("La population doit contenir au moins deux valeurs de performance.")
        return
    with st.expander("Rôles des variables du profil"):
        alternatives = [c for c in numeric if c not in performance]
        manipulated = st.multiselect("Variables manipulables", alternatives, key=key + "manip")
        disturbances = st.multiselect(
            "Perturbations", [c for c in alternatives if c not in manipulated], key=key + "perturb"
        )
        measured = st.multiselect(
            "Autres variables mesurées",
            [c for c in alternatives if c not in [*manipulated, *disturbances]],
            key=key + "mes",
        )
    percentile = st.slider("Part recherchée dans chaque extrémité (%)", 1, 49, 25, key=key + "q")
    low, high = values.quantile([percentile / 100, 1 - percentile / 100])
    if low == high:
        st.info("Les seuils coïncident en raison des ex æquo. Modifiez la part ou la mesure.")
        return
    direction = st.radio(
        "Valeurs recherchées", ["Hautes", "Basses"], horizontal=True, key=key + "dir"
    )
    low_rows, high_rows = values.index[values.le(low)], values.index[values.ge(high)]
    a, b = (high_rows, low_rows) if direction == "Hautes" else (low_rows, high_rows)
    st.caption(
        f"A correspond aux valeurs recherchées. Bornes incluses des extrêmes de {target} "
        f"· {low:.6g} et {high:.6g}. Les ex æquo à la borne sont inclus."
    )
    rows = scores.index.intersection(options[scope], sort=False).intersection(
        view.visible, sort=False
    )
    if len(rows):
        score_names = scores.columns.tolist()
        axes = st.columns(2)
        x = axes[0].selectbox("Score horizontal", score_names, key=key + "x")
        others = [c for c in score_names if c != x]
        y = axes[1].selectbox("Score vertical", others or ["Observation"], key=key + "score_y")
        points = pd.DataFrame(
            {
                "x": scores.loc[rows, x],
                "y": scores.loc[rows, y] if others else rows + 1,
                "info": ["Observation " + str(row + 1) for row in rows],
            },
            index=rows,
        )
        fig = go.Figure()
        add_observation_points(
            fig, points, view, name="Observations", heat=values, heat_title=target
        )
        fig.update_layout(xaxis_title=x, yaxis_title=y)
        draw_selectable(fig, view, key="regime_performance")
    profile_vars = list(
        dict.fromkeys(
            [
                *performance,
                *manipulated,
                *disturbances,
                *measured,
                *model.variables,
            ]
        )
    )
    roles = {
        c: role
        for role, names in (
            ("Performance", performance),
            ("Manipulable", manipulated),
            ("Perturbation", disturbances),
            ("Mesurée", measured),
        )
        for c in names
    }
    _profiles(frame, a, b, ref, profile_vars, key, view.selection_key, roles)
    st.caption(
        "La comparaison décrit les conditions historiques associées à la performance. "
        "Pour tenir compte du régime, sélectionnez A ou B puis ouvrez "
        "« Conditions historiques comparables » avec la sélection active."
    )


def _validation(
    frame: pd.DataFrame,
    model: ExploratoryPCA,
    options: dict[str, pd.Index],
    numeric: list[str],
    time: pd.Series | None,
    view: ObservationView,
) -> None:
    key = view.key + "::validation"
    methods = ["PLS, OLS, PCR et Ridge", "ACP à référence bornée"]
    if time is not None:
        methods.append("ACP dynamique")
    method = st.selectbox("Méthodes à évaluer", methods, key=key + "method")
    panels = st.columns(2)
    training = options[
        panels[0].selectbox("Apprentissage des modèles comparés", options, key=key + "train")
    ]
    choices = list(options)
    default = (
        "Validation indépendante"
        if "Validation indépendante" in options
        else next(
            (k for k, v in options.items() if len(v) >= 2 and training.intersection(v).empty),
            choices[0],
        )
    )
    test = options[
        panels[1].selectbox(
            "Validation des modèles comparés",
            choices,
            index=choices.index(default),
            key=key + "test",
        )
    ]
    if len(test.intersection(training)):
        st.info(
            "Définissez deux ensembles disjoints dans « Définir un ensemble par période "
            "ou catégorie », ou choisissez deux groupes distincts."
        )
        return
    if time is not None:
        chronological = (
            method == "ACP dynamique"
            or st.radio(
                "Ordre de la validation",
                ["Validation chronologique", "Lots ou observations indépendantes"],
                horizontal=True,
                key=key + "order",
            )
            == "Validation chronologique"
        )
        if chronological:
            training_dates, test_dates = time.reindex(training), time.reindex(test)
            if training_dates.isna().any() or test_dates.isna().any():
                st.info(
                    "La validation chronologique exige un horodatage pour chaque ligne "
                    "des deux ensembles. Définissez les ensembles par période."
                )
                return
            if training_dates.max() >= test_dates.min():
                st.info("Choisissez une validation entièrement postérieure à l’apprentissage.")
                return
    if method == "PLS, OLS, PCR et Ridge":
        st.caption(
            "La PLS construit des composantes liées à la cible. La PCR utilise les "
            "directions de variance des entrées. Les quatre modèles sont évalués sur "
            "les mêmes observations complètes. L’espace « Modélisation prédictive » "
            "permet aussi d’enregistrer un modèle et de l’utiliser en surveillance."
        )
        target = st.selectbox("Cible supervisée", numeric, key=key + "target")
        predictors = st.multiselect(
            "Mesures explicatives",
            [c for c in numeric if c != target],
            default=[c for c in model.variables if c != target],
            key=key + "pred_" + target,
        )
        k = st.number_input(
            "Composantes PLS et PCR",
            1,
            max(1, len(predictors)),
            value=min(2, max(1, len(predictors))),
            key=key + "k_sup",
        )
        alpha = st.number_input("Pénalité Ridge", min_value=0.000001, value=1.0, key=key + "alpha")
        if predictors and st.toggle("Évaluer les quatre régressions", key=key + "run_sup"):
            result = _supervised(
                frame.loc[:, [*predictors, target]],
                predictors,
                target,
                training,
                test,
                int(k),
                alpha,
            )
            diagnostic_table(result.metrics, hide_index=True, width="stretch")
            with st.expander("Coefficients, VIP, scores et loadings PLS"):
                diagnostic_table(result.coefficients, width="stretch")
                diagnostic_table(result.loadings.rename_axis("Variable"), width="stretch")
                diagnostic_table(
                    result.scores.set_axis(result.scores.index + 1).rename_axis("Observation"),
                    width="stretch",
                )
        return
    k = st.number_input(
        "Composantes pour chaque ACP",
        1,
        len(model.variables),
        value=len(model.loadings[0]),
        key=key + "k_pca",
    )
    bound, lags, campaign, cadence = 3.0, None, None, None
    if method == "ACP à référence bornée":
        bound = st.number_input(
            "Borne en écarts absolus médians normalisés",
            min_value=0.01,
            value=3.0,
            key=key + "bound",
        )
        st.caption(
            "Les valeurs d’apprentissage sont bornées variable par variable à la médiane "
            "± la borne × 1,4826 × MAD. Toutes les lignes complètes sont conservées. "
            "La validation utilise les mesures originales. Cette estimation limite "
            "l’influence d’extrêmes isolés dans chaque variable."
        )
    else:
        st.caption(
            "Les prédicteurs retardés doivent provenir de la même séquence à cadence "
            "régulière. Un changement de campagne, une lacune ou une rupture de cadence "
            "interrompt l’historique. La validation suit la période d’apprentissage."
        )
        dates = time.loc[training].sort_values().diff().dt.total_seconds().dropna()
        default_cadence = dates.loc[dates.gt(0)].median()
        seconds = st.number_input(
            "Cadence exacte (secondes)",
            min_value=0.000001,
            value=float(default_cadence) if pd.notna(default_cadence) else 1.0,
            format="%.6g",
            key=key + "cadence",
        )
        cadence = pd.Timedelta(seconds, unit="s")
        text = st.text_input(
            "Retards en pas d’échantillonnage, séparés par des virgules", "1", key=key + "lag"
        )
        try:
            lags = [int(v.strip()) for v in text.split(",")]
        except ValueError:
            st.info("Saisissez des retards entiers, par exemple 1,2.")
            return
        column = st.selectbox(
            "Colonne de campagne (facultative)",
            frame.columns.tolist(),
            index=None,
            key=key + "camp",
        )
        campaign = frame[column] if column is not None else None
    if st.toggle("Évaluer la reconstruction sur la validation", key=key + "run_var"):
        table = _variant(
            frame[model.variables],
            model.variables,
            training,
            test,
            int(k),
            bound=bound,
            lags=lags,
            time=time,
            cadence=cadence,
            campaign=campaign,
        )
        diagnostic_table(table, hide_index=True, width="stretch")
        st.caption(
            "Pour chaque mesure, les deux modèles utilisent les mêmes lignes et estiment "
            "la mesure masquée à partir des autres entrées. MAE et RMSE sont exprimées "
            "dans l’unité de la mesure. Une estimation non identifiable reste vide."
        )


def render_regimes(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    frame: pd.DataFrame,
    ref: pd.Index,
    axis: pd.Series,
    view: ObservationView,
    *,
    limits: Mapping[str, float] | pd.Series | None = None,
    origins: dict[str, pd.Index] | None = None,
    validation_rows: pd.Index | None = None,
    mode: str | None = None,
) -> None:
    options = {"Référence du modèle": ref}
    if origins:
        options.update(origins)
    else:
        options.update({"Observations visibles": view.visible})
        options.update({f"Groupe · {g.name}": pd.Index(g.rows) for g in view.groups.groups})
        if view.selection:
            options["Sélection active"] = pd.Index(sorted(view.selection))
    if validation_rows is not None and len(validation_rows):
        options["Validation indépendante"] = validation_rows
    if limits is not None:
        flags = projection.indicators.gt(pd.Series(limits), axis="columns").any(axis=1)
        options["Au moins un dépassement"] = flags.index[flags]
        options["Aucun dépassement des indicateurs"] = flags.index[~flags]
    options = {
        name: frame.index.intersection(v, sort=False) for name, v in options.items() if len(v)
    }
    time = axis if pd.api.types.is_datetime64_any_dtype(axis) else None
    numeric = [
        str(c)
        for c in frame
        if not pd.api.types.is_datetime64_any_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
        and pd.to_numeric(frame[c], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .notna()
        .any()
    ]
    mode = mode or st.selectbox(
        "Analyse des conditions d’exploitation",
        [
            "Profils de deux ensembles",
            "Conditions historiques comparables",
            "Classification des scores",
            "Variables de performance",
            "Comparaison de modèles",
        ],
        key=f"diag_regimes_{view.key}",
    )
    try:
        if mode == "Profils de deux ensembles":
            left, right = st.columns(2)
            a = left.selectbox("Ensemble A", options, key=f"regimes_a_{view.key}")
            other = next(
                (i for i, v in enumerate(options.values()) if len(v) and not v.equals(options[a])),
                0,
            )
            b = right.selectbox("Ensemble B", options, index=other, key=f"regimes_b_{view.key}")
            variables = st.multiselect(
                "Variables du profil",
                numeric,
                default=model.variables,
                key=f"regimes_variables_{view.key}",
            )
            _profiles(
                frame,
                options[a],
                options[b],
                ref,
                variables,
                view.key + "::profils",
                view.selection_key,
            )
        elif mode == "Conditions historiques comparables":
            _matched(frame, options, numeric, time, view)
        elif mode == "Classification des scores":
            _clusters(frame, projection.scores, options, time, model, view)
        elif mode == "Variables de performance":
            _performance(frame, model, projection.scores, ref, options, numeric, view)
        else:
            _validation(frame, model, options, numeric, time, view)
    except (PlantEnergyModelerError, ValueError) as exc:
        st.error(str(exc))
