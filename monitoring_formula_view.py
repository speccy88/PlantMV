# ruff: noqa: RUF001
"""Show how to evaluate a monitoring rule for one observation outside PlantMV."""

import io
import tokenize
from collections.abc import Callable
from pathlib import Path

from plant_energy_modeler.exercise_pca import ExploratoryPCA
from plant_energy_modeler.monitoring_formula import pca_formula
from plant_energy_modeler.pca_library import SavedPCA
from plantmv_ui import language, st

_NAMES = {
    "mesure": "reading",
    "valide": "valid",
    "depassement": "exceeded",
    "limite_basse": "lower_limit",
    "limite_haute": "upper_limit",
    "residu": "residual",
    "seuil_haut": "upper_threshold",
    "seuil": "threshold",
    "valeur": "value",
    "valeurs_propres": "eigenvalues",
    "echelle": "scale",
    "surveiller": "monitor",
}


def _formula_text(source: str) -> str:
    """Translate identifiers only. Quoted channel names and numerical literals stay verbatim."""
    if language() == "fr":
        return source
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return tokenize.untokenize(
        token._replace(string=_NAMES[token.string])
        if token.type == tokenize.NAME and token.string in _NAMES
        else token
        for token in tokens
    )


def _example(source: str, *, language: str) -> None:
    st.code(_formula_text(source), language=language)


def render_monitoring_formulas(
    root: Path,
    source_key: str,
    variables: list[str] | None = None,
    *,
    on_open_pca: Callable[[], None],
    has_source: bool = True,
) -> None:
    st.write("Choisissez la quantité à calculer pour chaque nouvelle observation.")
    metric = st.radio(
        "Indicateur à surveiller",
        ["SPE", "T²", "Mesure individuelle", "Résidu de prédiction"],
        horizontal=True,
        key="monitor_metric",
    )
    if metric == "Mesure individuelle":
        st.write("Utilisez cette règle pour une mesure dont les limites de procédé sont connues.")
        variable = (
            st.selectbox("Mesure à surveiller", variables, key="monitored_sensor")
            if variables
            else None
        )
        left, right = st.columns(2)
        low = left.number_input(
            "Limite basse (facultative)", value=None, key=f"formula_low_{source_key}_{variable}"
        )
        high = right.number_input(
            "Limite haute (facultative)", value=None, key=f"formula_high_{source_key}_{variable}"
        )
        if low is not None and high is not None and low >= high:
            st.warning("La limite haute doit dépasser la limite basse.")
            return
        tests = []
        if low is not None:
            tests.append(f"mesure < {low!r}")
        if high is not None:
            tests.append(f"mesure > {high!r}")
        expression = " or ".join(tests) or "mesure < limite_basse or mesure > limite_haute"
        measure = f"mesure = observation.get({variable!r})\n" if variable else ""
        _example(
            "from math import isfinite\n"
            + measure
            + "valide = mesure is not None and isfinite(mesure)\n"
            + f"depassement = ({expression}) if valide else None",
            language="python",
        )
        st.caption(
            "Exprimez les limites dans l’unité du capteur. Pour une limite unique, "
            "renseignez uniquement ce côté. Vérifiez que la mesure est finie avant "
            "d’appliquer la règle. Une donnée manquante est indéterminée."
        )
        return
    if metric == "Résidu de prédiction":
        names = list(st.session_state.get("monitor_pending_predictions", {}))
        if names:
            from plant_energy_modeler.exercise_predictive import PredictiveArtifact

            name = st.selectbox("Cible du modèle transféré", names, key="monitor_target")
            artifact = PredictiveArtifact.model_validate_json(
                st.session_state["monitor_pending_predictions"][name]
            )
            st.caption(
                f"Cible · {artifact.target}. Entrées requises · " + ", ".join(artifact.predictors)
            )
            if artifact.kind in {"ols", "pls", "ridge"}:
                _example(
                    f"variables = {artifact.predictors!r}\n"
                    f"coefficients = {artifact.coefficients!r}\n"
                    f"prediction = {artifact.intercept!r} + sum(\n"
                    "    c * observation[v] for v, c in zip(variables, coefficients)\n)"
                    f"\nmesure = observation[{artifact.target!r}]",
                    language="python",
                )
            else:
                st.caption("Utilisez la sortie du modèle ajusté comme prédiction pour cette cible.")
        st.write(
            "Pour suivre un écart d’efficacité, comparez la consommation mesurée à celle "
            "attendue pour la même production et les mêmes conditions de fonctionnement."
        )
        _example(
            "from math import isfinite\n"
            "valide = all(v is not None and isfinite(v) for v in (mesure, prediction))\n"
            "residu = mesure - prediction if valide else None\n"
            "depassement = residu > seuil_haut if valide else None",
            language="python",
        )
        st.caption(
            "La prédiction provient de votre modèle pour la même cible, la même période "
            "et la même unité. Une valeur positive indique une mesure supérieure à la "
            "prévision. Calibrez le seuil sur des résidus de référence. Pour une baisse, "
            "comparez au seuil bas. Si une entrée manque, le résultat est indéterminé."
        )
        return
    st.write(
        "Le SPE mesure l’écart entre les mesures et leur reconstruction par l’ACP. Il peut "
        "révéler une relation inhabituelle entre capteurs."
        if metric == "SPE"
        else "Le T² de Hotelling mesure la distance à la référence dans les composantes retenues. "
        "Il peut signaler une combinaison extrême de mesures qui restent cohérentes entre elles."
    )
    options = {}
    payload = st.session_state.get("monitor_pending_pca")
    context = st.session_state.get("monitor_pending_context", (source_key, ()))
    if payload and context[0] == source_key:
        handoff = st.session_state.get("monitor_pending_limits")
        protocol = handoff[1] if handoff and handoff[0] == payload else None
        options["transfert"] = (
            "ACP transférée",
            ExploratoryPCA.model_validate_json(payload),
            protocol,
            context[1],
        )
    for path in sorted((root / "exploration" / "acp").glob("*.json")):
        try:
            record = SavedPCA.model_validate_json(path.read_bytes())
        except (OSError, ValueError):
            st.warning(f"Lecture de l’ACP enregistrée impossible ({path.name}).")
            continue
        if record.source_key == source_key:
            options[path.name] = (
                f"{record.name} · {record.saved_at:%Y-%m-%d %H:%M}",
                record.model,
                record.protocol,
                record.preparation_steps,
            )
    setup = st.expander("Ajuster ou transférer une ACP", expanded=not options)
    with setup:
        if has_source:
            st.button("Ouvrir les réglages ACP", type="primary", on_click=on_open_pca)
            st.markdown(
                "1. Dans **Analyse multivariée → Feuilles**, le bouton ouvre une feuille ACP "
                "de l’analyse active ou crée une feuille **Diagnostics ACP**. Dans une "
                "feuille composée, les réglages sont sous **Modèle ACP de la feuille**.\n"
                "2. Choisissez les **Mesures du modèle ACP** et les **Observations "
                "d’apprentissage**, puis cliquez sur **Ajuster le modèle ACP**.\n"
                "3. Dépliez **Transférer le modèle à la surveillance** et cliquez sur "
                "**Utiliser pour la surveillance**, puis **Ouvrir Surveillance**. Choisissez "
                "**ACP transférée** sous **Modèle ACP de l’analyse**."
            )
            st.caption(
                "Pour retrouver le modèle après la fermeture du projet, utilisez aussi "
                "Enregistrer l’analyse ACP dans le projet sur la feuille ACP. Son nom "
                "apparaîtra dans le sélecteur de Surveillance pour cette analyse."
            )
        else:
            st.info("Choisissez d’abord une source de données dans Analyse multivariée.")
            st.button("Ouvrir Analyse multivariée", on_click=on_open_pca)
    st.latex(r"z_j=(x_j-\mu_j)/s_j,\qquad t=P^\top z")
    st.latex(
        r"\mathrm{SPE}=\sum_j (z_j-(Pt)_j)^2"
        if metric == "SPE"
        else r"T^2=\sum_{a=1}^{k} t_a^2/\lambda_a"
    )
    st.caption(
        "Centrez et réduisez les mesures avec les moyennes μ et les échelles s "
        "d’apprentissage. P contient les vecteurs propres retenus, t les scores et λ "
        "les valeurs propres correspondantes. Signalez une valeur supérieure au seuil "
        "de calibration de l’indicateur."
    )
    if not options:
        return
    picked = st.selectbox(
        "Modèle ACP de l’analyse",
        list(options),
        format_func=lambda k: options[k][0],
        key="monitor_model",
    )
    _, model, protocol, steps = options[picked]
    if steps:
        st.info(
            "Le modèle utilise des données préparées. Reproduisez les étapes de sa référence "
            "avant de fournir les mesures. Un lissage ou un décalage peut nécessiter plusieurs "
            "relevés. Une interpolation ou un décalage vers le futur exige des données ultérieures."
        )
    else:
        st.caption("Entrées de l’ACP · mesures brutes, avant centrage et réduction.")
    limit = None if protocol is None else float(protocol.limits[metric])
    if limit is None:
        st.info(
            "Ce modèle ne contient aucun seuil de calibration. La formule calcule "
            "l’indicateur. Définissez son seuil sur des observations de référence."
        )
    else:
        st.metric(f"Seuil supérieur · {metric}", f"{limit:.8g}")
        st.caption(
            f"Calibration · {protocol.calibration_scope}. Méthode · "
            + (
                "seuil manuel"
                if protocol.method == "manual"
                else f"quantile {protocol.percentile:g} %."
            )
        )
    if metric == "SPE" and len(model.variables) == len(model.loadings[0]):
        st.info(
            "Cette ACP conserve toutes les dimensions. La reconstruction est exacte et "
            "le SPE est nul. Le T² permet d’examiner la distance à la référence."
        )
    st.write(
        "Fournissez les variables dans les unités et avec le prétraitement utilisés "
        "à l’ajustement. Appelez surveiller(observation) avec un dictionnaire de mesures. "
        "Le résultat contient l’indicateur et l’état du dépassement."
    )
    code = _formula_text(pca_formula(model, metric, limit))
    st.code(code, language="python")
    st.download_button(
        "Télécharger la formule Python",
        code,
        file_name=("surveillance-spe.py" if metric == "SPE" else "surveillance-t2.py"),
        mime="text/plain",
    )
