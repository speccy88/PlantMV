# ruff: noqa: RUF001
"""Local evaluation of a pretrained Kumo Tabular regressor on the active observations."""

import platform
import sys
from importlib.util import find_spec
from time import perf_counter

import pandas as pd

from plant_energy_modeler.errors import PlantEnergyModelerError
from plantmv_ui import st


def render_kumo(
    frame: pd.DataFrame, target: str, clock: str, predictors: list[str], signature: str, key: str
) -> None:
    st.subheader(
        "Régression Kumo Tabular",
        help=(
            "Le modèle préentraîné utilise les observations historiques avec une cible connue "
            "comme exemples pour estimer la même mesure sur des observations ultérieures."
        ),
    )
    st.caption(
        "Le calcul s’exécute sur la machine qui héberge PlantMV. Au premier essai, "
        "PlantMV télécharge le modèle choisi depuis Hugging Face et le conserve en cache. "
        "Les données du projet sont traitées sur cette machine."
    )
    left, right = st.columns(2)
    size = left.selectbox(
        "Taille du modèle Kumo",
        ["small", "medium", "large"],
        format_func=str.capitalize,
        key=f"kumo_size_{key}",
        help="Small est le modèle le plus léger pour un premier essai sur CPU. Comparez "
        "l’erreur sur les mêmes dates avant d’augmenter la taille.",
    )
    devices = {"auto": "Automatique", "cpu": "CPU", "cuda": "GPU NVIDIA (CUDA)"}
    if size == "small":
        devices["directml"] = "GPU Windows (DirectML, expérimental)"
    device = right.selectbox(
        "Processeur pour Kumo",
        list(devices),
        format_func=devices.get,
        key=f"kumo_device_{key}_{size}",
        help="Automatique utilise CUDA si PyTorch le détecte, "
        "sinon le CPU. Avec Small sous Windows, choisissez DirectML pour essayer le GPU Radeon.",
    )
    limit = left.number_input(
        "Observations de contexte au maximum",
        min_value=3,
        max_value=4096,
        value=512,
        key=f"kumo_context_{key}",
        help="Nombre maximal d’observations complètes récentes retenues avant la validation. "
        "Une valeur plus petite réduit la mémoire nécessaire.",
    )
    percent = right.slider(
        "Validation chronologique (%)",
        5,
        70,
        20,
        key=f"kumo_validation_{key}",
        help="Part des observations datées avec mesures complètes réservée à la validation. "
        "Les observations d’une même date restent ensemble.",
    )
    installed = find_spec("sdm") is not None
    if device == "directml":
        compatible = (
            sys.platform == "win32"
            and platform.machine().lower() in {"amd64", "x86_64"}
            and (3, 12) <= sys.version_info[:2] <= (3, 14)
        )
        installed = installed and compatible and find_spec("onnxruntime") is not None
        st.caption(
            "DirectML applique le réseau Small avec ONNX Runtime sur la machine Windows qui "
            "exécute PlantMV. Le premier essai avec ce moteur télécharge la conversion "
            "communautaire mrfakename/Kumo-Tabular-ONNX. Certaines opérations restent sur CPU."
        )
        if not compatible:
            st.info("Ce moteur nécessite PlantMV sur Windows x64 avec Python 3.12 à 3.14.")
        elif not installed:
            st.code("uv sync --extra ui --extra kumo-directml", language="bash")
    elif not installed:
        st.info("Pour activer Kumo, installez l’extension dans l’environnement de PlantMV.")
        st.code("uv sync --extra ui --extra kumo", language="bash")
    if not predictors:
        st.info("Sélectionnez au moins une variable explicative.")
    scenario = (signature, target, clock, tuple(predictors), size, limit, percent)
    params = (scenario, device)
    timings_key = f"kumo_timings_{key}"
    state_key = f"kumo_result_{key}"
    if st.button(
        "Évaluer Kumo sur les observations",
        key=f"kumo_run_{key}",
        disabled=not predictors or not installed,
    ):
        from plant_energy_modeler.kumo_tabular import evaluate_kumo

        st.session_state.pop(state_key, None)
        try:
            started = perf_counter()
            with st.spinner("Chargement des poids et calcul des prédictions Kumo"):
                result = evaluate_kumo(
                    frame,
                    predictors=predictors,
                    target=target,
                    time_column=clock,
                    validation_fraction=percent / 100,
                    size=size,
                    device=device,
                    context_limit=limit,
                )
            elapsed = perf_counter() - started
            st.session_state[state_key] = params, result, elapsed
            previous, timings = st.session_state.get(timings_key, (None, {}))
            timings = dict(timings) if previous == scenario else {}
            timings[result.device] = {
                "Moteur": result.device.upper(),
                "Durée (s)": elapsed,
                "MAE": result.metrics["MAE"],
                "RMSE": result.metrics["RMSE"],
            }
            st.session_state[timings_key] = scenario, timings
        except (PlantEnergyModelerError, ValueError, RuntimeError, OSError, ImportError) as exc:
            st.error(f"Évaluation Kumo interrompue. {exc}")
    saved = st.session_state.get(state_key)
    if saved is None or saved[0] != params:
        return
    result = saved[1]
    st.caption(
        f"Kumo Tabular {size.capitalize()} · calcul sur {result.device.upper()} · "
        f"{result.context_rows} observations de contexte sur {result.training_rows} disponibles "
        f"jusqu’au {result.training_end} · {result.validation_rows} en validation · "
        f"{result.prediction_only_rows} en prédiction seule · {result.excluded_rows} écartées. "
        f"Durée, chargement des poids compris · {saved[2]:.2f} s."
    )
    st.markdown("#### Erreurs sur les mêmes observations de validation")
    st.dataframe(
        pd.DataFrame(
            [result.metrics, result.baseline_metrics], index=["Kumo Tabular", "Moyenne du contexte"]
        ).rename_axis("Méthode"),
        width="stretch",
    )
    _, timings = st.session_state[timings_key]
    if len(timings) > 1:
        st.markdown("#### Comparaison des moteurs sur les mêmes données")
        st.dataframe(pd.DataFrame(timings.values()), hide_index=True, width="stretch")
        st.caption(
            "Chaque ligne correspond au dernier essai de ce moteur sur les mêmes observations "
            "avec les mêmes réglages. Répétez les essais une fois les modèles en cache pour "
            "comparer les durées sans le téléchargement initial."
        )
    st.line_chart(
        result.predictions, x="Horodatage", y=["Mesure", "Prédiction", "Moyenne du contexte"]
    )
    st.dataframe(result.predictions, width="stretch")
    st.download_button(
        "Télécharger les résultats Kumo (CSV)",
        result.predictions.rename_axis("Ligne source").to_csv().encode("utf-8-sig"),
        "predictions-kumo.csv",
        "text/csv",
        key=f"kumo_csv_{key}",
    )
