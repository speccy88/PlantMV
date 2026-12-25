# ruff: noqa: RUF001
"""Save full-history Chronos weights and apply a compatible project checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.forecasting import ForecastSettings, forecast_next
from plantmv_ui import st

if TYPE_CHECKING:
    from plant_energy_modeler.chronos_tuning import TunedChronosForecaster

_ERRORS = (PlantEnergyModelerError, OSError, ValueError, RuntimeError, ImportError)


def save_adjustment(
    root: Path,
    key: str,
    config: ForecastSettings,
    forecast: pd.DataFrame,
    model: TunedChronosForecaster,
) -> None:
    from plant_energy_modeler.forecast_checkpoints import save_chronos_checkpoint

    suggested = f"Chronos · {config.target}"[:120].rstrip()
    with st.form(f"forecast_save_tuned_{key}"):
        name = st.text_input("Nom du modèle ajusté", value=suggested, max_chars=120)
        st.caption("Les poids enregistrés proviennent de l’ajustement sur l’historique complet.")
        if st.form_submit_button("Enregistrer le modèle ajusté"):
            try:
                checkpoint = save_chronos_checkpoint(
                    root,
                    name=name.strip() or suggested,
                    settings=config,
                    training_end=forecast["Date origine"].iloc[0],
                    cadence=forecast.attrs["cadence"],
                    utc=forecast.attrs["utc"],
                    model=model,
                )
            except _ERRORS as error:
                st.error(str(error))
            else:
                st.session_state[f"forecast_saved_notice_{key}"] = checkpoint.name
                st.rerun()


def archived_forecasts(
    root: Path,
    key: str,
    frame: pd.DataFrame,
    rows: pd.Index,
    source_signature: str,
    target: str,
    time: str,
    context: int,
    horizons: list[int],
    clocks: list[str],
    targets: list[str],
) -> None:
    from plant_energy_modeler.forecast_checkpoints import (
        list_chronos_checkpoints,
        load_chronos_checkpoint,
    )

    try:
        errors = []
        records = {item.id: item for item in list_chronos_checkpoints(root, errors=errors)}
        for message in errors:
            st.warning(message)
    except _ERRORS as error:
        st.warning(f"Lecture des modèles Chronos enregistrés impossible ({error}).")
        return
    notice = st.session_state.pop(f"forecast_saved_notice_{key}", None)
    if notice:
        st.success(f"Modèle ajusté enregistré dans l’analyse · {notice}")
    if not records:
        return
    labels = {
        item.id: f"{item.name} · {item.training_end}{' UTC' if item.utc else ''}"
        for item in records.values()
    }
    with st.expander("Modèles Chronos ajustés enregistrés"):
        chosen = st.selectbox(
            "Modèle Chronos à utiliser",
            list(records),
            key=f"forecast_checkpoint_{key}",
            format_func=labels.__getitem__,
        )
        checkpoint = records[chosen]
        st.caption(
            f"Cible · {checkpoint.target} · Horodatage · {checkpoint.time_column} · "
            f"Contexte · {checkpoint.context_length} · "
            f"Horizon maximal appris · {max(checkpoint.horizons)} pas · "
            f"Cadence · {pd.Timedelta(checkpoint.cadence_ns, unit='ns')} · "
            f"Fin de l’historique d’ajustement · {checkpoint.training_end}"
            f"{' UTC' if checkpoint.utc else ''}."
        )
        if checkpoint.target not in targets or checkpoint.time_column not in clocks:
            st.info("La cible ou l’horodatage de ce modèle manque dans la feuille.")
            return

        def restore_controls() -> None:
            st.session_state.update(
                {
                    f"forecast_target_{key}": checkpoint.target,
                    f"forecast_clock_{key}": checkpoint.time_column,
                    f"forecast_context_{key}": checkpoint.context_length,
                    f"forecast_horizons_{key}": ", ".join(map(str, checkpoint.horizons)),
                }
            )

        compatible = (
            target == checkpoint.target
            and time == checkpoint.time_column
            and context == checkpoint.context_length
            and max(horizons) <= max(checkpoint.horizons)
        )
        if not compatible:
            st.info(
                "Reprenez la cible, l’horodatage et le contexte du modèle, avec des horizons "
                "jusqu’au plus grand pas appris."
            )
            st.button(
                "Reprendre les paramètres du modèle",
                key=f"forecast_restore_controls_{key}",
                on_click=restore_controls,
            )
            return
        result_key = f"forecast_from_disk_{key}"
        signature = (source_signature, checkpoint.id, target, time, context, tuple(horizons))
        if st.button("Prévoir avec le modèle enregistré", key=f"forecast_apply_saved_{key}"):
            st.session_state.pop(result_key, None)
            try:
                config = ForecastSettings(
                    target=target,
                    time_column=time,
                    context_length=context,
                    horizons=horizons,
                    method="persistence",
                    seed=checkpoint.seed,
                )
                preview = forecast_next(frame, config, source_rows=rows)
                with st.spinner("Chargement des poids enregistrés et calcul des prévisions…"):
                    model = load_chronos_checkpoint(
                        root,
                        checkpoint.id,
                        settings=config.model_copy(update={"method": "foundation_tuned"}),
                        origin=preview["Date origine"].iloc[0],
                        cadence=preview.attrs["cadence"],
                        utc=preview.attrs["utc"],
                    )
                    result = forecast_next(
                        frame,
                        config.model_copy(update={"method": "foundation"}),
                        source_rows=rows,
                        predictor=model,
                    )
                st.session_state[result_key] = (signature, result)
            except _ERRORS as error:
                st.error(str(error))
        saved = st.session_state.get(result_key)
        if saved is not None and saved[0] == signature:
            result = saved[1].assign(Modèle=checkpoint.name)
            st.caption("Ces prévisions utilisent directement les poids enregistrés dans l’analyse.")
            st.dataframe(result, hide_index=True, width="stretch")
            st.download_button(
                "Télécharger les prévisions du modèle enregistré (CSV)",
                result.to_csv(index=False).encode("utf-8-sig"),
                "previsions-modele-ajuste.csv",
                "text/csv",
                key=f"forecast_saved_csv_{key}",
            )
