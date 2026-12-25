# ruff: noqa: RUF001
"""Select a read-only SQLite historian, map its columns and import a time range."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from plant_energy_modeler.dataset_validation import require_dataset
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_sqlite import (
    HistorianCatalog,
    HistorianMapping,
    HistorianQuery,
    current_extract,
    database_revision,
    historian_catalog,
    historian_tables,
    save_historian_extract,
    save_table_extract,
)
from plant_energy_modeler.exercise_sqlite import (
    historian_live_loader as sqlite_live_loader,
)
from plantmv_ui import st

__all__ = ["render_sqlite_import", "sqlite_live_loader"]

_METHODS = {
    "Le plus proche": "nearest",
    "Moyenne de chaque intervalle": "mean",
    "Tous les horodatages enregistrés": "native",
}


@st.cache_data(max_entries=16, show_spinner=False)
def _inspect(path: Path, signature: tuple[int, ...]) -> dict[str, list[str]]:
    return historian_tables(path)


@st.cache_data(max_entries=16, show_spinner=False)
def _variables(path: Path, signature: tuple[int, ...], mapping_json: str) -> HistorianCatalog:
    return historian_catalog(path, HistorianMapping.model_validate_json(mapping_json))


def _mapping(tables: dict[str, list[str]], key: str) -> HistorianMapping:
    def choose(
        label: str, options: list[str], default: str, *, optional: bool = False
    ) -> str | None:
        choices: list[str | None] = ([None] if optional else []) + list(options)
        preferred = next(
            (i for i, item in enumerate(choices) if item and item.lower() == default.lower()), 0
        )
        return st.selectbox(
            label,
            choices,
            index=preferred,
            format_func=lambda x: x or "Aucun champ",
            key=f"{key}/{label}/{'|'.join(options)}",
        )

    with st.expander("Correspondance des tables et des champs"):
        left, right = st.columns(2)
        with left:
            vt = choose("Table des variables", list(tables), "VAR_Description")
            assert vt is not None
            fields = tables[vt]
            vid = choose("Identifiant de la variable", fields, "ID")
            name = choose("Nom de la variable", fields, "VariableName")
            desc = choose("Description", fields, "Description", optional=True)
            tag = choose("Tag", fields, "Tag", optional=True)
            unit = choose("Unité", fields, "Units", optional=True)
        with right:
            dt = choose("Table des mesures", list(tables), "Data")
            assert dt is not None
            fields = tables[dt]
            did = choose("Clé de la variable mesurée", fields, "VariableID")
            ts = choose("Horodatage des mesures", fields, "DateTimeValue")
            val = choose("Valeur mesurée", fields, "ValueData")
    assert vid and name and did and ts and val
    return HistorianMapping(
        variables_table=vt,
        variable_id=vid,
        variable_name=name,
        description=desc,
        tag=tag,
        unit=unit,
        data_table=dt,
        data_variable=did,
        timestamp=ts,
        value=val,
    )


def render_sqlite_import(root: Path, database: Path, *, expanded: bool = False) -> Path | None:
    """Return the activated Parquet source after an explicit import."""
    key = f"sqlite/{root.resolve()}/{database.resolve()}"
    previous = current_extract(root, database)
    with st.expander("Connexion à une base SQLite", expanded=expanded):
        try:
            path = database
            tables_available = require_dataset(database).sheets
            modes = ["Table de données", "Extraction temporelle"]
            mode = st.radio(
                "Lecture de la base SQLite",
                modes,
                index=int({"Data", "VAR_Description"}.issubset(tables_available)),
                horizontal=True,
                key=key + "/mode",
            )
            if mode == modes[0]:
                table = st.selectbox("Table SQLite", tables_available, key=key + "/table")
                if st.button("Utiliser cette table", key=key + "/use"):
                    return save_table_extract(root, database, table)
                return previous
            sig = database_revision(path)
            tables = _inspect(path, sig)
            if not tables:
                st.error("La base ne contient aucune table accessible.")
                return previous
            st.success(f"Connexion en lecture seule établie · {len(tables)} tables")
            mapping = _mapping(tables, key + str(path))
            catalog = _variables(path, sig, mapping.model_dump_json())
            ident = hashlib.sha256((str(path) + mapping.model_dump_json()).encode()).hexdigest()[
                :16
            ]
            prefix = f"{key}/{ident}"
            st.dataframe(
                catalog.variables.reset_index(), hide_index=True, width="stretch", height=225
            )
            names = catalog.variables.index.tolist()
            st.caption(
                f"{len(names)} variables. Mesures du {catalog.first:%d/%m/%Y %H:%M:%S} au "
                f"{catalog.last:%d/%m/%Y %H:%M:%S}, selon le champ {mapping.timestamp}."
            )
            if st.button("Sélectionner toutes les variables SQLite", key=prefix + "/all"):
                st.session_state[prefix + "/names"] = names
            selected = st.multiselect(
                "Variables SQLite à importer", names, default=names, key=prefix + "/names"
            )
            st.caption(
                "La période initiale couvre jusqu’à dix jours avant la dernière mesure. "
                "Les heures affichées sont celles de la base."
            )
            if st.button("Dix jours jusqu’à maintenant (Montréal)", key=prefix + "/now"):
                now = datetime.now(ZoneInfo("America/Toronto")).replace(
                    tzinfo=None, second=0, microsecond=0
                )
                st.session_state[prefix + "/from"] = now - timedelta(days=10)
                st.session_state[prefix + "/to"] = now
            left, right = st.columns(2)
            start = left.datetime_input(
                "Début de l’extraction",
                max(
                    catalog.first,
                    catalog.last.replace(second=0, microsecond=0) - timedelta(days=10),
                ),
                key=prefix + "/from",
                format="DD/MM/YYYY",
                step=60,
            )
            end = right.datetime_input(
                "Fin de l’extraction",
                catalog.last,
                key=prefix + "/to",
                format="DD/MM/YYYY",
                step=60,
            )
            method = st.selectbox("Méthode de lecture", list(_METHODS), key=prefix + "/method")
            position = st.radio(
                "Position de l’intervalle",
                ["Avant", "Après"],
                horizontal=True,
                key=prefix + "/position",
                disabled=_METHODS[method] == "native",
            )
            minutes = st.number_input(
                "Intervalle d’acquisition (minutes)",
                min_value=1,
                value=1,
                disabled=_METHODS[method] == "native",
                key=prefix + "/minutes",
            )
            if _METHODS[method] != "native":
                st.caption(
                    "À chaque instant de la grille, PlantMV utilise les mesures de l’intervalle "
                    "choisi. Une case sans mesure reste vide."
                )
            if st.button(
                "Importer les mesures SQLite", key=prefix + "/import", disabled=not selected
            ):
                with st.spinner("Lecture des mesures et enregistrement de l’extraction…"):
                    query = HistorianQuery(
                        database=path,
                        mapping=mapping,
                        variables=selected,
                        start=start,
                        end=end,
                        method=_METHODS[method],
                        minutes=minutes,
                        position="before" if position == "Avant" else "after",
                    )
                    snapshot, _ = save_historian_extract(root, query)
                    return snapshot
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.error(str(exc))
    return previous
