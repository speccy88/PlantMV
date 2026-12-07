"""Variable profiles and literal, case-insensitive filtering for process data selection."""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_timedelta64_dtype,
)

_STATISTICS = ["Minimum", "Maximum", "Moyenne", "Médiane", "Écart-type"]


def variable_catalog(frame: pd.DataFrame, *, dates: bool = False) -> pd.DataFrame:
    records = []
    for name in frame:
        series = frame[name]
        numeric = (
            is_numeric_dtype(series) and not is_bool_dtype(series) and not is_complex_dtype(series)
        )
        if numeric:
            kind = "Numérique"
            values = series.astype(float)
            observed = values.where(np.isfinite(values)).dropna()
        else:
            if is_bool_dtype(series):
                kind = "Booléenne"
            elif is_datetime64_any_dtype(series):
                kind = "Date et heure"
            elif is_timedelta64_dtype(series):
                kind = "Durée"
            else:
                kind = "Catégorielle ou texte"
            observed = series.dropna()
            if kind == "Catégorielle ou texte":
                observed = observed[observed.astype("string").str.strip().ne("")]
        count = len(observed)
        availability = (
            "Sans données" if count == 0 else "Complètes" if count == len(series) else "Partielles"
        )
        row: dict[str, object] = {
            "Variable": str(name),
            "Type": kind,
            "Observations": count,
            "Disponibilité": availability,
        }
        if numeric and count:
            row.update(
                {
                    "Minimum": observed.min(),
                    "Maximum": observed.max(),
                    "Moyenne": observed.mean(),
                    "Médiane": observed.median(),
                    "Écart-type": observed.std(ddof=1),
                }
            )
        if dates:
            row["Premier relevé"] = observed.index[0] if count else pd.NaT
            row["Dernier relevé"] = observed.index[-1] if count else pd.NaT
        records.append(row)
    columns = ["Variable", "Type", "Observations", "Disponibilité", *_STATISTICS]
    if dates:
        columns += ["Premier relevé", "Dernier relevé"]
    return pd.DataFrame.from_records(records, columns=columns).set_index("Variable")


def _search_text(value: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(char)
    )


def matching_variables(
    catalog: pd.DataFrame, query: str, kind: str = "Tous", availability: str = "Toutes"
) -> pd.DataFrame:
    query = _search_text(query.strip())
    mask = catalog.index.map(lambda name: query in _search_text(str(name))).to_numpy(dtype=bool)
    if kind != "Tous":
        mask &= catalog["Type"].eq(kind).to_numpy(dtype=bool)
    if availability == "Avec données":
        mask &= catalog["Observations"].gt(0).to_numpy(dtype=bool)
    elif availability != "Toutes":
        mask &= catalog["Disponibilité"].eq(availability).to_numpy(dtype=bool)
    return catalog.loc[mask]
