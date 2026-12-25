# ruff: noqa: RUF001
"""Independent campaigns, complete blocks and configuration effects within grade."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field
from scipy import stats  # type: ignore[import-untyped]
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError

Vector = NDArray[np.float64]


@dataclass
class TrialReport:
    recipe: StrictModel
    tables: dict[str, pd.DataFrame]
    notes: list[str]

    def export(self) -> dict[str, object]:
        """Keep unavailable values as JSON null and preserve the exact analysis settings."""
        return {
            "recipe": self.recipe.model_dump(mode="json"),
            "notes": self.notes,
            "tables": {
                name: json.loads(
                    df.to_json(orient="records", date_format="iso", double_precision=15)
                )
                for name, df in self.tables.items()
            },
        }


class TrialRecipe(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    campaign: str
    condition: str
    outcome: str
    unit: str = Field(min_length=1)
    levels: tuple[str, ...] = Field(min_length=2, max_length=12)
    design: Literal["independent", "paired", "adjusted"] = "independent"
    aggregation: Literal["one", "mean", "ratio"] = "one"
    denominator: str | None = None
    ranks: bool = False
    grade: str | None = None
    baseline: str | None = None
    different_slopes: bool = False
    aim: str = ""


def require_columns(frame: pd.DataFrame, names: list[str]) -> None:
    if not frame.columns.is_unique or len(names) != len(set(names)):
        raise ConfigurationError("Choisissez des colonnes distinctes pour chaque rôle.")
    if not set(names).issubset(frame.columns):
        raise ConfigurationError("Une colonne demandée manque dans la sélection.")


def _prepare(frame: pd.DataFrame, spec: TrialRecipe) -> tuple[pd.DataFrame, list[str]]:
    """One row per independent unit and condition, with explicit aggregation only."""
    if len(set(spec.levels)) != len(spec.levels) or not spec.unit.strip():
        raise ConfigurationError("Choisissez des conditions distinctes et une unité de mesure.")
    if (spec.aggregation == "ratio") != (spec.denominator is not None):
        raise ConfigurationError("Le rapport de sommes exige une colonne de dénominateurs.")
    if spec.design == "adjusted":
        if len(spec.levels) != 2 or not spec.grade or spec.ranks:
            raise ConfigurationError("L’ajustement exige un grade et deux conditions.")
        if spec.different_slopes and not spec.baseline:
            raise ConfigurationError("Une pente exige une mesure initiale.")
    elif spec.grade or spec.baseline or spec.different_slopes:
        raise ConfigurationError("Réservez le grade et la charge à l’analyse ajustée.")
    names = [spec.campaign, spec.condition, spec.outcome] + [
        c for c in (spec.denominator, spec.grade, spec.baseline) if c is not None
    ]
    require_columns(frame, names)
    rows = frame.loc[frame[spec.condition].astype("string").isin(spec.levels), names]
    group = rows[spec.condition].astype("string")
    df = pd.DataFrame({"id": rows[spec.campaign].astype("string").str.strip(), "arm": group})
    if df["id"].isna().any() or df["id"].str.strip().eq("").any():
        raise ConfigurationError("Un identifiant de campagne manque dans les conditions retenues.")
    keys = ["id", "arm"]
    if spec.design != "paired" and df.groupby("id").arm.nunique().gt(1).any():
        raise ConfigurationError("Campagnes communes aux groupes. Choisissez un plan apparié.")
    if spec.aggregation == "one" and df.duplicated(keys).any():
        raise ConfigurationError("Clé campagne et condition en double. Vérifiez les identifiants.")
    if spec.grade:
        df["grade"] = rows[spec.grade].astype("string").str.strip().replace("", pd.NA)
        if df.groupby(keys).grade.nunique().gt(1).any():
            raise ConfigurationError("Plusieurs grades pour une même campagne.")
    for role, col in [("y", spec.outcome), ("w", spec.denominator), ("x", spec.baseline)]:
        if col is not None:
            df[role] = pd.to_numeric(rows[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if spec.baseline and df.groupby(keys).x.nunique().gt(1).any():
        raise ConfigurationError("La charge initiale doit rester fixe dans chaque campagne.")
    if spec.denominator and df.w.le(0).any():
        raise ConfigurationError("Chaque dénominateur doit être strictement positif.")
    # A partial campaign could change the energy boundary. Drop its complete cell explicitly.
    valid = df.notna().all(axis=1).groupby([df.id, df.arm]).transform("all")
    complete = df.loc[valid]
    cells = complete.groupby(keys, sort=False)
    data = cells.first()
    data["n"] = cells.size()
    if spec.aggregation == "mean":
        data["y"] = cells.y.mean()
    if spec.aggregation == "ratio":
        data["y"] = cells.y.sum() / cells.w.sum()
    data = data.reset_index()
    if data.empty or not np.isfinite(data.y.to_numpy(dtype=float)).all():
        raise ConfigurationError("Aucune analyse exploitable. Vérifiez les valeurs et les unités.")
    notes = [
        f"{len(frame)} lignes visibles, {len(rows)} dans les conditions retenues. "
        f"{int((~valid).sum())} lignes écartées pour cellules incomplètes ou non finies. "
        f"{len(data)} cellules campagne × condition exploitables.",
        f"Contraste principal fixé dans l’ordre {spec.levels[1]} moins {spec.levels[0]} "
        f"({spec.unit}). Chaque unité indépendante reçoit le même poids.",
    ]
    return data, notes


def _holm(table: pd.DataFrame, col: str, name: str) -> None:
    finite = table[col].notna()
    # Preserve the declared family size even if some contrasts cannot be estimated.
    table[name] = multipletests(table[col].fillna(1).to_numpy(), method="holm")[1]
    table.loc[~finite, name] = np.nan


def _pair(a: Vector, b: Vector, paired: bool, ranks: bool) -> dict[str, object]:
    delta = float(b.mean() - a.mean())
    if paired:
        se2 = float((b - a).var(ddof=1) / len(a))
        df = float(len(a) - 1)
    else:
        va, vb = float(a.var(ddof=1) / len(a)), float(b.var(ddof=1) / len(b))
        se2 = va + vb
        df = se2**2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se2 > 0 else np.nan
    margin = stats.t.ppf(0.975, df) * np.sqrt(se2) if se2 > 0 else np.nan
    if ranks:
        if paired:
            p = stats.wilcoxon(b - a, alternative="two-sided").pvalue if (a != b).any() else np.nan
            method = "Wilcoxon apparié"
        else:
            p = stats.mannwhitneyu(b, a, alternative="two-sided").pvalue
            method = "Mann-Whitney"
    else:
        p = 2 * stats.t.sf(abs(delta) / np.sqrt(se2), df) if se2 > 0 else np.nan
        method = "t apparié" if paired else "t de Welch"
    return {
        "Test": method,
        "Écart moyen": delta,
        "IC 95 % bas": delta - margin,
        "IC 95 % haut": delta + margin,
        "p": p,
    }


def _omnibus(groups: list[Vector], paired: bool, ranks: bool) -> pd.DataFrame:
    if ranks:
        name = "Friedman" if paired else "Kruskal-Wallis"
        same = (
            (np.ptp(np.stack(groups), axis=0) == 0).all()
            if paired
            else np.ptp(np.concatenate(groups)) == 0
        )
        if same:
            raise ConfigurationError("Aucune variation exploitable pour le test de rangs.")
        test = (stats.friedmanchisquare if paired else stats.kruskal)(*groups)
        return pd.DataFrame([{"Test": name, "Statistique": test.statistic, "p": test.pvalue}])
    if not paired:
        if any(g.var() == 0 for g in groups):
            raise ConfigurationError("L’ANOVA de Welch exige une variance dans chaque groupe.")
        result = anova_oneway(groups, use_var="unequal")
        return pd.DataFrame(
            [
                {
                    "Test": "ANOVA de Welch",
                    "F": result.statistic,
                    "ddl 1": result.df[0],
                    "ddl 2": result.df[1],
                    "p": result.pvalue,
                }
            ]
        )
    # Single within-unit factor. Correct F degrees of freedom for nonsphericity.
    values = np.column_stack(groups)
    n, k = values.shape
    centered = values - values.mean(axis=1, keepdims=True)
    residual = centered - centered.mean(axis=0)
    gram = residual.T @ residual
    denom = np.trace(gram)
    if denom <= np.finfo(float).eps * np.sum(centered**2):
        raise ConfigurationError("Les écarts entre phases ont une variance résiduelle nulle.")
    f = n * (n - 1) * np.sum(centered.mean(axis=0) ** 2) / denom
    eps = denom**2 / ((k - 1) * np.sum(gram**2))
    d1 = eps * (k - 1)
    d2 = d1 * (n - 1)
    return pd.DataFrame(
        [
            {
                "Test": "ANOVA répétée, Greenhouse-Geisser",
                "F": f,
                "epsilon": eps,
                "ddl 1": d1,
                "ddl 2": d2,
                "p": stats.f.sf(f, d1, d2),
            }
        ]
    )


def compare_campaigns(frame: pd.DataFrame, spec: TrialRecipe) -> TrialReport:
    data, notes = _prepare(frame, spec)
    if spec.design == "adjusted":
        return _adjust(data, notes, spec)
    paired = spec.design == "paired"
    tables: dict[str, pd.DataFrame] = {}
    if paired:
        good = data.groupby("id").arm.transform("size").eq(len(spec.levels))
        unmatched = data.loc[~good, ["id", "arm"]]
        if not unmatched.empty:
            tables["Blocs incomplets"] = unmatched.rename(
                columns={"id": "Bloc", "arm": "Condition"}
            )
        notes.append(
            f"{unmatched.id.nunique()} blocs incomplets écartés. Seuls les blocs "
            "complets entrent dans tous les tests."
        )
        data = data.loc[good].sort_values("id")
    groups = [data.loc[data.arm.eq(a), "y"].to_numpy(dtype=float) for a in spec.levels]
    if min(map(len, groups)) < 2:
        raise ConfigurationError("Il faut deux unités complètes ou plus dans chaque condition.")
    tables["Conditions"] = pd.DataFrame(
        [
            {
                "Condition": name,
                "Unités": len(g),
                "Moyenne": g.mean(),
                "Médiane": np.median(g),
                "Écart-type": g.std(ddof=1),
            }
            for name, g in zip(spec.levels, groups, strict=True)
        ]
    )
    if len(groups) > 2:
        tables["Test global"] = _omnibus(groups, paired, spec.ranks)
    pairs = pd.DataFrame(
        [
            {
                "Condition": spec.levels[j],
                "Référence": spec.levels[i],
                **_pair(groups[i], groups[j], paired, spec.ranks),
            }
            for i, j in combinations(range(len(groups)), 2)
        ]
    )
    _holm(pairs, "p", "p Holm")
    tables["Contrastes"] = pairs
    tables["Unités analysées"] = data[["id", "arm", "n", "y"]].rename(
        columns={"id": "Campagne ou bloc", "arm": "Condition", "n": "Lignes", "y": "Valeur"}
    )
    notes.append(
        "Les intervalles t individuels portent sur les écarts moyens. Les valeurs p "
        "bilatérales sont corrigées par Holm pour les comparaisons multiples. "
        "Une case vide indique un calcul indéfini."
    )
    if spec.ranks:
        notes.append(
            "Les tests de rangs portent sur les distributions ou les différences "
            "signées. Ils ne testent pas les moyennes des intervalles affichés."
        )
    return TrialReport(spec, tables, notes)


def _adjust(data: pd.DataFrame, notes: list[str], spec: TrialRecipe) -> TrialReport:
    """Grade-specific regressions equivalent to a fully interacted factorial design."""
    from statsmodels.api import OLS

    first, second = spec.levels
    details = []
    effects = []
    for grade, part in data.groupby("grade", sort=True):
        base = part.loc[part.arm.eq(first)]
        test = part.loc[part.arm.eq(second)]
        info: dict[str, object] = {
            "Grade": grade,
            "N référence": len(base),
            "N essai": len(test),
            "Écart brut": float(test.y.mean() - base.y.mean()) if len(base) and len(test) else None,
        }
        details.append(info)
        if min(len(base), len(test)) < 2:
            info["État"] = "Effectif insuffisant"
            continue
        common = part
        target = None
        if spec.baseline:
            lo = max(base.x.min(), test.x.min())
            hi = min(base.x.max(), test.x.max())
            if hi <= lo:
                info["État"] = "Aucune plage commune"
                continue
            info.update({"Minimum commun": lo, "Maximum commun": hi})
            common = part.loc[part.x.between(lo, hi)]
            target = float((hi + lo) / 2)
        binary = common.arm.eq(second).to_numpy(dtype=float)
        info["N commun"] = len(common)
        if min(binary.sum(), len(common) - binary.sum()) < 2:
            info["État"] = "Trop peu de campagnes dans la plage commune"
            continue
        # Trimming can remove the nearest point on one side of the common midpoint.
        # Never extrapolate either fitted arm to a load it no longer spans.
        if target is not None and any(
            not sample.x.min() <= target <= sample.x.max() for _, sample in common.groupby("arm")
        ):
            info["État"] = "Charge cible hors des données retenues"
            continue
        design = [np.ones(len(common)), binary]
        if target is not None:
            centered = common.x.to_numpy(dtype=float) - target
            design.append(centered)
            if spec.different_slopes:
                design.append(centered * binary)
        x = np.column_stack(design)
        if len(x) <= x.shape[1] or np.linalg.cond(x) > 1e10:
            info["État"] = "Coefficients non identifiables"
            continue
        if (np.sum(np.linalg.qr(x, mode="reduced")[0] ** 2, axis=1) > 1 - 1e-9).any():
            info["État"] = "Levier unitaire"
            continue
        y = common.y.to_numpy(dtype=float)
        fit = OLS(y, x).fit(cov_type="HC3", use_t=True)
        if np.linalg.norm(fit.resid) <= 1e-12 * max(1.0, float(np.linalg.norm(y))):
            info["État"] = "Variance résiduelle nulle"
            continue
        info["État"] = "Estimé"
        ci = fit.conf_int()[1]
        effect = {
            "Grade": grade,
            "Écart brut sur plage": y[binary == 1].mean() - y[binary == 0].mean(),
            "Écart estimé": fit.params[1],
            "IC 95 % bas": ci[0],
            "IC 95 % haut": ci[1],
            "ET HC3": fit.bse[1],
            "p": fit.pvalues[1],
        }
        if target is not None:
            effect.update(
                {
                    "Charge cible": target,
                    "Pente référence": fit.params[2],
                    "Pente essai": fit.params[2] + (fit.params[3] if spec.different_slopes else 0),
                }
            )
        if spec.different_slopes:
            effect["p interaction charge"] = fit.pvalues[3]
        effects.append(effect)
    tables = {"Couverture par grade": pd.DataFrame(details)}
    if effects:
        table = pd.DataFrame(effects)
        _holm(table, "p", "p Holm")
        if spec.different_slopes:
            _holm(table, "p interaction charge", "p Holm interaction charge")
        tables["Contrastes par grade"] = table
        if len(table) > 1 and (not spec.different_slopes or table["Charge cible"].nunique() == 1):
            # Wald test for equality of independent configuration effects across grades.
            weights = 1 / (table["ET HC3"].to_numpy() ** 2)
            delta = table["Écart estimé"].to_numpy()
            q = float(weights @ ((delta - np.average(delta, weights=weights)) ** 2))
            tables["Interaction configuration × grade"] = pd.DataFrame(
                [{"Wald χ²": q, "ddl": len(table) - 1, "p": stats.chi2.sf(q, len(table) - 1)}]
            )
        elif len(table) > 1:
            notes.append(
                "Les effets dépendent de la charge et les cibles diffèrent entre "
                "grades. Le test commun d’interaction entre grades est suspendu."
            )
    else:
        notes.append("Aucun contraste estimable. Consultez la couverture par grade.")
    notes.append(
        "Modèles indépendants par grade, erreurs types HC3 et intervalles t "
        "individuels. Holm s’applique à chaque famille de contrastes estimables. "
        "Le test de Wald entre grades est asymptotique."
    )
    if spec.baseline:
        notes.append(
            "Ajustement limité à la plage de charge commune. La cible est son milieu. "
            "Vérifiez la densité des données et la linéarité dans chaque groupe."
        )
    return TrialReport(spec, tables, notes)
