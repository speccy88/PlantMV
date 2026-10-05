"""Table indépendante 2025 depuis les caches PI bruts, sans import d'anciens modèles.

Exécution: python construire_table_2025.py
Entrées en lecture seule; seules les sorties du présent dossier sont régénérées.
Les valeurs quotidiennes pour régression exigent chaque heure attendue valide.
Une moyenne partielle reste publiée séparément, jamais promue en journée complète.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MV = ROOT / "model" / "MV_Model"
TZ = "America/Toronto"
START = pd.Timestamp("2025-01-01", tz=TZ).tz_convert("UTC")
END = pd.Timestamp("2026-01-01", tz=TZ).tz_convert("UTC")
GRID = pd.date_range(START, END, freq="h", inclusive="left")
DATES = pd.Index(pd.date_range("2025-01-01", "2025-12-31", freq="D").strftime("%Y-%m-%d"), name="date")
LOCAL_DATES = pd.Series(GRID.tz_convert(TZ).strftime("%Y-%m-%d"), index=GRID)
EXPECTED = LOCAL_DATES.value_counts().reindex(DATES).astype(int)
MANIFEST = {}


def read_csv(path, role):
    data = path.read_bytes()
    MANIFEST[str(path.relative_to(ROOT))] = {"role": role, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return pd.read_csv(path)


def safe_name(point):
    return re.sub(r"[^a-z0-9]+", "_", point.lower().replace("%", "pct")).strip("_")


# Liste a priori établie sur descriptions physiques, pas sur corrélation avec Y.
# units_override = vide lorsqu'on conserve les unités du catalogue (sinon à confirmer).
# role: cible, candidat, diagnostic (non recommandé en X sans justification).
SPECS = [
    ("site_mw", "dlb.pi.jiw-tot-9000", "cible", "Compteur global site turbine comprise (confirmation Fred)", "MW"),
    ("production_pate", "dlb.pi.010-xic-7610.pv", "candidat", "Débit massique pâte épaisse tour peroxyde", ""),
    ("vitesse_papier", "dlb.pi.035-si-5530", "candidat", "Vitesse tambour enrouleur MP5", "unité PI non retrouvée dans catalogue"),
    ("casse_mp5", "dlb.pi.casse-mp5-etat", "candidat", "État casse MP5 (cache numérique probablement indisponible)", "code numérique non confirmé"),
    ("doseur_p1", "dlb.pi.010-si-1100", "candidat", "Vitesse doseur primaire P1; indépendance AAPE à confirmer", ""),
    ("doseur_p3", "dlb.pi.010-si-3100", "candidat", "Vitesse doseur primaire P3; indépendance AAPE à confirmer", "RPM à confirmer"),
    ("doseur_r1", "dlb.pi.010-si-5100.pv", "candidat", "Vitesse doseur rejets R1; indépendance AAPE à confirmer", ""),
    ("doseur_r2", "dlb.pi.010-si-5600", "candidat", "Vitesse doseur rejets R2; indépendance AAPE à confirmer", ""),
    ("alimentation_p1", "dlb.pi.hic-1100.pv", "candidat", "Commande convoyeur doseur P1; indépendance AAPE à confirmer", "unité PI à confirmer"),
    ("alimentation_p3", "dlb.pi.hic-3100.pv", "candidat", "Commande convoyeur doseur P3; indépendance AAPE à confirmer", "unité PI à confirmer"),
    ("alimentation_r1", "dlb.pi.010-hic-5100.pv", "candidat", "Commande convoyeur doseur rejets R1; indépendance AAPE à confirmer", ""),
    ("alimentation_r2", "dlb.pi.010-hic-5600.pv", "candidat", "Commande convoyeur doseur rejets R2; indépendance AAPE à confirmer", ""),
    ("sapin_pct", "DLB.PI.012-RMSC-SAPIN", "candidat", "Part sapin demandée", "%"),
    ("sapin_taux", "DLB.PI.012-XI-SAPIN", "candidat", "Débit massique copeaux sapin", ""),
    ("kraft_debit", "dlb.pi.015-ffic-1915.pv", "candidat", "Débit pâte kraft colonne pompage", "unité PI à confirmer"),
    ("kraft_recette_pct", "%KRAFT-REC-MP5", "candidat", "Part kraft recette MP5", "%"),
    ("fibres_longues_recette_pct", "015-XIP-1865", "candidat", "Part fibres longues recette MP5; indépendance AAPE à confirmer", "%"),
    ("grammage_consigne", "035-HMX-Profil_BasisWeight.SP", "candidat", "Consigne grammage papier (grade demandé)", "g/m2 à confirmer"),
    ("temperature_exterieure", "030-TI-0011", "candidat", "Température extérieure", ""),
    ("temperature_riviere", "072-TI-9865", "candidat", "Température eau rivière", ""),
    ("consistance_copeaux_p1", "010-CP-COP-P1", "candidat", "Consistance matière première P1", "%"),
    ("consistance_copeaux_p2", "010-CP-COP-P2", "candidat", "Consistance matière première P2", "%"),
    ("consistance_copeaux_p3", "010-CP-COP-P3", "candidat", "Consistance matière première P3", "%"),
    ("alphatex_pct", "dlb.pi.017-rsmc-alphatex", "candidat", "Composition glaise Alphatex/Capim", "%"),
    ("capim_pct", "dlb.pi.017-hic-capim", "candidat", "Part glaise Capim", "%"),
    ("glaise_debit", "dlb.pi.017-ffic-1067.pv", "candidat", "Débit glaise réservoir dilué; demande de production à confirmer", "unité PI à confirmer"),
    ("tonnage_post_fl", "dlb.pi.015-xi-1475", "diagnostic", "Alimentation presse fibres longues; potentiellement modifiée par AAPE", ""),
    ("tonnage_post_fc", "dlb.pi.015-xi-1144", "diagnostic", "Production post-raffinage fibres courtes; potentiellement modifiée par AAPE", ""),
    ("tonnage_retour_fl", "dlb.pi.015-xi-1785", "diagnostic", "Retour fibres longues; potentiellement modifié par AAPE", ""),
    ("epaisseur_papier", "EPAISSEUR PAPIER ENROULEUSE", "diagnostic", "Épaisseur papier réelle; propriété produite plutôt que consigne", "unité PI à confirmer"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog_path = MV / "outputs/v5_pi/pi_catalog.csv"
    if not catalog_path.exists():
        catalog_path = OUT / "metadata_pi_sans_acces.csv"
    cat = read_csv(catalog_path, "Unités et descriptions PI; copie portable limitée aux métadonnées sans WebID ni adresse serveur")
    meta = read_csv(MV / "outputs/v16_2024_2025/pi_point_quality_v16_2024_2025.csv", "Filiation des tags dans l'extraction V16")
    read_csv(MV / "outputs/v2/dictionnaire_dataparc_v2.csv", "Dictionnaire DataParc (filiation, sans valeurs)")
    catalog = {str(r['name']).strip().lower(): r for _, r in cat.iterrows()}
    metadata = {str(r['point']).strip().lower(): r for _, r in meta.iterrows()}
    hourly = pd.DataFrame({"timestamp_utc": GRID, "timestamp_local": GRID.tz_convert(TZ).astype(str), "date": LOCAL_DATES.values, "duration_hours": 1.0}, index=GRID)
    daily = pd.DataFrame({"date": DATES, "expected_hours": EXPECTED.values}).set_index("date")
    quality, dictionary, anomalies, coverage = [], [], [], []
    valid_hourly = {}
    strict_hourly = {}
    for name, point, role, description, unit_override in SPECS:
        preferred = MV / "outputs/v16_2024_2025/pi_hourly_cache" / f"{safe_name(point)}.csv"
        if not preferred.exists():
            raise FileNotFoundError(preferred)
        raw = read_csv(preferred, f"Moyennes horaires PI brutes: {name}")
        raw['timestamp'] = pd.to_datetime(raw['timestamp'], utc=True, errors='coerce')
        if raw['timestamp'].isna().any():
            raise ValueError(f"Horodatage illisible: {point}")
        if raw['timestamp'].duplicated().any():
            raise ValueError(f"Horodatage dupliqué à résoudre explicitement: {point}")
        numeric = pd.to_numeric(raw['value'], errors='coerce')
        raw['raw_value'] = numeric.where(np.isfinite(numeric))
        for flag in ['good', 'questionable', 'substituted']:
            raw[flag] = raw[flag].astype('string').str.lower().map({'true': True, 'false': False}).astype('boolean')
        frame = raw.set_index('timestamp').reindex(GRID)
        available = frame['point'].notna()
        good = frame['good'].eq(True) & frame['raw_value'].notna()
        strict = good & frame['questionable'].eq(False) & frame['substituted'].eq(False)
        # No clipping, interpolation, zero filling, averaging away missing flags.
        values = frame['raw_value'].where(good)
        strict_values = frame['raw_value'].where(strict)
        valid_hourly[name] = values
        strict_hourly[name] = strict_values
        for col in ['raw_value', 'good', 'questionable', 'substituted']:
            hourly[f'{name}__{col}'] = frame[col]
        hourly[name] = values
        g = pd.DataFrame({'date': LOCAL_DATES, 'available': available, 'numeric': frame.raw_value.notna(), 'good': good.astype('Int64'), 'strict': strict.astype('Int64'), 'questionable': frame.questionable.astype('Int64'), 'substituted': frame.substituted.astype('Int64'), 'value': values, 'strict_value': strict_values})
        q = g.groupby('date').agg(n_present=('available', 'sum'), n_numeric=('numeric', 'sum'), n_good=('good', 'sum'), n_strict=('strict', 'sum'), n_questionable=('questionable', 'sum'), n_substituted=('substituted', 'sum'), mean_partial=('value', 'mean'), sum_partial=('value', lambda s: s.sum(min_count=1)), strict_mean_partial=('strict_value', 'mean')).reindex(DATES)
        q['expected_hours'] = EXPECTED
        q['coverage_good'] = q.n_good / q.expected_hours
        q['complete_good'] = q.n_good.eq(q.expected_hours)
        q['complete_strict'] = q.n_strict.eq(q.expected_hours)
        q['mean_complete'] = q.mean_partial.where(q.complete_good)
        q['sum_complete'] = q.sum_partial.where(q.complete_good)
        q['strict_mean_complete'] = q.strict_mean_partial.where(q.complete_strict)
        q['variable'] = name
        quality.append(q.reset_index())
        daily[name] = q.mean_complete
        daily[f'{name}__n_good'] = q.n_good
        daily[f'{name}__coverage'] = q.coverage_good
        daily[f'{name}__strict'] = q.strict_mean_complete
        if role == 'cible':
            daily['site_mwh'] = q.sum_complete
            daily['site_mwh_partial'] = q.sum_partial
            daily['site_mwh_strict'] = (q.strict_mean_partial * q.expected_hours).where(q.complete_strict)
        catrow = catalog.get(point.lower().removeprefix('dlb.pi.'), {})
        mr = metadata.get(point.lower(), {})
        units = unit_override or str(catrow.get('units', 'unité PI non retrouvée'))
        dictionary.append({'variable': name, 'point': point, 'role': role, 'description': description, 'description_source': mr.get('descriptor', catrow.get('descriptor', '')), 'units': units, 'cache': str(preferred.relative_to(ROOT)), 'daily_rule': 'Moyenne horaire pondérée par durée 1h, uniquement journée entière good et numérique; Y énergie=sum(MW*1h)', 'range_cleaning': 'aucun; valeurs physiques suspectes publiées, non corrigées sans preuve'})
        bad = frame.loc[~good.fillna(False)].copy()
        if len(bad):
            bad['variable'] = name
            bad['cause'] = np.where(bad.point.isna(), 'heure_absente_cache', np.where(bad.raw_value.isna(), 'valeur_non_numerique', 'qualite_PI_non_good'))
            anomalies.append(bad.reset_index(names='timestamp_utc')[['timestamp_utc', 'variable', 'raw_value', 'good', 'questionable', 'substituted', 'cause']])
        coverage.append({'variable': name, 'role': role, 'n_expected': len(GRID), 'n_present': int(available.sum()), 'n_numeric': int(frame.raw_value.notna().sum()), 'n_good': int(good.sum()), 'n_strict': int(strict.sum()), 'n_questionable': int(frame.questionable.sum()), 'n_substituted': int(frame.substituted.sum()), 'days_complete_good': int(q.complete_good.sum()), 'days_complete_strict': int(q.complete_strict.sum()), 'min_good': values.min(), 'max_good': values.max(), 'n_negative_good': int(values.lt(0).sum()), 'n_over100_good_if_pct': int(values.gt(100).sum()) if units == '%' else None})
    # Sums require all components; missing one component never becomes zero.
    groups = {'doseurs_primaires': ['doseur_p1', 'doseur_p3'], 'doseurs_rejets': ['doseur_r1', 'doseur_r2'], 'doseurs_total': ['doseur_p1', 'doseur_p3', 'doseur_r1', 'doseur_r2'], 'alimentation_primaires': ['alimentation_p1', 'alimentation_p3'], 'alimentation_rejets': ['alimentation_r1', 'alimentation_r2']}
    for name, children in groups.items():
        values = pd.concat([valid_hourly[c] for c in children], axis=1).sum(axis=1, min_count=len(children))
        strict_values = pd.concat([strict_hourly[c] for c in children], axis=1).sum(axis=1, min_count=len(children))
        hourly[name] = values
        h = pd.DataFrame({'date': LOCAL_DATES, 'value': values, 'strict_value': strict_values})
        q = h.groupby('date').agg(n_good=('value', 'count'), mean_partial=('value', 'mean'), n_strict=('strict_value','count'), strict_mean_partial=('strict_value','mean')).reindex(DATES)
        q['expected_hours'] = EXPECTED
        q['coverage_good'] = q.n_good / q.expected_hours
        q['complete_good'] = q.n_good.eq(q.expected_hours)
        q['complete_strict'] = q.n_strict.eq(q.expected_hours)
        q['mean_complete'] = q.mean_partial.where(q.complete_good)
        q['strict_mean_complete'] = q.strict_mean_partial.where(q.complete_strict)
        q['variable'] = name
        quality.append(q.reset_index())
        daily[name] = q.mean_complete
        daily[f'{name}__n_good'] = q.n_good
        daily[f'{name}__coverage'] = q.coverage_good
        daily[f'{name}__strict'] = q.strict_mean_complete
        dictionary.append({'variable': name, 'point': ' + '.join(children), 'role': 'candidat_derive', 'description': 'Somme horaire exigeant toutes les composantes; disponibilité et indépendance AAPE à confirmer', 'units': 'somme des unités des composants', 'cache': 'dérivé des caches nommés', 'daily_rule': 'Moyenne uniquement si toute la journée est valide', 'range_cleaning': 'aucun'})
        coverage.append({'variable': name, 'role': 'candidat_derive', 'n_expected': len(GRID), 'n_good': int(values.count()), 'n_strict': int(strict_values.count()), 'days_complete_good': int(q.complete_good.sum()), 'days_complete_strict': int(q.complete_strict.sum()), 'min_good': values.min(), 'max_good': values.max(), 'n_negative_good': int(values.lt(0).sum())})
    daily['production_pate_tonnes'] = daily.production_pate * daily.expected_hours / 24
    pd.DataFrame(dictionary).to_csv(OUT/'dictionnaire_variables.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(OUT/'couverture_variables.csv', index=False, encoding='utf-8-sig')
    hourly.to_csv(OUT/'horaire_2025_avec_qualite.csv', index=False, encoding='utf-8-sig')
    daily.to_csv(OUT/'quotidien_2025_complet_par_variable.csv', encoding='utf-8-sig')
    # Variante de correction technique séparée: les deux moyennes de part FL
    # >100% dépassent 10^16 dans les données. Ce défaut est physique, sans Y.
    # Une journée entière devient indisponible pour cette seule X, sans supprimer Y.
    physical = hourly['fibres_longues_recette_pct'].gt(100)
    physical_log = hourly.loc[physical, ['timestamp_utc','timestamp_local','date','fibres_longues_recette_pct']].copy()
    physical_log['variable'] = 'fibres_longues_recette_pct'
    physical_log['motif'] = 'Part recette FL >100%; dépassement massif confirmé dans cache (ordre 10^16), sans critère sur Y'
    physical_log.to_csv(OUT/'erreurs_physiques_manifestes.csv', index=False, encoding='utf-8-sig')
    corrected = daily.copy()
    n_phys = pd.DataFrame({'date': LOCAL_DATES, 'valid': valid_hourly['fibres_longues_recette_pct'].notna() & ~physical}).groupby('date').valid.sum().reindex(DATES)
    corrected['fibres_longues_recette_pct__n_phys_valid'] = n_phys
    corrected['fibres_longues_recette_pct__phys_coverage'] = n_phys / EXPECTED
    corrected.loc[n_phys.ne(EXPECTED), ['fibres_longues_recette_pct','fibres_longues_recette_pct__strict']] = np.nan
    corrected.to_csv(OUT/'quotidien_2025_erreurs_manifestes_exclues.csv', encoding='utf-8-sig')
    pd.concat(quality, ignore_index=True).to_csv(OUT/'qualite_quotidienne_longue.csv', index=False, encoding='utf-8-sig')
    pd.concat(anomalies, ignore_index=True).to_csv(OUT/'anomalies_horaires.csv', index=False, encoding='utf-8-sig')
    summary = {'period': '2025 année référence avant interventions (confirmation Fred)', 'timezone': TZ, 'n_expected_hours': len(GRID), 'n_days': len(DATES), 'expected_day_lengths': EXPECTED.value_counts().to_dict(), 'target_tag': 'dlb.pi.jiw-tot-9000', 'target_days_complete': int(daily.site_mwh.notna().sum()), 'target_observed_partial_mwh': float(daily.site_mwh_partial.sum()), 'target_mwh_complete_days': float(daily.site_mwh.sum()), 'target_hours_missing': int((daily.expected_hours-daily.site_mw__n_good).sum()), 'timestamp_convention': 'début intervalle [timestamp,timestamp+1h), inféré des bornes cache correspondant exactement START_UTC et END_UTC-1h; client summary ne fournit pas timeType', 'flags': 'good=true et valeur finie pour table principale; variante strict exige questionable=false et substituted=false; originaux conservés', 'aggregation': 'PI Average TimeWeighted 1h. Somme MW*1h en MWh; aucune extrapolation ou interpolation de journée incomplète.', 'caveat': 'PercentGood intrahoraire et métadonnées du serveur non archivés: good=true ne prouve pas 100% de données sources valides à chaque seconde.', 'missing_casse': 'Aucune valeur numérique horaire disponible dans cache V16; aucune moyenne DataParc répétée heure par heure.'}
    (OUT/'resume_construction.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    for rel in ['python/mv_model_selection_v16_2024_2025.py', 'python/pi_web_api/client.py']:
        p=MV/rel
        data=p.read_bytes()
        MANIFEST[str(p.relative_to(ROOT))]={'role':'Audit statique extraction, non exécuté', 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}
    (OUT/'manifest_sources_lues.json').write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding='utf-8')
    assert len(hourly) == 8760 and len(daily) == 365
    assert daily.loc['2025-03-09','expected_hours'] == 23
    assert daily.loc['2025-11-02','expected_hours'] == 25
    assert np.isclose(daily.site_mwh_partial.sum(), hourly.site_mw.sum())
    assert np.array_equal(daily.site_mwh.notna().to_numpy(dtype=bool), daily.site_mw__n_good.eq(daily.expected_hours).to_numpy(dtype=bool))
    assert corrected.site_mwh.equals(daily.site_mwh)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(coverage)[['variable','n_good','days_complete_good']].to_string(index=False))


if __name__ == '__main__':
    main()
