"""Comparaison hebdomadaire préspécifiée, sans sélection sur scores de test.

Semaines lundi-dimanche de 7 jours entièrement contenues dans chaque fenêtre.
Modèles énergie à durée variable: E_s = h_s/24 * (b0 + somme bi X_i,s).
Aucun ancien modèle importé, aucune imputation et aucune suppression par résidu.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DAILY_PATH = OUT.parent / 'quotidien_2025_complet_par_variable.csv'
EXP = OUT.parents[1]
PROTOCOL = EXP / 'protocole_fige.json'
FEATURES = ['production_pate', 'vitesse_papier', 'doseurs_primaires']
SPECS = {'hebdo_pate_vitesse': FEATURES[:2], 'hebdo_pate_vitesse_doseurs': FEATURES}


def score(y, pred, k=None, fit=False):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    n = len(y)
    if not n:
        return {'n': 0, 'r2': None, 'rmse_MWh': None, 'cvrmse_pct': None}
    residual = y - pred
    sse = float(residual @ residual)
    sst = float(((y-y.mean())**2).sum())
    mean = float(y.mean())
    return {'n': n, 'r2': 1-sse/sst if sst > 1e-10 else None,
            'rmse_MWh': float(np.sqrt(sse/n)), 'cvrmse_pct': float(100*np.sqrt(sse/n)/mean) if mean > 0 else None,
            'cvrmse_ajustement_pct': float(100*np.sqrt(sse/(n-k))/mean) if fit and k is not None and n > k and mean > 0 else None,
            'sse': sse, 'sst': sst, 'mean_Y_MWh': mean,
            'bias_pred_minus_actual_MWh': float((pred-y).mean()),
            'durbin_watson': float(np.diff(residual) @ np.diff(residual)/sse) if sse > 0 else None}


def fit_ols(frame, features):
    x = frame[features].to_numpy(float)
    y = frame.Y_MWh.to_numpy(float)
    duration = frame.hours.to_numpy(float)/24
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    z = (x-center)/scale
    a = np.column_stack([duration, z*duration[:, None]])
    k = a.shape[1]
    if len(frame) <= k+5:
        raise ValueError(f'n apprentissage doit dépasser k+5: n={len(frame)}, k={k}')
    rank = int(np.linalg.matrix_rank(a))
    if rank != k:
        raise ValueError(f'Matrice non plein rang: {rank}/{k}')
    b = np.linalg.lstsq(a, y, rcond=None)[0]
    coef = np.r_[b[0] - np.sum(b[1:]*center/scale), b[1:]/scale]
    prediction = duration * (np.column_stack([np.ones(len(x)), x]) @ coef)
    assert np.allclose(prediction, a@b, atol=1e-8, rtol=1e-10)
    return {'features': features, 'coefficients': coef.tolist(), 'k': k, 'n_train': len(frame),
            'full_rank': True, 'condition_standardized': float(np.linalg.cond(a)),
            'equation': 'E_semaine_MWh = heures/24 * (' + f'{coef[0]:.12g}' + ''.join(f' {c:+.12g} * {f}' for f,c in zip(features, coef[1:])) + ')'}


def predict(model, frame):
    x = frame[model['features']].to_numpy(float)
    return frame.hours.to_numpy(float)/24 * (np.column_stack([np.ones(len(x)), x]) @ np.array(model['coefficients']))


def main():
    OUT.mkdir(exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    columns = ['date','site_mwh','expected_hours'] + FEATURES + [f'{f}__n_good' for f in FEATURES]
    d = pd.read_csv(DAILY_PATH, usecols=columns, parse_dates=['date']).set_index('date')
    assert d.index.is_unique and d.index.is_monotonic_increasing and len(d)==365
    d['week_start'] = d.index - pd.to_timedelta(d.index.dayofweek, unit='D')
    weeks = []
    for start, g in d.groupby('week_start'):
        row = {'week_start': start, 'week_end': start+pd.Timedelta(days=6), 'n_days': len(g),
               'hours': g.expected_hours.sum(), 'Y_MWh_observed': g.site_mwh.sum(min_count=1),
               'n_good_Y_days': g.site_mwh.count()}
        row['Y_MWh'] = row['Y_MWh_observed'] if len(g)==7 and g.site_mwh.notna().all() else np.nan
        for f in FEATURES:
            finite = np.isfinite(g[f].to_numpy(float))
            row[f'n_good_days__{f}'] = int(finite.sum())
            row[f'n_good_hours__{f}'] = float(g[f'{f}__n_good'].sum())
            row[f] = float((g[f]*g.expected_hours).sum()/g.expected_hours.sum()) if len(g)==7 and finite.all() else np.nan
        weeks.append(row)
    w = pd.DataFrame(weeks).set_index('week_start')
    w.to_csv(OUT/'dataset_hebdomadaire_toutes_semaines.csv', encoding='utf-8-sig')
    folds = [{'id':f'validation_{i+1}', **f} for i,f in enumerate(protocol['folds'])]
    folds.append({'id':'test_final_oct_dec', 'train_start':'2025-01-01', 'train_end':protocol['final']['train_end'],
                  'valid_start':protocol['final']['test_start'], 'valid_end':protocol['final']['test_end']})
    decision = {'specifications': SPECS, 'selection': 'aucune; deux équations fixées avant les résultats',
                'comparison': 'Principale: mêmes semaines apprentissage et évaluation pour les deux équations (intersection de ces seules trois X). Couverture native publiée séparément.',
                'min_training_n': 'n > k+5, intercept compris', 'folds': folds,
                'weekly_definition': 'lundi-dimanche, 7 jours, sans chevauchement; chaque semaine doit être entièrement comprise dans la fenêtre évaluée'}
    (OUT/'protocole_hebdomadaire_fixe.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics, predictions, coefficients, coverage, masks = [], [], [], [], []
    models = {}
    for fold in folds:
        for scope in ['commun', 'natif']:
            for mid, features in SPECS.items():
                required = FEATURES if scope=='commun' else features
                quality = np.isfinite(w[['Y_MWh','hours']+required].to_numpy(float)).all(axis=1)
                train_mask = quality & (w.index >= pd.Timestamp(fold['train_start'])) & w.week_end.le(pd.Timestamp(fold['train_end'])) & w.n_days.eq(7)
                eval_mask = quality & (w.index >= pd.Timestamp(fold['valid_start'])) & w.week_end.le(pd.Timestamp(fold['valid_end'])) & w.n_days.eq(7)
                train, evaluation = w.loc[train_mask], w.loc[eval_mask]
                assert len(set(train.index) & set(evaluation.index)) == 0
                assert (train.week_end < evaluation.index.min()).all()
                model = fit_ols(train, features)
                key = f"{fold['id']}__{scope}__{mid}"
                models[key] = model
                for term, value in zip(['intercept_24h']+features,model['coefficients']):
                    coefficients.append({'fold':fold['id'], 'scope':scope, 'model':mid, 'term':term, 'coefficient':value})
                for stage, frame, startstr, endstr in [('apprentissage',train,fold['train_start'],fold['train_end']), ('evaluation',evaluation,fold['valid_start'],fold['valid_end'])]:
                    start, end = pd.Timestamp(startstr), pd.Timestamp(endstr)
                    assert (frame.index >= start).all() and frame.week_end.le(end).all()
                    assert (frame.index.dayofweek==0).all()
                    assert (frame.week_end.dt.dayofweek==6).all() and frame.n_days.eq(7).all()
                    pp = predict(model, frame)
                    expected = d.loc[start:end]
                    selected_days = set()
                    for week_start in frame.index:
                        selected_days.update(pd.date_range(week_start, periods=7, freq='D'))
                    assert len(selected_days) == 7*len(frame)
                    assert selected_days <= set(expected.index)
                    observed_days = expected.loc[expected.index.isin(selected_days)]
                    assert np.isclose(frame.Y_MWh.sum(),observed_days.site_mwh.sum())
                    assert np.isclose(frame.hours.sum(),observed_days.expected_hours.sum())
                    containing_mask = (w.index >= start) & w.week_end.le(end) & w.n_days.eq(7)
                    cov = {'fold':fold['id'],'scope':scope,'model':mid,'stage':stage,'start':startstr,'end':endstr,
                           'requested_days':len(expected), 'covered_days':len(selected_days), 'excluded_days':len(expected)-len(selected_days),
                           'requested_hours':float(expected.expected_hours.sum()), 'covered_hours':float(frame.hours.sum()),
                           'excluded_hours':float(expected.expected_hours.sum()-frame.hours.sum()),
                           'requested_MWh':float(expected.site_mwh.sum()), 'covered_MWh':float(frame.Y_MWh.sum()),
                           'excluded_MWh':float(expected.site_mwh.sum()-frame.Y_MWh.sum()),
                           'calendar_contained_weeks':int(containing_mask.sum()), 'covered_weeks':len(frame),
                           'quality_excluded_contained_weeks':int(containing_mask.sum()-len(frame))}
                    coverage.append(cov)
                    metrics.append({**cov, 'n_train':len(train), 'k':model['k'], 'n_terms':len(features), 'n_raw_X':len(features)+(1 if 'doseurs_primaires' in features else 0), **score(frame.Y_MWh,pp,model['k'],stage=='apprentissage')})
                    for (week_start,row), pred in zip(frame.iterrows(),pp):
                        predictions.append({'fold':fold['id'],'scope':scope,'model':mid,'stage':stage,'week_start':week_start.strftime('%Y-%m-%d'),
                                            'week_end':row.week_end.strftime('%Y-%m-%d'),'hours':row.hours,'actual_MWh':row.Y_MWh,'prediction_MWh':pred,'residual_MWh':row.Y_MWh-pred})
                    for date,row in expected.iterrows():
                        ws = row.week_start
                        complete_calendar = w.loc[ws,'n_days']==7
                        eligible = date in selected_days
                        if eligible: reason='conservé'
                        elif not complete_calendar: reason='semaine partielle à limite année disponible'
                        elif ws < start or ws+pd.Timedelta(days=6) > end: reason='semaine traverse limite fenêtre chronologique'
                        else: reason='semaine avec au moins un jour incomplet pour Y ou X requis'
                        masks.append({'fold':fold['id'],'scope':scope,'model':mid,'stage':stage,'date':date.strftime('%Y-%m-%d'),
                                      'week_start':ws.strftime('%Y-%m-%d'),'eligible':eligible,'reason':reason,'hours':row.expected_hours,'MWh':row.site_mwh})
    m, p = pd.DataFrame(metrics), pd.DataFrame(predictions)
    m.to_csv(OUT/'metriques_hebdomadaires.csv',index=False,encoding='utf-8-sig')
    p.to_csv(OUT/'predictions_hebdomadaires.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coefficients).to_csv(OUT/'coefficients_hebdomadaires.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(OUT/'couverture_hebdomadaire.csv',index=False,encoding='utf-8-sig')
    mask_df=pd.DataFrame(masks)
    mask_df.to_csv(OUT/'masques_quotidiens_vers_semaines.csv',index=False,encoding='utf-8-sig')
    mask_df.groupby(['fold','scope','model','stage','reason'],as_index=False).agg(n_days=('date','size'),hours=('hours','sum'),MWh=('MWh','sum')).to_csv(OUT/'motifs_exclusions.csv',index=False,encoding='utf-8-sig')
    (OUT/'equations_et_modeles.json').write_text(json.dumps(models,ensure_ascii=False,indent=2),encoding='utf-8')
    joint=[]
    for scope in ['commun','natif']:
        for mid in SPECS:
            subset=p.loc[p.scope.eq(scope)&p.model.eq(mid)&p.stage.eq('evaluation')&p.fold.str.startswith('validation_')]
            assert not subset.week_start.duplicated().any()
            joint.append({'scope':scope,'model':mid,'stage':'validation_mai_sept_concatenee',**score(subset.actual_MWh,subset.prediction_MWh), 'covered_hours':float(subset.hours.sum()), 'covered_MWh':float(subset.actual_MWh.sum())})
    joint=pd.DataFrame(joint)
    joint.to_csv(OUT/'validation_concatenee.csv',index=False,encoding='utf-8-sig')
    for fold in folds:
        for stage in ['apprentissage','evaluation']:
            sets=[set(p.loc[p.fold.eq(fold['id'])&p.scope.eq('commun')&p.stage.eq(stage)&p.model.eq(mid),'week_start']) for mid in SPECS]
            assert sets[0]==sets[1]
    manifest={str(path.relative_to(EXP)):{'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in [DAILY_PATH,PROTOCOL,Path(__file__).resolve()]}
    (OUT/'manifest_sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    report=[]
    for _,r in m.loc[m.scope.eq('commun')&m.stage.eq('evaluation')].iterrows():
        report.append(f"{r['fold']}, {r['model']}: n={r['n']}, R2={r['r2']:.5f}, CVRMSE prediction={r['cvrmse_pct']:.3f} %, RMSE={r['rmse_MWh']:.3f} MWh, {r['covered_days']} jours / {r['requested_days']}, {r['excluded_MWh']:.3f} MWh hors comparaison.")
    report.extend(['','Equation: E_semaine = heures/24 * (b0 + somme bi X_i). X sont moyennes pondérées par heures des 7 jours. Les coefficients b0 et bi ont la même convention par jour de 24 h que le modèle quotidien.',
                   'Deux spécifications fixes, aucune sélection sur test ni suppression selon résidu. Le modèle 3 termes comporte 4 mesures X brutes, car doseurs_primaires est la somme P1+P3.',
                   'Principal commun: mêmes semaines apprentissage et évaluation pour les deux modèles. Natif: chaque modèle conserve sa couverture propre; ce score ne doit pas être comparé sans examiner les dates.',
                   'Le minimum n > k+5 est appliqué à chaque apprentissage, k inclut intercept. Les validations hebdomadaires ont peu de points; leurs R2 et CV sont plus incertains et ne prouvent pas la conformité officielle.',
                   'Les bornes Jan/Avril, Avril/Mai, Juin/Juillet, Septembre/Octobre excluent les semaines qui traversent une frontière du découpage courant. Une semaine interne à un apprentissage plus large reste utilisable dans ce découpage.',
                   'Les jours exclus des comparaisons hebdomadaires conservent leur énergie mesurée dans les bilans. Aucun trou ou jour partiel n est converti en zéro. Le 9 mars et le 2 novembre entraînent des semaines de 167 et 169 heures.',
                   'CVRMSE prediction =100*sqrt(SSE/n)/moyenne(Y). CVRMSE ajustement est donné seulement apprentissage OLS plein rang avec n-k. R2 utilise SST autour de la moyenne de Y évalué. R2 ajusté non calculé car durée variable et absence d intercept constant en énergie.',
                   'Durbin-Watson est descriptif sur les semaines retenues triées: les lacunes de couverture empêchent une interprétation équivalente à une série parfaitement contiguë.',
                   'Validation rétrospective: les anciens travaux ont déjà exploré 2025. Cette comparaison hebdomadaire est séparée de la sélection des trois finalistes quotidiens.',
                   'Vérifications PASS: semaines lundi-dimanche de 7 jours, limites chronologiques, aucune semaine commune train/test, minimum apprentissage, égalité des semaines communes, conservation énergie/durée des jours couverts, équivalence équation standardisée/raw.'])
    (OUT/'LIRE_RESULTATS.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(m.loc[m.scope.eq('commun')&m.stage.eq('evaluation'),['fold','model','n','r2','cvrmse_pct','rmse_MWh','covered_days','excluded_MWh']].to_string(index=False))
    print(joint.to_string(index=False))


if __name__=='__main__':
    main()
