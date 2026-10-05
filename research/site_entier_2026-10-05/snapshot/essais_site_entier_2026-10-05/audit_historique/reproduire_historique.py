"""Independent read-only reproduction of the historical site-meter fits.

No historical modules are imported or executed. Writes stay beside this file.
Run with Python >=3.10, numpy, pandas; openpyxl optional for source cross-check.
All historical energy conversions are reproduced, not endorsed.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'model' / 'MV_Model'
BASE = ROOT / 'outputs' / 'dataset_modelisation_base.csv'
PRED = ROOT / 'outputs' / 'v2' / 'site_entier' / 'predictions_residus_modele_recommande.csv'
COEF = ROOT / 'outputs' / 'v2' / 'site_entier' / 'coefficients_modele_recommande.csv'
Y = 'Y_site_MWh_j'
DAILY_X = ['CASSE_MP5_ETAT', 'TAMBOUR_ENROUL_VITESSE', 'TONNAGE_ALIM_PRESSE_A_VIS_F_L']
WEEKLY_X = ['TAMBOUR_ENROUL_VITESSE', 'X_post_raffinage_tonnage_total']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(y, pred, k):
    y, pred = np.asarray(y), np.asarray(pred)
    e = y-pred
    sse = float(e@e)
    sst = float(((y-y.mean())**2).sum())
    n = len(y)
    return {'n':n,'k':k,'mean_y':float(y.mean()),'sd_y_ddof0':float(y.std()),
            'sum_y_historical_MWh':float(y.sum()), 'SSE':sse, 'SST':sst,
            'r2':1-sse/sst if sst>0 else None,
            'rmse_prediction':float(np.sqrt(sse/n)),
            'cvrmse_prediction_pct':float(100*np.sqrt(sse/n)/y.mean()),
            'cvrmse_fit_n_minus_k_pct':float(100*np.sqrt(sse/(n-k))/y.mean()) if n>k else None,
            'mean_error_observed_minus_predicted':float(e.mean()),
            'durbin_watson':float((np.diff(e)**2).sum()/sse) if sse>0 else None}

def fit_export(frame, xcols, name, split=None):
    used = frame[['Date',Y,*xcols]].replace([np.inf,-np.inf],np.nan).dropna().sort_values('Date').copy()
    train = used if split is None else used.iloc[:split]
    evaluate = used if split is None else used.iloc[split:]
    X = np.column_stack([np.ones(len(train)),train[xcols].to_numpy(float)])
    beta = np.linalg.lstsq(X,train[Y].to_numpy(float),rcond=None)[0]
    Xe = np.column_stack([np.ones(len(evaluate)),evaluate[xcols].to_numpy(float)])
    out = evaluate.copy()
    out['prediction'] = Xe@beta
    out['residual'] = out[Y]-out.prediction
    out['squared_error'] = out.residual**2
    result = metrics(out[Y],out.prediction,len(beta))
    if split is not None:
        result['cvrmse_fit_n_minus_k_pct'] = None
    result.update(name=name,start=str(out.Date.min()),end=str(out.Date.max()),train_n=len(train),
                  train_start=str(train.Date.min()),train_end=str(train.Date.max()),
                  coefficients=dict(zip(['Intercept',*xcols],map(float,beta))),
                  matrix_rank=int(np.linalg.matrix_rank(X)))
    if split is None:
        h = np.einsum('ij,jk,ik->i',X,np.linalg.pinv(X.T@X),X)
        mse = result['SSE']/(len(train)-len(beta))
        out['leverage'] = h
        out['studentized_internal_residual'] = out.residual/np.sqrt(mse*(1-h))
        deleted_mse = (result['SSE']-out.residual**2/(1-h))/(len(train)-len(beta)-1)
        out['studentized_external_residual'] = out.residual/np.sqrt(deleted_mse*(1-h))
        out['cooks_distance'] = out.residual**2/(len(beta)*mse)*h/(1-h)**2
    out.to_csv(HERE/f'{name}_predictions.csv',index=False)
    return result,out

def main():
    sources=[BASE,PRED,COEF,ROOT/'python'/'mv_model_selection.py',ROOT/'outputs'/'dictionnaire_dataparc.csv',ROOT/'workbook'/'DataParc.xlsx']
    before={str(p.relative_to(ROOT)):sha(p) for p in sources}
    df = pd.read_csv(BASE,parse_dates=['Date'])
    df = df.sort_values('Date')
    summary={'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__},
             'data':{'n':len(df),'start':str(df.Date.min()),'end':str(df.Date.max()),
                     'duplicate_dates':int(df.Date.duplicated().sum()),
                     'daily_target_vs_24_times_meter_max_abs':float((df[Y]-24*df.MW_INST_CONSOMME_USINE).abs().max())},
             'fits':[]}
    for name,xcols in [('daily_report_3x',DAILY_X),('daily_v2_2x',DAILY_X[:2])]:
        full,pred=fit_export(df,xcols,name)
        summary['fits'].append(full)
        split=int(len(pred)*.75)
        holdout,_=fit_export(df,xcols,name+'_holdout75_25',split)
        summary['fits'].append(holdout)
        if name=='daily_report_3x':
            pred['sse_contribution_pct']=100*pred.squared_error/pred.squared_error.sum()
            pred.nlargest(30,'squared_error').to_csv(HERE/'daily_report_3x_largest_errors.csv',index=False)
            # Fixed calendar weeks give reproducible contiguous error periods.
            weekly_errors=pred.set_index('Date').resample('W-MON',label='left',closed='left').agg(
                n=(Y,'count'),observed=(Y,'sum'),predicted=('prediction','sum'),
                signed_residual=('residual','sum'),SSE=('squared_error','sum'),
                max_cooks_distance=('cooks_distance','max'),
                mean_casse=('CASSE_MP5_ETAT','mean'),mean_speed=('TAMBOUR_ENROUL_VITESSE','mean'))
            weekly_errors['sse_contribution_pct']=100*weekly_errors.SSE/pred.squared_error.sum()
            weekly_errors.sort_values('SSE',ascending=False).to_csv(HERE/'daily_report_3x_error_periods.csv')
    # All influence/empirical triage thresholds below are learned on training only.
    training,train_pred=fit_export(df.iloc[:274],DAILY_X,'daily_report_3x_training_only')
    summary['fits'].append(training)
    e=train_pred.residual
    median=float(e.median())
    mad=float((e-median).abs().median())
    sigma=float(e.std(ddof=1))
    train_pred['sse_contribution_pct']=100*train_pred.squared_error/train_pred.squared_error.sum()
    train_pred['flag_residual_3sd']=e.abs()>3*sigma
    train_pred['residual_modified_z_mad']=.6744897501960817*(e-median)/mad
    train_pred['flag_residual_mad_3p5']=train_pred.residual_modified_z_mad.abs()>3.5
    train_pred['flag_studentized_3']=train_pred.studentized_external_residual.abs()>3
    train_pred['flag_cook_4_over_n']=train_pred.cooks_distance>4/len(train_pred)
    train_pred['cause']='non confirmee; tri statistique, aucune exclusion'
    train_pred['hypothese_a_verifier']=np.where(train_pred.CASSE_MP5_ETAT>.5,
        'B possible: fraction casse/arret elevee; verifier journal operation',
        'C/D possible: extremite statistique ou fonctionnement mal represente; verifier source')
    train_pred['source_daily_fields_complete']=train_pred[[Y,*DAILY_X]].notna().all(axis=1)
    train_pred.to_csv(HERE/'training_only_diagnostics_all_points.csv',index=False)
    train_pred.sort_values('squared_error',ascending=False).head(30).to_csv(HERE/'training_only_largest_errors.csv',index=False)
    tperiods=train_pred.set_index('Date').resample('W-MON',label='left',closed='left').agg(
        n=(Y,'count'),observed=(Y,'sum'),predicted=('prediction','sum'),
        signed_residual=('residual','sum'),SSE=('squared_error','sum'),
        max_cooks_distance=('cooks_distance','max'),
        min_speed=('TAMBOUR_ENROUL_VITESSE','min'),mean_casse=('CASSE_MP5_ETAT','mean'))
    tperiods['sse_contribution_pct']=100*tperiods.SSE/train_pred.squared_error.sum()
    tperiods['cause']='non confirmee; semaines calendaires fixes, aucune exclusion'
    tperiods.sort_values('SSE',ascending=False).to_csv(HERE/'training_only_error_periods.csv')
    summary['training_triage']={'n':len(train_pred),'residual_sd_ddof1':sigma,
        'residual_median':median,'residual_mad':mad,
        'cook_threshold':4/len(train_pred),
        'counts':{c:int(train_pred[c].sum()) for c in train_pred if c.startswith('flag_')},
        'no_rows_excluded':True}
    delta=df.Date.diff().dt.total_seconds().div(3600)
    summary['timestamp_checks']={'hours_of_day':{str(k):int(v) for k,v in df.Date.dt.hour.value_counts().items()},
        'interval_hours':{str(k):int(v) for k,v in delta.value_counts().items()},
        'non_24h_dates':df.loc[delta.notna()&delta.ne(24),'Date'].astype(str).tolist()}
    # Read source workbook without executing formulas, macros or historical code.
    import openpyxl
    wb=openpyxl.load_workbook(ROOT/'workbook'/'DataParc.xlsx',read_only=True,data_only=True)
    ws=wb.worksheets[0]
    rows=list(ws.iter_rows(values_only=True))
    meter_idx=55  # Dictionary excel_index=56 => BD, zero-based index 55.
    raw=pd.DataFrame({'Date':pd.to_datetime([r[0] for r in rows[2:]],errors='coerce'),
                      'meter':pd.to_numeric([r[meter_idx] for r in rows[2:]],errors='coerce')}).dropna(subset=['Date'])
    joined=df[['Date','MW_INST_CONSOMME_USINE']].merge(raw,on='Date',how='outer',validate='one_to_one',indicator=True)
    summary['source_workbook_crosscheck']={'sheet':ws.title,'meter_excel_column':openpyxl.utils.get_column_letter(meter_idx+1),
        'tag':str(rows[0][meter_idx]),'description':str(rows[1][meter_idx]),'source_valid_dates':len(raw),
        'join_counts':{str(k):int(v) for k,v in joined['_merge'].value_counts().items()},
        'max_abs_meter_difference':float((joined.MW_INST_CONSOMME_USINE-joined.meter).abs().max()),
        'meter_missing':int(raw.meter.isna().sum()),'meter_negative':int((raw.meter<0).sum())}
    wb.close()
    # Reproduce V1 aggregation only for the necessary variables and coverage.
    w=df.set_index('Date')[[Y,*WEEKLY_X,'Y_raffinage_MWh_j']].resample('W-MON',label='left',closed='left').agg(
        {Y:'sum','TAMBOUR_ENROUL_VITESSE':'mean','X_post_raffinage_tonnage_total':'sum','Y_raffinage_MWh_j':'count'})
    w=w.rename(columns={'Y_raffinage_MWh_j':'nb_jours'})
    w.to_csv(HERE/'weekly_all_bins_historical.csv')
    w=w[w.nb_jours>=5].reset_index()
    weekly,pred=fit_export(w,WEEKLY_X,'weekly_report_2x')
    summary['fits'].append(weekly)
    diag,_=fit_export(w.merge(df.set_index('Date')[['CASSE_MP5_ETAT']].resample('W-MON',label='left',closed='left').mean().reset_index(),on='Date'),['CASSE_MP5_ETAT'],'weekly_diagnostic_report_1x')
    summary['fits'].append(diag)
    archived=pd.read_csv(PRED,parse_dates=['Date'])
    join=pred.merge(archived,on='Date',suffixes=('_reproduced','_archived'),validate='one_to_one')
    summary['weekly_archive_crosscheck']={
        'matched_rows':len(join),
        'max_abs_y_difference':float((join[Y+'_reproduced']-join[Y+'_archived']).abs().max()),
        'max_abs_prediction_difference':float((join.prediction_reproduced-join.prediction_archived).abs().max()),
        'archived_metrics':metrics(archived[Y],archived.prediction,3),
        'weeks_by_days':{str(k):int(v) for k,v in w.nb_jours.value_counts().items()},
        'covered_days':int(w.nb_jours.sum()),
        'not_covered_dates':[str(d) for d in df.Date if not any(start<=d<start+pd.Timedelta(days=7) for start in w.Date)]}
    after={str(p.relative_to(ROOT)):sha(p) for p in sources}
    summary['source_integrity']={'sha256_before':before,'sha256_after':after,'unchanged':before==after}
    by_name={m['name']:m for m in summary['fits']}
    checks=[
        ('historical_sources_unchanged',before==after),
        ('source_workbook_rows_reconciled',len(joined)==366 and (joined['_merge']=='both').all()),
        ('source_meter_values_reconciled',summary['source_workbook_crosscheck']['max_abs_meter_difference']<1e-10),
        ('historical_target_formula_reconciled',summary['data']['daily_target_vs_24_times_meter_max_abs']<1e-9),
        ('no_duplicate_dates',not df.Date.duplicated().any()),
        ('daily_r2_report_reproduced',abs(by_name['daily_report_3x']['r2']-.9338270024759583)<1e-9),
        ('daily_cv_report_reproduced',abs(by_name['daily_report_3x']['cvrmse_fit_n_minus_k_pct']-8.481956338292337)<1e-8),
        ('holdout_cv_report_reproduced',abs(by_name['daily_report_3x_holdout75_25']['cvrmse_prediction_pct']-8.096082185337151)<1e-8),
        ('weekly_archived_predictions_reproduced',summary['weekly_archive_crosscheck']['max_abs_prediction_difference']<1e-8),
        ('training_only_diagnostics_before_holdout',pd.to_datetime(train_pred.Date).max()<pd.Timestamp(by_name['daily_report_3x_holdout75_25']['start'])),
    ]
    pd.DataFrame([{'check':name,'passed':bool(passed)} for name,passed in checks]).to_csv(HERE/'reproduction_checks.csv',index=False)
    summary['checks_all_passed']=all(bool(passed) for _,passed in checks)
    (HERE/'audit_reproduction.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame([{k:v for k,v in m.items() if k!='coefficients'} for m in summary['fits']]).to_csv(HERE/'metrics_reproduction.csv',index=False)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
