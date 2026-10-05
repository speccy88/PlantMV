"""Independent QA of the new modelling engine and its exported predictions.

Extract exact function ASTs; do not call main or rewrite the engine. All synthetic
outputs stay in audit_historique/qa_outputs. Failures remain in qa_checks.csv.
"""
from pathlib import Path
import ast
import hashlib
import json
import sys
import traceback
import warnings

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'runtime_packages'))
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from sklearn.linear_model import HuberRegressor,Ridge
from sklearn.cross_decomposition import PLSRegression

QA=HERE/'qa_outputs';QA.mkdir(exist_ok=True)
SOURCE=ROOT/'modeliser.py'
source=SOURCE.read_text(encoding='utf-8')
ns=dict(Path=Path,np=np,pd=pd,OLS=OLS,json=json,HuberRegressor=HuberRegressor,
        Ridge=Ridge,PLSRegression=PLSRegression,ROOT=ROOT,OUT=QA)
tree=ast.parse(source)
function_nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
exec(compile(ast.Module(body=function_nodes,type_ignores=[]),str(SOURCE),'exec'),ns)
checks=[]

def check(name,fn):
    try:
        detail=fn()
        checks.append({'check':name,'status':'PASS','detail':str(detail or '')})
    except Exception as exc:
        checks.append({'check':name,'status':'FAIL','detail':f'{type(exc).__name__}: {exc}'})

def assert_close(actual,expected,tol=1e-9):
    assert np.allclose(actual,expected,rtol=tol,atol=tol),f'{actual} != {expected}'

def metric_check():
    y=np.array([10.,20.,40.,80.]);p=np.array([12.,23.,38.,79.])
    got=ns['metrics'](y,p,k=2,ols=True)
    sse=18.;sst=float(((y-y.mean())**2).sum())
    assert_close(got['r2'],1-sse/sst)
    assert_close(got['rmse'],np.sqrt(sse/4))
    assert_close(got['cvrmse_pct'],100*np.sqrt(sse/4)/y.mean())
    assert_close(got['cvrmse_ajustement_pct'],100*np.sqrt(sse/2)/y.mean())
    assert_close(got['biais_predit_moins_mesure'],.5)
    assert ns['metrics'](y,p)['cvrmse_ajustement_pct'] is None

check('metric_formulas_and_holdout_no_df_subtraction',metric_check)
check('constant_y_r2_undefined',lambda: assert_close(ns['metrics']([5,5,5],[4,5,6])['r2'] is None,True))
check('nonpositive_y_mean_cv_undefined',lambda: assert_close(ns['metrics']([-1,0,1],[0,0,0])['cvrmse_pct'] is None,True))

dates=pd.date_range('2025-01-01','2025-12-31')
t=np.arange(len(dates))
data=pd.DataFrame({'heures':24.,'x':np.sin(t*.14)*3+10,'x2':np.cos(t*.037)*2+7,'regime':'normal'},index=dates)
data.loc['2025-03-09','heures']=23.;data.loc['2025-11-02','heures']=25.
data['Y_MWh']=data.heures/24*(100+3*data.x+2*data.x2+np.sin(t*.67))

def exposure_check():
    exact=data.copy();exact.Y_MWh=exact.heures/24*(10+2*exact.x)
    model=ns['fit'](exact,['x'])
    assert_close(model['coefficients'],[10,2],1e-8)
    assert_close(ns['predict'](model,exact),exact.Y_MWh,1e-8)

check('energy_exposure_23_24_25h_equation',exposure_check)

def rank_check():
    duplicate=data.copy();duplicate['x_duplicate']=duplicate.x
    model=ns['fit'](duplicate,['x','x_duplicate'])
    assert model['k']==2,f"nominal coefficients {model['k']}, true rank {model['details']['rank']}"

check('ols_k_is_matrix_rank',rank_check)

def invalid_mask_check():
    corrupt=data.iloc[:4].copy()
    corrupt.iloc[0,corrupt.columns.get_loc('x')]=np.inf
    corrupt.iloc[1,corrupt.columns.get_loc('heures')]=0
    corrupt.iloc[2,corrupt.columns.get_loc('Y_MWh')]=-np.inf
    result=np.asarray(ns['mask'](corrupt,['x'],'2025-01-01','2025-12-31'))
    assert result.tolist()==[False,False,False,True],result.tolist()

check('quality_mask_rejects_inf_and_nonpositive_duration',invalid_mask_check)

cfg=json.loads((ROOT/'protocole_fige.json').read_text(encoding='utf-8'))
def folds_check():
    valid=[]
    for f in cfg['folds']:
        assert pd.Timestamp(f['train_end'])<pd.Timestamp(f['valid_start'])
        assert pd.Timestamp(f['valid_end'])<pd.Timestamp(cfg['final']['test_start'])
        valid.extend(pd.date_range(f['valid_start'],f['valid_end']).tolist())
    assert len(valid)==len(set(valid)),'duplicate validation dates'
    assert pd.Timestamp(cfg['final']['train_end'])<pd.Timestamp(cfg['final']['test_start'])

check('frozen_folds_order_nonoverlap_final_boundary',folds_check)
specs=[dict(id='qa_ols',features=['x','x2'],method='ols',family='simple',raw_variables=2,terms=2),
       dict(id='qa_trim',features=['x'],method='trim3',family='variante',raw_variables=1,terms=1)]

def leakage_check():
    r1,_=ns['run'](data,[dict(s) for s in specs],prefix='original_')
    p1=pd.read_csv(QA/'original_predictions_validation_tous_essais.csv')
    changed=data.copy();changed.loc['2025-10-01':,'Y_MWh']+=1e8;changed.loc['2025-10-01':,'x']*=-1e8
    r2,_=ns['run'](changed,[dict(s) for s in specs],prefix='test_perturbe_')
    p2=pd.read_csv(QA/'test_perturbe_predictions_validation_tous_essais.csv')
    pd.testing.assert_frame_equal(p1,p2)
    pd.testing.assert_frame_equal(r1.reset_index(drop=True),r2.reset_index(drop=True))
    assert p1.groupby('model').size().eq(153).all()
    assert not p1.duplicated(['model','date']).any()

check('oct_dec_y_x_cannot_affect_validation_scores_or_predictions',leakage_check)

def no_test_filter_check():
    changed=data.copy();changed.loc['2025-05-15','Y_MWh']=1e8
    ns['run'](changed,[dict(specs[1])],prefix='outlier_validation_')
    pred=pd.read_csv(QA/'outlier_validation_predictions_validation_tous_essais.csv')
    assert len(pred)==153
    row=pred.loc[pred.date.eq('2025-05-15')]
    assert len(row)==1 and row.y.iloc[0]==1e8

check('trim_training_only_preserves_large_validation_error',no_test_filter_check)

def scaler_fit_check():
    train=data.loc[:'2025-04-30'].copy()
    before=ns['fit'](train,['x','x2'],'ridge',1.)
    d=train.heures.to_numpy()/24
    x=train[['x','x2']].to_numpy();center=x.mean(0);scale=x.std(0);z=(x-center)/scale
    direct=Ridge(alpha=1.).fit(z,train.Y_MWh.to_numpy()/d,sample_weight=d*d)
    expected=d*direct.predict(z)
    assert_close(ns['predict'](before,train),expected,1e-9)

check('ridge_train_scaling_and_coefficient_export',scaler_fit_check)

def pls_eq_check():
    train=data.loc[:'2025-04-30'].copy()
    model=ns['fit'](train,['x','x2'],'pls',2)
    x=train[['x','x2']].to_numpy();z=(x-x.mean(0))/x.std(0);d=train.heures.to_numpy()/24
    direct=PLSRegression(n_components=2,scale=False).fit(z,train.Y_MWh.to_numpy()/d)
    assert_close(ns['predict'](model,train),d*direct.predict(z).ravel(),1e-9)

check('pls_equation_matches_model_predict',pls_eq_check)

def hac_transform_check():
    train=data.loc[:'2025-09-30'].copy()
    model=ns['fit'](train,['x','x2'],'ols')
    draw=np.column_stack([np.ones(len(train)),train[['x','x2']].to_numpy()])*train.heures.to_numpy()[:,None]/24
    direct=OLS(train.Y_MWh.to_numpy(),draw).fit().get_robustcov_results(cov_type='HAC',maxlags=7)
    assert_close(model['details']['se_HAC_coefficients_bruts'],direct.bse,1e-8)
    assert_close(model['coefficients'],direct.params,1e-8)

check('hac_covariance_raw_coefficient_transform_matches_direct_fit',hac_transform_check)

result_path=ROOT/'resultats'
required=['finalistes_metrics.csv','predictions_finalistes.csv','coefficients_finalistes.csv','table_analytique.csv','modeles_finalistes.json']
if all((result_path/f).exists() for f in required):
    met=pd.read_csv(result_path/'finalistes_metrics.csv')
    pred=pd.read_csv(result_path/'predictions_finalistes.csv')
    coefs=pd.read_csv(result_path/'coefficients_finalistes.csv')
    actual=pd.read_csv(result_path/'table_analytique.csv',index_col=0,parse_dates=True)
    model_json=json.loads((result_path/'modeles_finalistes.json').read_text(encoding='utf-8'))
    def final_metrics_check():
        for _,row in met.iterrows():
            pp=pred.loc[pred.model.eq(row.model)&pred.stage.eq(row.stage)].sort_values('date')
            y=pp.y.to_numpy();p=pp.prediction.to_numpy();sse=float(((y-p)**2).sum());n=len(y)
            assert n==row.n
            assert_close(row.r2,1-sse/((y-y.mean())**2).sum(),1e-9)
            assert_close(row.rmse,np.sqrt(sse/n),1e-9)
            assert_close(row.cvrmse_pct,100*np.sqrt(sse/n)/y.mean(),1e-9)
            assert_close(row.biais_predit_moins_mesure,(p-y).mean(),1e-9)
            assert_close(row.energie_MWh,y.sum(),1e-9)
            if row.stage=='test_oct_dec':
                assert pd.isna(row.cvrmse_ajustement_pct)
            assert not pp.date.duplicated().any()
    check('final_metrics_recomputed_from_exported_predictions',final_metrics_check)
    def exported_equation_check():
        for (mid,stage),pp in pred.groupby(['model','stage']):
            model=model_json[mid][stage]
            frame=actual.loc[pd.to_datetime(pp.date)]
            terms=coefs.loc[coefs.model.eq(mid)&coefs.stage.eq(stage)]
            byterm=terms.set_index('term').coefficient
            independent=(byterm.loc['intercept_24h']+sum(byterm.loc[f]*frame[f] for f in model['features']))*frame.heures/24
            assert_close(independent.to_numpy(),pp.prediction.to_numpy(),1e-8)
            assert_close(frame.Y_MWh,pp.y,1e-9)
    check('final_exported_equations_reproduce_predictions',exported_equation_check)
    def selection_check():
        ranking=pd.read_csv(result_path/'classement_essais.csv')
        specs_saved=json.loads((result_path/'specifications_avant_scores.json').read_text(encoding='utf-8'))
        selected=json.loads((result_path/'selection_avant_test.json').read_text(encoding='utf-8'))['selected']
        independent=[ranking.loc[ranking.family.eq(f)].iloc[0]['id'] for f in ['simple','enrichi','variante']]
        assert selected==independent
        specmap={s['id']:s for s in specs_saved}
        assert specmap['ols_enrichi6']['raw_variables']==6
        assert specmap['ols_enrichi6']['terms']==5
        assert specmap['ols_interaction_sapin']['raw_variables']==3
        assert specmap['ols_interaction_sapin']['terms']==4
        for mid in selected:
            assert_close(model_json[mid]['ajustement_jan_sept']['coefficients'],model_json[mid]['test_oct_dec']['coefficients'])
        return 'Selection exactly first per family in pretest validation ranking; Jan–Sept/test coefficients identical'
    check('finalists_selected_from_validation_only_and_exact_raw_term_counts',selection_check)
    def masks_check():
        masks=pd.read_csv(result_path/'masques_finalistes.csv')
        stage_windows={'ajustement_jan_sept':('2025-01-01','2025-09-30'),
                       'test_oct_dec':('2025-10-01','2025-12-31'),
                       'reajuste_2025':('2025-01-01','2025-12-31')}
        for mid,stages in model_json.items():
            for stage,model in stages.items():
                lo,hi=stage_windows[stage]; frame=actual.loc[lo:hi]
                independently_valid=np.isfinite(frame[['Y_MWh','heures',*model['features']]].to_numpy(float)).all(axis=1)&(frame.heures.to_numpy()>0)
                mm=masks.loc[masks.model.eq(mid)&masks.stage.eq(stage)]
                assert len(mm)==len(frame)
                assert set(mm.loc[mm.eligible,'date'])==set(frame.index[independently_valid].strftime('%Y-%m-%d'))
                pp=pred.loc[pred.model.eq(mid)&pred.stage.eq(stage)]
                assert set(pp.date)==set(mm.loc[mm.eligible,'date'])
                row=met.loc[met.model.eq(mid)&met.stage.eq(stage)].iloc[0]
                assert row.n_exclus_qualite==int((~independently_valid).sum())
                assert_close(row.MWh_exclus_qualite,float(frame.loc[~independently_valid,'Y_MWh'].sum()))
                if frame.heures.nunique()>1: assert pd.isna(row.r2_ajuste)
    check('final_masks_quality_exclusions_and_adjusted_r2_duration_convention',masks_check)
    def common_metrics_check():
        common=pd.read_csv(result_path/'finalistes_comparaison_commune.csv')
        windows_n={'ajustement_jan_sept':273,'test_oct_dec':92,'reajuste_2025':365}
        for stage,stagepred in pred.groupby('stage'):
            shared=set.intersection(*(set(g.date) for _,g in stagepred.groupby('model')))
            for _,row in common.loc[common.stage.eq(stage)].iterrows():
                pp=stagepred.loc[stagepred.model.eq(row.model)&stagepred.date.isin(shared)]
                y=pp.y.to_numpy();p=pp.prediction.to_numpy();sse=float(((y-p)**2).sum())
                assert row.n==len(shared)
                assert_close(row.r2,1-sse/((y-y.mean())**2).sum())
                assert_close(row.cvrmse_pct,100*np.sqrt(sse/len(pp))/y.mean())
                assert_close(row.couverture_jours_pct,100*len(shared)/windows_n[stage])
    check('final_common_dates_metrics_and_full_window_coverage',common_metrics_check)
    def taxonomy_scores_unchanged_check():
        oldroot=ROOT/'historique_taxonomie'
        old=pd.read_csv(oldroot/'classement_essais.csv').sort_values('id').reset_index(drop=True)
        new=pd.read_csv(result_path/'classement_essais.csv').sort_values('id').reset_index(drop=True)
        changed=old.loc[old.family.ne(new.family),'id'].tolist()
        assert changed==['ols_interaction_grammage','ols_interaction_sapin'],changed
        assert new.loc[new.id.isin(changed),'family'].eq('simple').all()
        text_changed=old.loc[old.justification.ne(new.justification),'id'].tolist()
        assert set(text_changed)<=set(changed),text_changed
        for i in old.index[old.justification.ne(new.justification)]:
            assert new.loc[i,'justification']==old.loc[i,'justification']+'; trois mesures, quatre termes'
        pd.testing.assert_frame_equal(old.drop(columns=['family','justification']),new.drop(columns=['family','justification']),check_exact=False,rtol=1e-11,atol=1e-11)
        po=pd.read_csv(oldroot/'predictions_validation_tous_essais.csv').sort_values(['model','fold','date']).reset_index(drop=True)
        pn=pd.read_csv(result_path/'predictions_validation_tous_essais.csv').sort_values(['model','fold','date']).reset_index(drop=True)
        pd.testing.assert_frame_equal(po,pn,check_exact=False,rtol=1e-11,atol=1e-11)
        return 'Only two family labels and their count explanations changed; all validation scores and predictions unchanged'
    check('taxonomy_only_change_preserves_all_validation_scores_and_predictions',taxonomy_scores_unchanged_check)
    def huber_no_ols_check():
        selected=json.loads((result_path/'selection_avant_test.json').read_text(encoding='utf-8'))['selected']
        assert 'huber_simple' in selected
        dp=pd.read_csv(result_path/'diagnostics_points_apprentissage.csv')
        hub=dp.loc[dp.model.eq('huber_simple')]
        assert len(hub)>0,'Huber diagnostic export not yet available'
        assert hub[['studentise_interne','levier','cook']].isna().all().all()
        ep=pd.read_csv(result_path/'periodes_erreurs_apprentissage.csv')
        assert ep.loc[ep.model.eq('huber_simple'),'cook_max'].isna().all()
        hac=pd.read_csv(result_path/'coefficients_intervalles_HAC.csv')
        assert not hac.model.eq('huber_simple').any()
        assert met.loc[met.model.eq('huber_simple'),['r2_ajuste','cvrmse_ajustement_pct']].isna().all().all()
        for _,m in model_json['huber_simple'].items():
            assert m['method']=='huber'
            assert not any('p_values' in key or 't_conditionnels' in key or 'HAC' in key for key in m['details'])
        cp=pd.read_csv(result_path/'cusum_residus_diagnostic.csv')
        assert cp.model.eq('huber_simple').any()
        up=pd.read_csv(result_path/'incertitude_biais_predictif.csv')
        assert up.model.eq('huber_simple').any()
    check('huber_no_ols_influence_pvalues_df_or_hac_but_residual_diagnostics_present',huber_no_ols_check)
else:
    checks.append({'check':'final_exported_artifacts','status':'PENDING','detail':'Results not all present yet; rerun QA after final output.'})

pd.DataFrame(checks).to_csv(HERE/'qa_checks.csv',index=False)
report={'engine_sha256':hashlib.sha256(source.encode()).hexdigest(),'checks':checks,
        'tested_functions_from_source':str(SOURCE),'synthetic_output_directory':str(QA)}
report['configuration_sha256']=hashlib.sha256((ROOT/'configuration_modeles.py').read_bytes()).hexdigest()
report['diagnostics_sha256']=hashlib.sha256((ROOT/'diagnostics_finalistes.py').read_bytes()).hexdigest()
(HERE/'qa_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
display=pd.DataFrame(checks)
display['detail']=display.detail.str.slice(0,180)
print(display.to_string(index=False))
