"""Diagnostics descriptifs et incertitude du biais prédictif, sans calcul d'économies."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime_packages'))
import numpy as np
import pandas as pd
from modeliser import fit,predict
from configuration_modeles import prepare
OUT=ROOT/'resultats';d=prepare()
fits=json.loads((OUT/'modeles_finalistes.json').read_text(encoding='utf-8'))
pred=pd.read_csv(OUT/'predictions_finalistes.csv',parse_dates=['date'])
rows=[];events=[];unc=[];cis=[]
rng=np.random.default_rng(20261005)
for mid,stages in fits.items():
    model=stages['ajustement_jan_sept'];fs=model['features']
    q=pred.loc[pred.model.eq(mid)&pred.stage.eq('ajustement_jan_sept')].copy()
    src=d.loc[q.date]; x=src[fs].to_numpy(); z=(x-x.mean(0))/x.std(0)
    a=np.column_stack([np.ones(len(q)),z])*(src.heures.to_numpy()[:,None]/24)
    e=q.residu.to_numpy();k=np.linalg.matrix_rank(a)
    if model['method']=='ols':
        hat=np.einsum('ij,ji->i',a,np.linalg.pinv(a))
        mse=e@e/(len(e)-k);q['studentise_interne']=e/np.sqrt(mse*(1-hat));q['levier']=hat
        q['cook']=(e*e/(k*mse))*hat/(1-hat)**2
    else:
        q['studentise_interne']=np.nan;q['levier']=np.nan;q['cook']=np.nan
    q['part_SSE_pct']=100*e*e/(e@e);q['signal_3sigma']=np.abs(e-e.mean())>3*e.std(ddof=k if model['method']=='ols' else 0)
    med=np.median(e);mad=np.median(np.abs(e-med));q['signal_MAD']=np.abs(e-med)>3*1.4826*mad
    q['production_pate']=src.production_pate.to_numpy();q['vitesse_papier']=src.vitesse_papier.to_numpy();q['sapin_pct']=src.sapin_pct.to_numpy()
    q['cause']='non confirmée';q['classe']='C/D; B possible selon production, à confirmer'
    q['exclu']=False;rows.extend(q.to_dict('records'))
    # All calendar 7-day blocks are fixed from Jan1; never selected to maximize fit.
    q['bloc']=((q.date-pd.Timestamp('2025-01-01')).dt.days//7)
    for _,g in q.groupby('bloc'):
        events.append({'model':mid,'debut':str(g.date.min().date()),'fin':str(g.date.max().date()),'n':len(g),'y_MWh':g.y.sum(),'predit_MWh':g.prediction.sum(),'residu_MWh':g.residu.sum(),'SSE':(g.residu**2).sum(),'part_SSE_pct':g.part_SSE_pct.sum(),'cook_max':g.cook.max(),'cause':'non confirmée','exclu':False})
    for term,b,se in zip(['intercept_24h']+fs,model['coefficients'],model['details'].get('se_HAC_coefficients_bruts',[])):
        cis.append({'model':mid,'term':term,'coefficient_jan_sept':b,'SE_HAC_lag7':se,'borne_inf_95_asymptotique':b-1.96*se,'borne_sup_95_asymptotique':b+1.96*se,'note':'conditionnel au modèle sélectionné; approximation HAC, pas intervalle de prédiction ni FSU'})
    te=pred.loc[pred.model.eq(mid)&pred.stage.eq('test_oct_dec')].sort_values('date')
    errors=(te.prediction-te.y).to_numpy();n=len(errors);means=[]
    for _ in range(2000):
        starts=rng.integers(0,n,size=int(np.ceil(n/7)));sample=np.concatenate([errors[(s+np.arange(7))%n] for s in starts])[:n]
        means.append(sample.mean())
    unc.append({'model':mid,'n':n,'biais_prediction_MWh_j':errors.mean(),'IC95_biais_blocs7_bas':np.percentile(means,2.5),'IC95_biais_blocs7_haut':np.percentile(means,97.5),'DW_sequence_retenue':np.sum(np.diff(errors)**2)/np.sum(errors**2),'note':'bootstrap circulaire 2000 blocs de7 observations retenues, exploratoire sur test rétrospectif; pas FSU économies'})
pd.DataFrame(rows).sort_values(['model','part_SSE_pct'],ascending=[True,False]).to_csv(OUT/'diagnostics_points_apprentissage.csv',index=False)
pd.DataFrame(events).sort_values(['model','SSE'],ascending=[True,False]).to_csv(OUT/'periodes_erreurs_apprentissage.csv',index=False)
pd.DataFrame(unc).to_csv(OUT/'incertitude_biais_predictif.csv',index=False)
pd.DataFrame(cis).to_csv(OUT/'coefficients_intervalles_HAC.csv',index=False)
pred=pred.sort_values(['model','stage','date'])
pred['cumul_residu_MWh']=pred.groupby(['model','stage']).residu.cumsum()
pred.to_csv(OUT/'cusum_residus_diagnostic.csv',index=False)
(OUT/'LIMITES_INCERTITUDE.txt').write_text('R² centré sur Y mesuré; R² ajusté non publié pour durée variable car intercept énergie non constant. CV ajusté sqrt(SSE/(n-rang))/moyenne uniquement OLS plein rang sur apprentissage.\nHAC lag7 et bootstrap blocs7 exploratoires ne corrigent pas toute incertitude après sélection. Les p-values restent conditionnelles. DW est calculé sur suite des observations retenues (les petits trous du calendrier restent signalés par les masques).\nLe cumul des résidus est un diagnostic de référence, pas des économies. Incertitude fractionnaire des économies non calculée faute de scénario chiffré des économies attendues, de durée du suivi et des hypothèses métrologiques. Une prédiction est possible avec ces hypothèses avant le suivi mesuré. Aucun seuil de25% déclaré atteint.\n',encoding='utf-8')
print('Diagnostics finalistes sauvegardés; aucune nouvelle exclusion.')
