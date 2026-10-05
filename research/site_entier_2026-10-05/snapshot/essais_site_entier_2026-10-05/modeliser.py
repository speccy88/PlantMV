"""Recherche bornée du compteur global. Aucun ancien code importé ou modifié.

E_j = (heures_j/24) * (b0 + somme bi Xi).
OLS minimise les erreurs d'énergie réelle; intercept exprimé par jour de 24 h.
Sélection exclusivement sur validation chronologique mai-septembre.
"""
from pathlib import Path
import sys, json, hashlib, warnings, importlib.metadata
ROOT=Path(__file__).resolve().parent
if (ROOT/'runtime_packages').exists(): sys.path.insert(0,str(ROOT/'runtime_packages'))
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.cross_decomposition import PLSRegression
OUT=ROOT/'resultats'
OUT.mkdir(exist_ok=True)

def metrics(y,p,k=None,ols=False):
    y=np.asarray(y,float); p=np.asarray(p,float); e=y-p; n=len(y)
    sse=float(e@e); sst=float(((y-y.mean())**2).sum()); mean=float(y.mean())
    rankok=k is not None and n>k
    return dict(n=n,r2=1-sse/sst if sst>1e-10 else None,
       r2_ajuste=(1-(sse/(n-k))/(sst/(n-1))) if ols and rankok and sst>1e-10 else None,
       rmse=float(np.sqrt(sse/n)),cvrmse_pct=float(100*np.sqrt(sse/n)/mean) if mean>0 else None,
       cvrmse_ajustement_pct=float(100*np.sqrt(sse/(n-k))/mean) if ols and rankok and mean>0 else None,
       biais_predit_moins_mesure=float(-e.mean()),moyenne_y=mean,ecart_type_y=float(y.std(ddof=1)) if n>1 else None,
       energie_MWh=float(y.sum()),sse=sse,durbin_watson=float(np.diff(e)@np.diff(e)/sse) if sse>0 else None)

def fit(train,features,method='ols',param=None):
    x=train[features].to_numpy(float) if features else np.zeros((len(train),0))
    y=train.Y_MWh.to_numpy(float); d=train.heures.to_numpy(float)/24
    center=x.mean(0); scale=x.std(0); scale[scale<1e-12]=1
    z=(x-center)/scale; design=np.column_stack([d,z*d[:,None]])
    keep=np.ones(len(y),bool); details={}
    if method in ['ols','trim3']:
        b=np.linalg.lstsq(design,y,rcond=None)[0]
        if method=='trim3':
            residual=y-design@b; threshold=3*residual.std(ddof=design.shape[1])
            keep=np.abs(residual-residual.mean())<=threshold
            b=np.linalg.lstsq(design[keep],y[keep],rcond=None)[0]
            details={'threshold_MWh':threshold,'excluded_dates':train.index[~keep].strftime('%Y-%m-%d').tolist(),
                     'excluded_MWh':float(y[~keep].sum()),'excluded_hours':float(train.heures.to_numpy()[~keep].sum())}
        model=OLS(y[keep],design[keep]).fit()
        hac=model.get_robustcov_results(cov_type='HAC',maxlags=7)
        transform=np.eye(len(features)+1)
        transform[0,1:]=-center/scale
        transform[1:,1:]=np.diag(1/scale)
        covraw=transform@hac.cov_params()@transform.T
        details.update({'p_values_conditionnelles_standardisees':model.pvalues.tolist(),'t_conditionnels_standardises':model.tvalues.tolist(),
                        'se_HAC_coefficients_bruts':np.sqrt(np.maximum(np.diag(covraw),0)).tolist(),
                        'se_HAC_standardise':hac.bse.tolist(),'rank':int(np.linalg.matrix_rank(design[keep])),
                        'condition_number_standardise':float(np.linalg.cond(design[keep]))})
    elif method=='ridge':
        model=Ridge(alpha=param).fit(z,y/d,sample_weight=d*d)
        b=np.r_[model.intercept_,model.coef_]
    elif method=='huber':
        model=HuberRegressor(epsilon=1.35,alpha=0,max_iter=2000,tol=1e-7).fit(z,y/d,sample_weight=d*d)
        b=np.r_[model.intercept_,model.coef_]
        details={'n_iter':int(model.n_iter_),'downweighted_count':int(model.outliers_.sum())}
    elif method=='pls':
        model=PLSRegression(n_components=param,scale=False).fit(z,y/d)
        # Recover exact linear equation by predicting zero and the basis vectors.
        b0=float(model.predict(np.zeros((1,len(features)))).ravel()[0])
        slopes=model.predict(np.eye(len(features))).ravel()-b0
        b=np.r_[b0,slopes]
    else: raise ValueError(method)
    coefficients=np.r_[b[0]-np.sum(b[1:]*center/scale),b[1:]/scale]
    rank=int(np.linalg.matrix_rank(design[keep]))
    return dict(coefficients=coefficients.tolist(),features=features,method=method,param=param,
                n_fit=int(keep.sum()),k=rank if method in ['ols','trim3'] else len(b),
                nominal_coefficients=len(b),full_rank=rank==len(b),details=details)

def predict(model,frame):
    x=frame[model['features']].to_numpy(float) if model['features'] else np.zeros((len(frame),0))
    return (frame.heures.to_numpy(float)/24)*(np.column_stack([np.ones(len(frame)),x])@np.array(model['coefficients']))

def mask(frame,features,start,end):
    finite=np.isfinite(frame[['Y_MWh','heures']+features].to_numpy(float)).all(axis=1)
    return (frame.index>=start)&(frame.index<=end)&finite&(frame.heures>0)

def run(data, specs, prefix=''):
    cfg=json.loads((ROOT/'protocole_fige.json').read_text(encoding='utf-8'))
    rows=[]; predictions=[]; models={}; failures=[]; exclusions=[]
    for spec in specs:
        mid=spec['id']; fs=spec['features']; models[mid]={}
        try:
            for fi,f in enumerate(cfg['folds']):
                tr=data.loc[mask(data,fs,f['train_start'],f['train_end'])]
                va=data.loc[mask(data,fs,f['valid_start'],f['valid_end'])]
                if len(tr)<max(25,len(fs)*5) or len(va)<10: raise ValueError(f'insufficient coverage {len(tr)}/{len(va)}')
                model=fit(tr,fs,spec['method'],spec.get('param')); models[mid][str(fi)]=model
                p=predict(model,va)
                for day,yhat in zip(va.index,p):
                    predictions.append({'model':mid,'fold':fi,'date':str(day.date()),'y':float(va.loc[day,'Y_MWh']),'prediction':float(yhat),'heures':float(va.loc[day,'heures'])})
                for date in model['details'].get('excluded_dates',[]): exclusions.append({'model':mid,'etape':f'validation_fold_{fi}','date':date,'motif':'sensibilité ±3 écarts-types résiduels appris; cause non confirmée'})
            pp=pd.DataFrame([r for r in predictions if r['model']==mid])
            row={**spec,**metrics(pp.y,pp.prediction), 'heures_couvertes':float(pp.heures.sum())}
            rows.append(row)
        except Exception as exc:
            failures.append({'model':mid,'error':str(exc)})
    pred=pd.DataFrame(predictions)
    # Common validation days across successful candidates only; native coverage also published.
    successful=[r['id'] for r in rows]
    sets=[set(pred.loc[pred.model.eq(mid),'date']) for mid in successful]
    common=set.intersection(*sets) if sets else set()
    for row in rows:
        pp=pred.loc[pred.model.eq(row['id']) & pred.date.isin(common)]
        mm=metrics(pp.y,pp.prediction)
        row.update({f'commun_{k}':v for k,v in mm.items()})
        row['features']=' / '.join(row['features'])
    ranking=pd.DataFrame(rows).sort_values(['commun_rmse','raw_variables','terms'])
    ranking.to_csv(OUT/f'{prefix}classement_essais.csv',index=False)
    pred.to_csv(OUT/f'{prefix}predictions_validation_tous_essais.csv',index=False)
    (OUT/f'{prefix}echecs_essais.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(exclusions,columns=['model','etape','date','motif']).to_csv(OUT/f'{prefix}exclusions_essais.csv',index=False)
    return ranking, models

def finish(data,specs,ranking):
    byid={s['id']:s for s in specs}; selected=[]
    for family in ['simple','enrichi','variante']:
        pool=ranking.loc[ranking.family.eq(family)]
        if len(pool): selected.append(str(pool.iloc[0]['id']))
    (OUT/'selection_avant_test.json').write_text(json.dumps({'selected':selected,'basis':'RMSE commune validation mai-septembre exclusivement'},indent=2),encoding='utf-8')
    rows=[];preds=[];coefs=[];fits={};maskrows=[]; regimes=[];exclusions=[]
    for mid in selected:
        s=byid[mid];fs=s['features']; fits[mid]={}
        for stage,end,evstart,evend in [('ajustement_jan_sept','2025-09-30','2025-01-01','2025-09-30'),('test_oct_dec','2025-09-30','2025-10-01','2025-12-31'),('reajuste_2025','2025-12-31','2025-01-01','2025-12-31')]:
            tr=data.loc[mask(data,fs,'2025-01-01',end)]; ev=data.loc[mask(data,fs,evstart,evend)]
            model=fit(tr,fs,s['method'],s.get('param'));p=predict(model,ev);fits[mid][stage]=model
            # full valid training domain is scored even for statistical-sensitivity candidates.
            mm=metrics(ev.Y_MWh,p,k=model['k'],ols=s['method']=='ols' and model['full_rank'] and stage!='test_oct_dec')
            if ev.heures.nunique()>1:
                mm['r2_ajuste']=None  # no constant energy intercept with 23/25 h durations
            expected=data.loc[(data.index>=evstart)&(data.index<=evend)]
            rows.append({'model':mid,'family':s['family'],'stage':stage,'method':s['method'],'variables_brutes':s['raw_variables'],'termes':s['terms'],'coefficients_k':model['k'],'composantes':s.get('param') if s['method']=='pls' else None,**mm,'heures':float(ev.heures.sum()),'n_exclus_qualite':len(expected)-len(ev),'MWh_exclus_qualite':float(expected.Y_MWh.sum()-ev.Y_MWh.sum()),'n_exclus_apprentissage':len(tr)-model['n_fit'],'MWh_exclus_apprentissage':model['details'].get('excluded_MWh',0),'heures_exclues_apprentissage':model['details'].get('excluded_hours',0)})
            for day,yhat in zip(ev.index,p):
                preds.append({'model':mid,'stage':stage,'date':str(day.date()),'y':float(ev.loc[day,'Y_MWh']),'prediction':float(yhat),'residu':float(ev.loc[day,'Y_MWh']-yhat),'heures':float(ev.loc[day,'heures']),'regime':str(ev.loc[day,'regime'])})
            for term,b in zip(['intercept_24h']+fs,model['coefficients']): coefs.append({'model':mid,'stage':stage,'term':term,'coefficient':b})
            for date in model['details'].get('excluded_dates',[]): exclusions.append({'model':mid,'stage':stage,'date':date,'motif':'sensibilité statistique; cause non confirmée','Y_MWh':float(data.loc[date,'Y_MWh']),'heures':float(data.loc[date,'heures'])})
            for day in expected.index: maskrows.append({'model':mid,'stage':stage,'date':str(day.date()),'eligible':day in ev.index,'reason':'' if day in ev.index else 'donnée Y ou X incomplète; aucune règle fondée sur résidu de test'})
            for regime in ev.regime.unique():
                ii=ev.regime.eq(regime).to_numpy()
                if ii.sum()>1: regimes.append({'model':mid,'stage':stage,'regime':regime,**metrics(ev.Y_MWh.to_numpy()[ii],p[ii])})
    pd.DataFrame(rows).to_csv(OUT/'finalistes_metrics.csv',index=False)
    pp=pd.DataFrame(preds);pp.to_csv(OUT/'predictions_finalistes.csv',index=False)
    commonrows=[]
    for stage in pp.stage.unique():
        qq=pp.loc[pp.stage.eq(stage)]
        shared=set.intersection(*(set(qq.loc[qq.model.eq(mid),'date']) for mid in selected))
        for mid in selected:
            q=qq.loc[qq.model.eq(mid)&qq.date.isin(shared)]
            commonrows.append({'model':mid,'stage':stage,**metrics(q.y,q.prediction),
                               'heures':float(q.heures.sum()),'couverture_jours_pct':100*len(q)/{'ajustement_jan_sept':273,'test_oct_dec':92,'reajuste_2025':365}[stage]})
    pd.DataFrame(commonrows).to_csv(OUT/'finalistes_comparaison_commune.csv',index=False)
    pd.DataFrame(coefs).to_csv(OUT/'coefficients_finalistes.csv',index=False)
    pd.DataFrame(maskrows).to_csv(OUT/'masques_finalistes.csv',index=False)
    pd.DataFrame(regimes).to_csv(OUT/'performance_par_regime.csv',index=False)
    pd.DataFrame(exclusions,columns=['model','stage','date','motif','Y_MWh','heures']).to_csv(OUT/'exclusions_finalistes.csv',index=False)
    (OUT/'modeles_finalistes.json').write_text(json.dumps(fits,ensure_ascii=False,indent=2),encoding='utf-8')
    return selected,pp

def plots(pp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    colors=['#155e75','#b45309','#6d28d9']
    fig,axs=plt.subplots(2,1,figsize=(12,8),layout='constrained')
    test=pp.loc[pp.stage.eq('test_oct_dec')]
    shared=set.intersection(*(set(test.loc[test.model.eq(mid),'date']) for mid in test.model.unique()))
    test=test.loc[test.date.isin(shared)]
    for i,mid in enumerate(test.model.unique()):
        d=test.loc[test.model.eq(mid)].sort_values('date')
        if i==0: axs[0].plot(pd.to_datetime(d.date),d.y,color='#111827',label='Mesuré',linewidth=1.8)
        axs[0].plot(pd.to_datetime(d.date),d.prediction,color=colors[i],label=mid,linewidth=1.1,linestyle=['--',':','-.'][i])
        axs[1].scatter(d.y,d.prediction,color=colors[i],label=mid,s=16,alpha=.6,marker=['o','s','^'][i])
    axs[0].set(title='Validation finale rétrospective — octobre à décembre 2025',ylabel='Énergie (MWh/j)')
    lo=min(test.y.min(),test.prediction.min());hi=max(test.y.max(),test.prediction.max())
    axs[1].plot([lo,hi],[lo,hi],color='#444',linewidth=1)
    axs[1].set(xlabel='Énergie mesurée (MWh/j)',ylabel='Énergie prédite (MWh/j)',title='Observé–prédit, mêmes jours de validation')
    for ax in axs: ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'validation_finale.png',dpi=160);plt.close(fig)

def main():
    # Schema adapter and predeclared candidate list are populated after source inventory.
    from configuration_modeles import prepare, specifications
    data=prepare();data.to_csv(OUT/'table_analytique.csv',index_label='date')
    specs=specifications(data)
    (OUT/'specifications_avant_scores.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2),encoding='utf-8')
    ranking,_=run(data,specs)
    selected,pp=finish(data,specs,ranking);plots(pp)
    print(ranking[['id','commun_r2','commun_cvrmse_pct','commun_rmse','n']].head(8).to_string(index=False))
    print(pd.read_csv(OUT/'finalistes_metrics.csv').loc[lambda d:d.stage.eq('test_oct_dec'),['model','r2','cvrmse_pct','n']].to_string(index=False))
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','statsmodels','scikit-learn','matplotlib','openpyxl','tzdata']}
    (OUT/'versions_execution.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
if __name__=='__main__': main()
