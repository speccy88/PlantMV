"""Spécifications physiques bornées, établies avant les scores des nouveaux essais."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
DEPENDENCIES={
 'doseurs_primaires':{'doseur_p1','doseur_p3'},'doseurs_rejets':{'doseur_r1','doseur_r2'},
 'arret_papier':{'vitesse_papier'},'redemarrage_papier':{'vitesse_papier'},
 'vitesse_x_grammage':{'vitesse_papier','grammage_consigne'},
 'production_x_sapin':{'production_pate','sapin_pct'},
 'production_lag1':{'production_pate'},'production_lag2':{'production_pate'},
 'vitesse_lag1':{'vitesse_papier'},'vitesse_lag2':{'vitesse_papier'}}
def prepare():
    d=pd.read_csv(ROOT/'table_horaire/quotidien_2025_complet_par_variable.csv',parse_dates=['date']).set_index('date')
    d=d.rename(columns={'site_mwh':'Y_MWh','expected_hours':'heures'}).copy()
    assert d.index.is_unique and d.index.is_monotonic_increasing
    d['arret_papier']=np.where(d.vitesse_papier.notna(),(d.vitesse_papier<100).astype(float),np.nan)
    prior=d.vitesse_papier.shift(1)
    d['redemarrage_papier']=np.where(prior.notna()&d.vitesse_papier.notna(),((prior<100)&(d.vitesse_papier>=100)).astype(float),np.nan)
    d['vitesse_x_grammage']=d.vitesse_papier*d.grammage_consigne
    d['production_x_sapin']=d.production_pate*d.sapin_pct/100
    for lag in [1,2]:
        d[f'production_lag{lag}']=d.production_pate.shift(lag)
        d[f'vitesse_lag{lag}']=d.vitesse_papier.shift(lag)
    d['regime']=np.select([d.vitesse_papier.isna(),d.vitesse_papier<100,d.production_pate<100],['vitesse manquante','papier très bas','pâte très basse'],default='production')
    return d
def specifications(data):
    specs=[]
    def add(mid,fs,family='simple',method='ols',param=None,reason=''):
        raw=set().union(*(DEPENDENCIES.get(f,{f}) for f in fs)) if fs else set()
        assert len(raw)<=10 and len(fs)<=10
        specs.append(dict(id=mid,features=fs,family=family,method=method,param=param,
                          raw_variables=len(raw),terms=len(fs),raw_features=sorted(raw),justification=reason))
    core=['production_pate','vitesse_papier']
    simple=core+['doseurs_primaires']
    enriched=core+['doseurs_primaires','doseurs_rejets','sapin_pct','grammage_consigne','temperature_riviere','consistance_copeaux_p1']
    add('temoin_moyenne',[],'temoin',reason='Charge moyenne apprise, ajustée à la durée de chaque jour')
    add('ols_production_pate',['production_pate'],reason='Besoin énergétique lié au débit pâte')
    add('ols_pate_vitesse',core,reason='Charges pâte et papier')
    add('ols_pate_vitesse_doseurs',simple,reason='Configuration et charge alimentée des lignes primaires; risque M&V modéré')
    add('ols_pate_vitesse_sapin',core+['sapin_pct'],reason='Composition du bois demandée')
    add('ols_pate_vitesse_grammage',core+['grammage_consigne'],reason='Consigne de produit exigée')
    add('ols_simple5',simple+['sapin_pct'],reason='Cinq mesures brutes, quatre termes; doseurs primaires = deux mesures')
    add('ols_simple_recette',core+['sapin_pct','grammage_consigne','temperature_riviere'],reason='Bois, produit et condition thermique eau brute')
    add('ols_enrichi6',core+['doseurs_primaires','sapin_pct','grammage_consigne'],family='enrichi',reason='Six mesures brutes; effet recette au-delà du modèle simple')
    add('ols_enrichi8',enriched[:-2],family='enrichi',reason='Ajout du débit doseurs rejets, composition bois et consigne grammage')
    add('ols_enrichi10',enriched,family='enrichi',reason='Dix mesures brutes, huit termes: condition eau brute et consistance copeaux')
    for a in [1,10,100]: add(f'ridge10_a{a}',enriched,'enrichi','ridge',a,'Régulariser les groupes de production corrélés; standardisation apprentissage seul')
    for nc in [2,3,4]: add(f'pls10_c{nc}',enriched,'enrichi','pls',nc,'Composantes latentes pour colinéarité; pas de p-values OLS')
    add('ols_modes',simple+['arret_papier','redemarrage_papier'],'variante',reason='Seuil vitesse papier <100 fixé avant scores, redémarrage sur X veille; événements à confirmer')
    add('ols_interaction_grammage',core+['grammage_consigne','vitesse_x_grammage'],'simple',reason='Cadence × grammage représente un proxy de débit papier sans utiliser Y; trois mesures, quatre termes')
    add('ols_interaction_sapin',core+['sapin_pct','production_x_sapin'],'simple',reason='Effet composition bois proportionnel au débit pâte; trois mesures, quatre termes')
    for lag in [1,2]:
        add(f'ols_vitesse_retard{lag}',['production_pate',f'vitesse_lag{lag}','doseurs_primaires'],'variante',reason='Décalage de production mesurée passée, tampon de stock; aucune valeur future')
        add(f'ols_pate_retard{lag}',[f'production_lag{lag}','vitesse_papier','doseurs_primaires'],'variante',reason='Décalage de production pâte passée, tampon de stock; aucune valeur future')
    add('huber_simple',simple,'variante','huber',reason='Ajustement robuste sans exclusion de lignes')
    add('huber_enrichi10',enriched,'variante','huber',reason='Robustesse sans exclusion et groupe enrichi corrélé')
    add('sensibilite_3sigma',simple,'variante','trim3',reason='Sensibilité statistique apprise sur résidus apprentissage; test intégral conservé')
    return specs
