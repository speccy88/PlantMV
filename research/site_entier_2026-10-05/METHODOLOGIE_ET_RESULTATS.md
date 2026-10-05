# Méthodologie et résultats acquis

Les chiffres ci-dessous sont des résultats statistiques de l'étude arrêtée au
5 octobre 2026. Les séries, bilans énergétiques exacts, coefficients calibrés et
prédictions sont conservés dans le paquet privé. Les chemins cités ci-dessous
sont relatifs à son dossier `essais_site_entier_2026-10-05/`, sauf indication.

## 1. Identité et qualité des sources

La cible historique provient de `DataParc.xlsx`, `Feuil1!BD1/BD2`, tag
`dlb.pi.jiw-tot-9000`, description « MW INST CONSOMME USINE ». Les cellules
BD3:BD368 couvrent 366 dates, du 31 décembre 2024 au 31 décembre 2025.
L'ancien Y est exactement cette puissance multipliée par 24. Ce n'est pas
la somme des raffinages. Une mention « cible raffinage » dans l'ancien rapport
est une erreur de texte du générateur, pas une substitution de la colonne Y.

La reproduction ancienne conserve cette convention pour vérifier les scores;
elle ne l'endosse pas pour une nouvelle référence. Les dates quotidiennes
00 h/01 h et certains regroupements UTC−5 fixes nécessitaient une reconstruction.

Les caches horaires V6 et V16 contiennent exactement la même cible sur les
8 760 heures locales de 2025. Aucun trou, doublon ni marqueur invalid/questionable/
substituted n'a été trouvé pour cette cible en 2025. Les 25 valeurs invalides
repérées les 27–28 octobre 2024 sont hors de la référence retenue.

Le code d'extraction V16 demande des résumés `Average`, `TimeWeighted`, par
intervalle d'une heure UTC. Le `timeType` n'est pas fixé explicitement dans
cette extraction. L'alignement aux bornes indique fortement un horodatage de
début d'intervalle; cette interprétation n'a pas été reconfirmée auprès du
serveur. Aucun appel PI n'a été fait pendant l'étude. Le pourcentage de données
valides à l'intérieur de chaque heure n'est pas archivé (`PercentGood` absent).

La somme reconstruite présente un écart annuel d'environ **+0,1423 %** par
rapport au KPI environnemental, mais les écarts mensuels atteignent **+4,018 %**
en février et **−2,010 %** en mars. Un bon accord annuel ne valide donc pas
l'alignement mensuel. Le KPI utilise des formules externes dont seules les
valeurs en cache sont disponibles. Sa colonne P relative à l'électricité
achetée est une valeur monétaire, pas des MWh.

La nouvelle table exige, pour Y et chaque X, toutes les heures valides attendues
du jour. Elle expose séparément les valeurs partielles et les masques. Aucune
valeur manquante n'est transformée en zéro, interpolée ou remplie automatiquement.
Les journées de changement d'heure sont calculées avec `America/Toronto` :
23 heures le 9 mars 2025 et 25 heures le 2 novembre 2025.

| Variable ou groupe | Jours complets en 2025 | Conséquence |
|---|---:|---|
| Énergie cible | 365 | Couverture annuelle complète du compteur |
| Production de pâte | 365 | Disponible pour le modèle simple |
| Vitesse papier | 363 | Deux jours hors couverture propre |
| Somme doseurs primaires P1 + P3 | 362 | Deux mesures brutes pour un terme |
| Somme de tous les doseurs | 358 | Couverture réduite |
| Pourcentage de sapin | 357 | Limite du modèle d'interaction annuel |
| Température rivière | 365 | Candidate disponible |
| Température extérieure | 0 | Seulement 58 heures, pas de jour complet |

L'état de casse MP5 et trois variables de tonnage après raffinage ne sont pas
disponibles en valeurs horaires numériques utilisables en 2025. Les valeurs
quotidiennes historiques n'ont pas été répétées artificiellement 24 fois.

Deux valeurs de recette fibres longues du 20 octobre 2025, à 11 h et 12 h,
sont de l'ordre de 10^16 malgré un drapeau qualité favorable. Une variante de
table masque uniquement ce X pour les jours concernés. Elle n'est pas utilisée
dans les finalistes. Les petites valeurs négatives du kraft n'ont pas été
remplacées arbitrairement par zéro; un signal de recette à 101 % le 14 avril
n'a pas justifié une exclusion automatique du modèle final.

Les unités physiques restent partiellement à confirmer : production de pâte
`ta/j` d'après le catalogue, vitesse dans l'unité native non retrouvée, plusieurs
doseurs/consignes dont la définition exacte doit être validée au procédé.

## 2. Reproduction des modèles anciens

| Modèle ancien | R² d'ajustement | CV(RMSE) d'ajustement, n−k | Évaluation séparée |
|---|---:|---:|---|
| Quotidien, casse + vitesse + tonnage post-FL | 0,933827 | 8,481956 % | R² 0,537678; CV prédictif 8,096082 % sur la fin 25 % |
| Hebdomadaire, vitesse + tonnage post-raffinage total | 0,959286 | 5,37105 % | Pas de test hebdomadaire indépendant dans l'ancien résultat |

Le CV prédictif du modèle quotidien ajusté sur toutes ses données vaut 8,43548 %;
il diffère du CV d'ajustement parce que le dénominateur est n au lieu de n−k.
L'ancien hebdomadaire contient 52 groupes : un premier groupe de six jours,
puis 51 groupes de sept jours; les 29–31 décembre sont omis.

Les variables anciennes avaient déjà été sélectionnées en explorant l'historique
avant le test 75/25. Ce test n'est donc pas une validation prospective intacte.
La variabilité de Y sur la fin de période est fortement plus faible, alors que
l'erreur absolue change peu. Cela explique une partie importante de la baisse
de R²; elle ne démontre pas à elle seule un surajustement.

Dans les 274 premières observations de l'ancien quotidien, les périodes
24–30 mars, 31 mars–6 avril et 19–25 mai représentent respectivement environ
6,996 %, 6,535 % et 5,639 % de SSE. Les dates de résidus individuels importants
incluent le 30 janvier, le 28 mars et le 21 août. Aucune cause opérationnelle
n'est confirmée et aucune de ces observations n'a été exclue pour cette raison.
Le paquet contient les erreurs, leviers, distances de Cook et fenêtres exactes.

## 3. Protocole des nouveaux essais

Le protocole a été fixé avant le calcul des nouveaux scores, mais après des
travaux anciens ayant déjà exploré 2025. Il est expressément **rétrospectif**.

| Étape | Apprentissage | Évaluation |
|---|---|---|
| Validation 1 | 1 janvier–30 avril 2025 | 1 mai–30 juin 2025 |
| Validation 2 | 1 janvier–30 juin 2025 | 1 juillet–30 septembre 2025 |
| Test final | 1 janvier–30 septembre 2025 | 1 octobre–31 décembre 2025 |
| Réajustement de référence | Toute l'année 2025 admissible | Aucune nouvelle période indépendante |

Les 27 candidats incluent : moyenne d'apprentissage; OLS avec 1 à 5 mesures
brutes; OLS enrichis de 6, 8 et 10 mesures; Ridge α = 1/10/100; PLS à 2/3/4
composantes; Huber; modes avec seuil de vitesse 100 et indicateur de démarrage;
interactions sapin ou grammage; retards de X de 1 et 2 jours; et sensibilité à
un filtre de résidu ±3 écarts-types appris uniquement sur l'apprentissage.
Il n'y a ni futur Y ni moyenne centrée dans les retards.

Le classement utilise la RMSE cumulée des deux validations sur les
**146 mêmes jours** admissibles aux candidats comparés. Les scores de couverture
propre sont conservés à côté. Le modèle le mieux classé de chaque famille
fournit un finaliste; le test final ne sert pas au classement. La correction
ultérieure des deux étiquettes d'interaction est explicitée dans le handoff.

Le filtre de résidus ne retire jamais un grand résidu de validation ou de test.
Il s'agit d'un essai de sensibilité, pas d'une explication physique d'anomalies.
Les filtres qualité et de calendrier sont indépendants des résidus.

### Équation et métriques

Pour un jour j de durée h_j, les X sont des moyennes horaires complètes :

```text
E_j [MWh] = (h_j / 24) × (b0 + Σ beta_i × X_ij)

Interaction pâte–sapin = production_pate × sapin_pct / 100
Doseurs primaires = doseur_p1 + doseur_p3

SSE = Σ(observé − prédit)²
SST = Σ(observé − moyenne(observé évalué))²
R² = 1 − SSE / SST
RMSE prédictive = sqrt(SSE / n)
CV(RMSE) prédictif [%] = 100 × RMSE prédictive / moyenne(observé)
Biais publié du moteur nouveau = moyenne(prédit − observé)
```

L'apprentissage OLS minimise les résidus en MWh sur la matrice standardisée
et multipliée par h/24. Le rang réel de la matrice définit k, intercept inclus.
Le CV d'ajustement avec n−k est publié seulement pour un OLS de plein rang
en apprentissage; aucune soustraction de k en évaluation. Le R² ajusté classique
n'est pas publié lorsque la durée varie, car il n'y a plus d'intercept constant
en énergie. Le R² est indéfini si SST = 0; le CV est indéfini si moyenne(Y) ≤ 0.

Les t et p conditionnels OLS ainsi que la covariance HAC à sept retards sont
documentés; la transformation de covariance vers les coefficients dans les
unités brutes est vérifiée. On ne fabrique pas de p-values, Cook, studentisation
ou degrés de liberté OLS pour Huber, Ridge ou PLS. Le biais de l'audit ancien
utilise le signe inverse (observé − prédit); vérifier la colonne avant comparaison.

## 4. Trois finalistes quotidiens

| Identifiant | Famille | Mesures brutes | Termes explicatifs | k nominal, intercept inclus |
|---|---|---:|---:|---:|
| `ols_interaction_sapin` | Simple | 3 | 4 | 5 |
| `ols_enrichi6` | Enrichi | 6 | 5 | 6 |
| `huber_simple` | Variante robuste | 4 | 3 | 4, pas des degrés de liberté OLS |

Le modèle enrichi emploie production, vitesse, les deux doseurs primaires
additionnés, sapin et grammage. Huber emploie production, vitesse et somme des
doseurs primaires. Compter les capteurs bruts séparément des termes ou composantes.

### Validation de sélection mai–septembre, mêmes 146 jours

| Candidat | R² | CV(RMSE) prédictif |
|---|---:|---:|
| Interaction pâte–sapin | 0,932090 | 10,757081 % |
| OLS simple additif, ancien gagnant de famille avant reclassement | 0,925129 | 11,294934 % |
| Huber simple | 0,913771 | 12,121431 % |
| OLS enrichi6 | 0,903682 | 12,81094 % |

Le simple avec interaction est meilleur que le meilleur enrichi et le comparateur
robuste. L'objectif ambitieux de CV < 10 % n'est pas atteint sur cette validation.

### Test octobre–décembre, mêmes 89 jours et 2 137 heures

| Finaliste | R² commun | CV(RMSE) prédictif commun | Jours en couverture propre | R² propre | CV propre |
|---|---:|---:|---:|---:|---:|
| Interaction pâte–sapin | **0,683005** | **5,475793 %** | 90 | 0,787690 | 5,485159 % |
| OLS enrichi6 | 0,430144 | 7,341813 % | 89 | 0,430144 | 7,341813 % |
| Huber simple | 0,293931 | 8,172304 % | 91 | 0,528038 | 8,168790 % |

Le 12 novembre, de faible consommation, appartient à la couverture propre de
l'interaction mais pas à la comparaison commune, à cause d'un X absent du modèle
enrichi. Il augmente fortement SST avec une petite erreur de prédiction, ce qui
explique la hausse de R² propre. Publier les deux couvertures et les dénominateurs.

Le réajustement annuel de l'interaction conserve 357 jours : R² ≈ 0,895234 et
CV prédictif d'ajustement ≈ 10,50407 %. L'équation annuelle est différente de
l'équation janvier–septembre évaluée au test; les deux jeux de coefficients
figurent dans `resultats/modeles_finalistes.json`. Ne pas substituer l'équation
annuelle dans la reproduction des prédictions du test.

## 5. Comparaison hebdomadaire séparée

La comparaison nouvelle utilise des semaines non chevauchantes lundi–dimanche
de sept jours, des X pondérés par le nombre d'heures et l'énergie des jours
couverts. Les semaines incomplètes et celles traversant une frontière
apprentissage/évaluation sont exclues de la comparaison correspondante. Les
semaines de changement d'heure ont 167 ou 169 heures. L'énergie des jours hors
comparaison reste mesurée et n'est jamais convertie en zéro.

Deux spécifications fixes : production + vitesse; puis les mêmes X avec la
somme des doseurs primaires (trois termes, quatre mesures brutes).

| Période commune | Deux X : R² / CV prédictif | Trois termes : R² / CV prédictif |
|---|---|---|
| Validation mai–septembre, 19 semaines | 0,8332 / 13,509 % | 0,8805 / 11,437 % |
| Test final, 11 semaines, 77 jours | 0,392690 / 4,385186 % | −0,13499 / 5,995 % |

Le test propre à deux X contient 12 semaines (84 jours), R² 0,408803 et CV
4,210421 %. Le test commun couvre 1 849 heures et exclut 15 jours : huit jours
aux bornes et une semaine de sept jours pour qualité/couverture. Les énergies
correspondantes sont tracées dans les masques privés.

Le faible CV au test ne justifie pas de choisir l'hebdomadaire après coup :
la sélection mai–septembre est moins favorable et le nombre de semaines faible.

## 6. Diagnostics et incertitude

Les points influents et fenêtres d'erreur des finalistes sont calculés sur
l'apprentissage. Cook, levier et résidus studentisés sont limités aux OLS;
Huber conserve les diagnostics de résidus sans leur attribuer ces quantités.
Les signaux ±3 sigma et MAD ne constituent pas des motifs d'exclusion validés.
L'interprétation exacte du passage « 3 sigma » du guide reste documentée comme
ambiguë, sans l'utiliser pour supprimer automatiquement les périodes difficiles.

Durbin–Watson est descriptif sur la séquence retenue, qui peut contenir des
lacunes. Les bandes de biais prédictif utilisent un bootstrap circulaire de
blocs de sept observations retenues, 2 000 répétitions, graine 20261005.
Sept observations ne garantissent pas sept jours calendaires contigus.
Cette estimation ne réajuste pas le modèle et n'intègre pas l'incertitude de
sélection. Le CUSUM cumule des résidus de référence à titre diagnostique.

La FSU n'est pas calculée : scénario d'économies attendu, durée et métrologie
ne sont pas définis. Les pages 27, 28, 43, 44 et 45 du guide fourni ont été
examinées; le PDF et les notes de lecture restent dans le paquet privé. Ce
dossier rapporte cette lecture datée, sans prétendre vérifier une édition
ultérieure ni statuer sur l'acceptation officielle de PLS.

## 7. Niveau de preuve

Les 19 tests vérifient les formules, les journées 23/24/25 h, le rang OLS, les
masques, les fenêtres, l'absence de fuite du test, le filtre appris uniquement
sur train, les transformations Ridge/PLS/HAC, les équations exportées, la sélection
par validation, les couvertures, la correction de taxonomie et les limites Huber.

Le premier harnais QA a échoué sur un nom OLS non importé; une première assertion
de taxonomie était trop stricte sur le texte explicatif. Ces échecs de harnais
et leurs rapports sont conservés dans le paquet, séparément des 19 PASS finaux.
Les avertissements de matrice singulière sur données synthétiques sont attendus.

Une réussite QA valide le comportement testé et la fidélité des exports. Elle
ne résout pas les incertitudes de compteur, d'indépendance des X, de données
futures ou de conformité officielle. Les traces du transfert dans Git sont
documentées dans `evidence/README.md`.
