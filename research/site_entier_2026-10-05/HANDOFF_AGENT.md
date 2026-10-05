# Reprise par un agent

## Mandat et décisions acquises

Le mandat initial demandait de lire le dossier `Site_Entier_Mandat_2026-10-05`
et de calculer un modèle énergétique du **site entier**. L'analyse pouvait être
faite en français. Elle devait commencer par l'identité de la cible, l'inventaire,
la reproduction des résultats anciens et les périodes problématiques, puis
comparer au maximum trois finalistes : simple, enrichi et variante justifiée.
La création ou la refonte de l'interface PlantMV était explicitement hors sujet.

Fred a répondu « oui » à la question portant sur le compteur
`dlb.pi.jiw-tot-9000` (« MW INST CONSOMME USINE »), le périmètre du site et
l'inclusion de la turbine. La question combinait aussi la convention des
valeurs quotidiennes DataParc : ce « oui » ne suffit pas à prouver séparément
chaque convention d'agrégation. Les extractions horaires apportent une preuve
plus précise, avec les réserves décrites dans la méthode.

Après une première réponse « année 2025 », Fred a explicitement précisé :
**« 2025 est l'année de référence »**. Ne pas traiter 2025 comme année des
interventions. Les dates effectives des interventions, leur nature et la période
de suivi restent à obtenir avant un calcul d'économies.

Le mandat autorisait une exploration jusqu'à environ dix variables. Cela
n'est pas une dérogation accordée par Hydro-Québec à la limite de cinq variables
mentionnée dans le guide fourni. Les attentes R² > 0,75 / CV(RMSE) quotidien
< 20 %, et l'ambition R² > 0,85 / CV < 10 %, sont des objectifs à vérifier,
pas des résultats à garantir.

## Ce qui est terminé

1. Audit de filiation DataParc → cible historique → caches PI V6 et V16;
   comparaison indépendante aux KPI environnementaux.
2. Inventaire et empreintes de 883 fichiers métier originaux; aucune modification
   des sources constatée après les travaux.
3. Reproduction des ajustements anciens quotidiens et hebdomadaires, ainsi que
   du découpage chronologique quotidien 75/25; analyse des grosses erreurs.
4. Reconstruction indépendante de 2025 à partir des moyennes horaires, avec
   `America/Toronto`, jours de 23/24/25 heures, indicateurs qualité et couverture.
5. Protocole temporel, 27 candidats bornés, comparaison sur dates communes,
   trois finalistes et réajustements annuels séparés.
6. Comparaison hebdomadaire distincte sur semaines complètes lundi–dimanche.
7. Diagnostics de résidus et influence OLS, sensibilité robuste, incertitude
   exploratoire du biais; aucun calcul d'économies ou de FSU.
8. Dix-neuf contrôles du moteur et des exports : tous PASS. Premier rejeu
   complet depuis le ZIP portable : mêmes tableaux et scores aux tolérances
   documentées. Un second rejeu accompagne le transfert dans ce dépôt.
9. Rapport HTML autonome livré dans le paquet privé. Contrôles structurels
   effectués; **contrôle visuel dans un navigateur non effectué**, faute de
   navigateur compatible pendant la génération initiale.

## Conclusion à conserver

Le meilleur simple est `ols_interaction_sapin`, trois mesures brutes, quatre
termes explicatifs : production de pâte, vitesse papier, pourcentage de sapin
et interaction pâte × sapin. Le finaliste enrichi est `ols_enrichi6` (six mesures
brutes, cinq termes); le comparateur robuste est `huber_simple` (quatre mesures
brutes, trois termes). Huber ne supprime aucune observation d'évaluation.

Le meilleur simple gagne sur la validation de sélection mai–septembre. Sur le
test commun d'octobre–décembre, son R² vaut 0,6830 et son CV prédictif 5,4758 %.
Sur sa couverture propre de 90 jours, son R² vaut 0,7877. Ce dernier chiffre
ne remplace pas celui des 89 jours communs. Une date de faible consommation
supplémentaire modifie beaucoup SST, d'où l'écart de R² sans changement notable
de CV. Ne pas chercher à conserver ou enlever cette date pour franchir un seuil.

Les approches enrichies, robustes, à modes et filtrées n'ont pas démontré de
gain sur le meilleur simple avec le protocole retenu. L'agrégation hebdomadaire
ne donne pas une amélioration générale suffisante : les CV de validation de
sélection restent supérieurs à 10 %.

## Correction intervenue pendant l'étude

Les interactions pâte–sapin et vitesse–grammage avaient d'abord été étiquetées
« variante ». Elles utilisent chacune trois mesures brutes et quatre termes;
elles sont donc admissibles dans la famille « simple ≤ 5 » du mandat.
La correction a changé ces deux étiquettes et leur texte explicatif, sans
changer les observations, paramètres, scores ou prédictions de validation.

Cette correction est intervenue **après lecture des premiers scores du test
octobre–décembre**. Le choix final a continué d'utiliser le classement de
validation déjà calculé. Le nouveau test de Huber a été calculé ensuite.
Ce déroulement doit rester visible : la validation est rétrospective, même si
le code n'utilise pas les valeurs du test pour classer les candidats.

`historique_taxonomie/` dans le paquet privé contient les anciens classements,
spécifications, modèles et prédictions. Le test QA de taxonomie prouve la
parité numérique avant/après, sauf les deux étiquettes et leurs explications.
Le seul nom `selection_avant_test.json` ne prouve pas une sélection prospective.

## Ce qu'il ne faut pas conclure

- Les R² élevés des ajustements anciens ne sont pas des scores indépendants.
- Une chute de R² sur une période moins variable ne prouve pas seule du surajustement.
- La précision du réajustement sur toute l'année n'est pas un nouveau test.
- Une correspondance annuelle des compteurs ne résout pas les divergences mensuelles.
- Une valeur horaire marquée « good » ne garantit pas une valeur physique plausible.
- Les p-values OLS sont conditionnelles au modèle déjà sélectionné, et non une
  preuve causale ni une correction pour recherche de modèles.
- Les résidus et le CUSUM de référence ne sont pas des économies d'énergie.
- Le bootstrap de biais ne couvre ni la sélection, ni le réajustement, ni toute
  l'incertitude métrologique; ce n'est pas la FSU.
- Aucune acceptation officielle Hydro-Québec n'a été établie, pour OLS ou PLS.

## Ordre recommandé pour poursuivre

1. Lire les règles racines et ce dossier. Vérifier l'instantané, obtenir le ZIP
   privé et rejouer avant tout nouveau changement scientifique.
2. Examiner les sorties complètes et les masques dans `private/runs/…`;
   confirmer que les 19 QA et les comparaisons de parité passent.
3. Faire préciser le schéma du comptage : énergie achetée, turbine produite,
   exports éventuels, consommations auxiliaires et frontière physique du site.
4. Confirmer l'horodatage de début/fin de fenêtre PI, le `timeType` effectif,
   les unités non résolues et, si disponible, `PercentGood` intrahoraire.
5. Obtenir les interventions et vérifier que les X retenus ne sont pas eux-mêmes
   modifiés par ces interventions. Cette indépendance est particulièrement
   importante pour les doseurs et les variables après raffinage.
6. Expliquer les écarts mensuels au KPI avec une source d'énergie indépendante
   et des périodes alignées. Les cellules KPI sont des valeurs de formules
   externes mises en cache; la colonne d'achat en dollars n'est pas une énergie.
7. Geler la prochaine équation, ses règles qualité et sa couverture avant de
   recevoir une période réellement nouvelle. Documenter les changements de
   production, de procédé et les ajustements non courants.
8. Pour une évaluation de FSU, définir le scénario d'économies attendu, la durée
   de suivi et les incertitudes de mesure. Une estimation prospective peut
   précéder le suivi réel; l'absence de ce scénario bloque ici le calcul utile.
9. Si une intégration PlantMV est demandée plus tard, ouvrir un mandat de
   fonctionnalité distinct suivant ses spécifications; ne pas copier directement
   ces scripts exploratoires dans le cœur de l'application.

## Conservation et accès

Le ZIP n'est ni joint à GitHub ni sauvegardé automatiquement à distance par
ce dossier. Au moment du transfert, il se trouvait à côté du clone, sous
`../Site_Entier_Resultats_2026-10-05.zip`. Le conserver dans un emplacement privé
durable autorisé. Un autre ordinateur devra en obtenir une copie distincte.
Les chemins personnels historiques dans certains rapports privés ne sont pas
des chemins à recréer. Le lanceur restitue l'arborescence relative nécessaire.

Le code du dossier a été ajouté après le commit PlantMV
`e216094919753aa234cf7b8a7beb9c3f1b15ade1`. Les scripts ne dépendent pas du
package `plant_energy_modeler`. Les versions, empreintes, tests et reçus servent
de point de départ fiable sans supposer l'accès à ce chat.
