# Validation des diagnostics ACP de PlantMV

Vérification du 8 décembre 2026 sur Linux, avec Python 3.12.14, NumPy 2.5.2, pandas 2.3.3, scikit-learn 1.7.2, Streamlit 1.62.0 et Plotly 6.9.0. Les données synthétiques et les tests sont livrés avec le dépôt. L’essai sur le classeur de formation reste distinct des tests automatisés du moteur.

## Résultats du jeu synthétique

Le fichier contient 520 observations. L’ACP est ajustée sur les variables X01 à X06 avec une composante. Les mesures de référence sont fortement corrélées. Le jeu contient aussi des déplacements sur la composante, des ruptures entre mesures, une dérive, une perturbation temporaire, un capteur biaisé, un capteur bloqué, une valeur manquante et plusieurs campagnes. Les scénarios simulés servent à vérifier le calcul et l’interface. [Données](../examples/fixtures/diagnostics_acp.csv) · [Générateur](../examples/generate_pca_diagnostics.py)

| Contrôle | Résultat |
|---|---|
| Apprentissage et calibration | 160 observations d’apprentissage et 96 observations distinctes de calibration. |
| Limites de calibration au 95ᵉ percentile | T² = 1,783432 et SPE = 0,017584, arrondis. |
| Validation indépendante | Sur 96 observations, 4 dépassent le seuil T², 2 le seuil SPE et 6 au moins un seuil. |
| Population examinée | 168 observations demandées, dont 167 évaluables. Parmi elles, 45 restent sous les deux limites ou à égalité, 33 dépassent seulement T², 65 seulement SPE et 24 les deux. |
| Sélection liée | Les 24 lignes du dépassement conjoint conservent leurs identifiants dans l’inspecteur, les courbes de reconstruction et le rapport ZIP. |
| Données sans temps et données larges | Génération et projection d’un jeu à 120 variables sans horodatage. Détection explicite de la variable constante ajoutée pour le test. |

## Vérifications numériques et fonctionnelles

- Les contributions SPE et T² quadratiques se somment aux indicateurs. Les contributions signées à chaque composante se somment à son score. Des groupes comportant des signes opposés conservent leur contribution quadratique moyenne.
- Inverser une direction propre et les scores correspondants conserve la reconstruction, T² et SPE. À rang plein, les résidus d’arrondi ne déclenchent pas de dépassement artificiel. Un écart résoluble reste détectable dans un modèle tronqué.
- Une cible masquée ne participe pas à sa propre estimation. Des configurations avec d’autres mesures manquantes vérifient à la fois une estimation identifiable et un résultat indéterminé.
- Les fenêtres chronologiques gardent ensemble les observations de même instant et entraînent sur le passé. La validation par lot conserve les lots entiers. L’appariement historique respecte les dates, les catégories, les tolérances et les exclusions.
- Les ruptures temporelles, les changements de campagne, les lignes absentes et les valeurs inévaluables interrompent l’analyse des épisodes. Les tests vérifient également que le début d’un événement étiqueté est conservé lorsqu’une mesure manque.
- La classification peut alimenter un groupe PlantMV. Les comparaisons supervisées utilisent les mêmes lignes complètes et les mêmes divisions pour PLS, OLS, PCR et Ridge. Les variantes ACP classique, à référence bornée et dynamique sont comparées sur des observations réservées.
- La sauvegarde et la réouverture du modèle conservent ses paramètres. Le parcours dans le tutoriel vérifie les quatre ensembles, la sélection, la reconstruction et les nombres relus dans l’archive. Un second parcours vérifie la navigation depuis une autre feuille et l’ajout des graphiques affichés au rapport.
- Chromium a servi à vérifier les vues illustrées, la sélection par rectangle dans la carte thermique et le rendu d’un rapport HTML de quatre graphiques avec le réseau désactivé. Les captures du guide proviennent de PlantMV alimenté par des données synthétiques.

## Vérification sur le classeur de formation

L’exercice **ACP des plaquettes de silicium** a été exécuté avec la feuille `Wafer data`, les 184 observations brutes, les variables G1 à G9 et deux composantes. Le maximum de T² vaut **99,1500** à **03 h 10** le 1ᵉʳ janvier 2001. Le maximum de SPE vaut **7,89486** à **12 h 50** le même jour. G6 explique **35,33 %** du SPE de ce relevé. La variance cumulée expliquée vaut **93,66 %**. Ces valeurs dépendent de la référence, de la préparation et du nombre de composantes. [Exercice](EXERCICES_FORMATION.md#acp-des-plaquettes-de-silicium)

## Suite de vérification

`pytest -q` a exécuté **529 tests avec succès**, avec les caches locaux des trois points de contrôle de prévision optionnels configurés. Ruff et le contrôle de format passent. Mypy ne signale aucune erreur dans les 68 modules du moteur. Avec cette combinaison de pandas et de NumPy, des avertissements de dépréciation de l’unité générique des durées peuvent apparaître dans les tests temporels. Les contrôles de durée et de segmentation passent.

Pour reproduire les vérifications depuis un environnement de développement du dépôt, utilisez les commandes suivantes. Les tests de chargement des modèles externes utilisent les caches locaux indiqués dans leurs fichiers de test.

```bash
uv run --extra dev pytest -q
uv run --extra dev ruff check .
uv run --extra dev ruff format --check .
uv run --extra dev mypy
```

## Limites de cette validation

Les observations synthétiques et le classeur testent les calculs et les parcours d’utilisation. Un usage de surveillance en production demande une référence représentative, des seuils évalués sur des conditions indépendantes et une définition opérationnelle des événements recherchés. Les classes, les rangs percentiles et les comparaisons de performance décrivent les données observées. Une attribution physique ou causale demande des éléments supplémentaires.

Les écarts et durées dépendent du temps effectivement mesuré. L’ACP dynamique utilise la cadence choisie et des historiques continus. La variante robuste évaluée borne les valeurs de la référence d’apprentissage autour de la médiane selon l’écart absolu médian. La carte des contributions est paginée. La classification hiérarchique exacte est limitée à 5 000 observations. [Conditions et limites des méthodes](DIAGNOSTICS_ACP.md)
