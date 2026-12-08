# Investigation multivariée avec les diagnostics ACP

Ouvrez **Analyse multivariée → Diagnostics ACP** dans PlantMV. Le parcours illustré et les données fournies sont également accessibles dans **Exercices de formation → Fonctions de PlantMV → Mener une investigation avec les diagnostics ACP**. [Guide utilisateur](PROTOTYPE_WALKTHROUGH.md#mener-une-investigation-avec-les-diagnostics-acp)

| Question | Vue | Résultat et méthode |
|---|---|---|
| L’observation se déplace-t-elle dans les variations représentées par le modèle ou présente-t-elle une erreur de reconstruction ? | Indicateurs T² et SPE | Limites empiriques ou manuelles, régions, rang percentile, calibration et validation. [Méthodes des seuils](METHODES_SEUILS_ACP.md) |
| Quelles mesures expliquent cet écart, et dans quel sens varient-elles ? | Contributions et mesures, Inspecteur d’observations | Mesures physiques, écarts centrés-réduits, contributions additives, classement et Pareto. [Contributions et reconstruction](ACP_CONTRIBUTIONS_RECONSTRUCTION.md) |
| Les autres mesures permettent-elles d’estimer cette variable ? | Reconstruction des mesures | Estimation avec mesure masquée, conditions d’identifiabilité et erreurs de validation. [Méthodes de reconstruction](ACP_CONTRIBUTIONS_RECONSTRUCTION.md) |
| Le plan représente-t-il bien les observations et les variables ? | Projections et validation | Cercle des corrélations, cos², conventions du biplot, spectre et validation. [Méthodes des projections](METHODES_PROJECTION_ACP.md) |
| Qu’est-ce qui distingue deux conditions comparables ? | Groupes et régimes | Profils, voisins historiques, performances, classes et comparaison de modèles sur validation. [Méthodes des régimes](METHODES_GROUPES_REGIMES.md) |
| L’écart est-il isolé ou persistant ? | Épisodes et dérives | Épisodes segmentés, carte des contributions, EWMA, CUSUM, variations de distribution et corrélations retardées. [Méthodes temporelles](EPISODES_ET_DERIVES_ACP.md) |

Les résultats chiffrés sur le jeu synthétique et sur le classeur de formation sont consignés dans le rapport de validation. [Vérifications et limites](VALIDATION_DIAGNOSTICS_ACP.md)

## Rapports et données conservées

**Rapport d’investigation** archive la sélection visible ou toutes les observations visibles. Depuis un autre graphique des diagnostics, **Joindre les graphiques et tableaux à une investigation** reprend également le contenu et les axes de la vue. Cette pièce jointe peut inclure des observations visibles hors de la sélection. Décochez la case des graphiques joints pour conserver uniquement les figures du rapport de sélection.

Pour consigner un épisode, choisissez-le dans **Épisodes et dérives**, utilisez **Sélectionner les observations en dépassement** et enregistrez la sélection avec le même modèle et les mêmes seuils. Les critères et les repères de l’épisode accompagnent ses observations.

Après enregistrement, **Investigations enregistrées** donne accès aux résultats figés dans le projet.

| Fichier dans l’archive ZIP | Contenu |
|---|---|
| `rapport.html` | Graphiques interactifs autonomes, seuils numériques, résultats descriptifs, commentaires et conclusion saisie. |
| `investigation.json` | Version du format, date de sauvegarde UTC, identité de la source et de l’étape, recettes de préparation, coefficients du modèle, définitions et identifiants des ensembles, seuils et observations examinées. |
| `observations.csv` | Identifiant affiché, repère, groupes, validité, scores, T², SPE, rangs dans la calibration et rapports aux limites. |
| `tableaux/vue-*.csv` | Tableaux numériques de la vue jointe, dans leur ordre de présentation et avec les en-têtes affichés. |
| `calibration.csv`, `validation.csv` | Indicateurs par observation et lignes inévaluables dans les ensembles qui servent à fixer et à tester les seuils. |
| `profil.csv` | Contributions quadratiques moyennes à T² et SPE, par variable, sur les observations évaluables. |
| `mesures.csv`, `reconstructions.csv`, `ecarts-centres-reduits.csv` | Mesures à l’étape de préparation choisie, reconstruction ACP classique en unités d’origine et valeurs standardisées. |
| `contributions-t2.csv`, `contributions-spe.csv` | Décomposition additive par observation et par variable. |

La première observation porte le numéro 1 dans les graphiques et les CSV. Les listes de lignes du manifeste JSON commencent à 0. Les observations incomplètes conservent leurs mesures disponibles dans l’archive. Les indicateurs indéterminés restent vides. Le rapport HTML affiche les 100 premières lignes du tableau individuel. Les fichiers CSV conservent toutes les lignes sélectionnées.

Une sauvegarde ajoute un fichier dans `exploration/investigations/` dans le dossier de l’analyse. L’archive se consulte indépendamment du classeur source. Pour poursuivre une analyse interactive avec le même modèle, utilisez aussi **Enregistrer l’analyse ACP dans le projet**. L’action de réouverture vérifie l’identité de la source et l’étape de préparation.

## Références scientifiques

- I. T. Jolliffe et J. Cadima (2016). *Principal component analysis: a review and recent developments*. Définitions des scores et des directions, variance expliquée et limites d’interprétation. [Article](https://doi.org/10.1098/rsta.2015.0202)
- J. F. MacGregor et T. Kourti (1995). *Statistical process control of multivariate processes*. Surveillance dans le sous-espace du modèle et dans l’espace résiduel. [Article](https://doi.org/10.1016/0967-0661(95)00014-L)
- J. E. Jackson et G. S. Mudholkar (1979). *Control Procedures for Residuals Associated With Principal Component Analysis*. Statistique résiduelle de l’ACP. PlantMV calibre les limites décrites ici par quantile empirique ou saisie manuelle. [Article](https://doi.org/10.1080/00401706.1979.10489779)
- K. R. Gabriel (1971). *The biplot graphic display of matrices with application to principal component analysis*. Factorisation et partage de l’échelle entre observations et variables. [Article](https://doi.org/10.1093/biomet/58.3.453)

Pour approfondir le lien entre ACP et régression Ridge, voir Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction*, sections 11.3.2 et 20.1. [Sommaire détaillé et ouvrage](https://probml.github.io/pml-book/book1.html)
