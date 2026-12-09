# Calibration et évaluation des indicateurs ACP

## Définir les ensembles d’observations

Dans **Diagnostics ACP**, choisissez les mesures et les **Observations d’apprentissage**. Ouvrez **Ensembles de calibration, de validation et d’analyse**.

| Ensemble | Rôle |
|---|---|
| Apprentissage | Estimer les moyennes, écarts-types, directions et variances des composantes. |
| Calibration | Déterminer les deux seuils à partir de la distribution des indicateurs du modèle ajusté. |
| Validation indépendante | Évaluer les seuils sur des observations tenues à l’écart de l’apprentissage et de la calibration. |
| Ensemble à analyser | Choisir la population sur laquelle investiguer. Elle peut inclure des membres des autres ensembles. |

Choisissez un groupe PlantMV, la sélection graphique ou les observations incluses. Pour définir une période ou plusieurs valeurs d’une colonne, utilisez **Définir un ensemble par période ou catégorie**, puis **Ajouter aux choix d’ensembles**. Les minutes de début et de fin sont incluses, y compris leurs observations horodatées à la seconde. Cliquez sur **Ajuster le modèle ACP** pour figer les identifiants de chaque ensemble. Masquer des observations ou modifier ensuite un groupe conserve la référence du modèle.

Le réglage exploratoire initial calibre les seuils sur l’apprentissage. Dans ce cas, les taux mesurés sur la référence décrivent l’ajustement. L’évaluation sur de nouvelles observations exige un ensemble indépendant. Pour une série temporelle, utilisez des périodes successives. Pour des campagnes, affectez chaque campagne complète à un ensemble si votre objectif est d’évaluer le transfert à une nouvelle campagne. Des observations temporellement proches peuvent rester dépendantes malgré la séparation des lignes.

## Interpréter les deux distances

Pour les mesures $x$ d’une observation complète, $z=(x-\mu)/s$ utilise le centrage et les écarts-types d’échantillon de l’apprentissage. Les colonnes orthonormales de $P$ sont les directions retenues. Les scores $t=P^Tz$ donnent la position dans cet espace. Les valeurs propres $\lambda_a$ sont les variances des scores dans l’apprentissage.

- Le T² de Hotelling vaut $\sum_a t_a^2/\lambda_a$. Son augmentation signale un éloignement du centre de la référence le long des variations représentées.
- Le SPE vaut $\|z-Pt\|^2$. Son augmentation signale que le modèle reconstruit moins bien les relations entre les mesures.
- Un changement de régime, un défaut de mesure ou une référence peu représentative peuvent produire un dépassement. Une investigation physique et les données d’exploitation permettent d’examiner ces hypothèses.

## Lire et modifier les seuils

Dans **Indicateurs T² et SPE**, choisissez un des six percentiles proposés, un percentile personnalisé ou **Seuil numérique manuel**. Cliquez sur **Appliquer les seuils**. Les valeurs actives figurent dans le tableau, avec les effectifs évaluables et les dépassements observés.

PlantMV utilise le quantile empirique interpolé linéairement des valeurs de calibration. Pour $n$ valeurs triées et une fraction $q$, l’interpolation s’effectue entre les positions entières encadrant $(n-1)q$, en numérotant depuis zéro. Une observation dépasse un seuil si son indicateur est strictement supérieur à cette valeur. Les égalités peuvent donc modifier le taux observé. L’avertissement sur l’effectif apparaît si $n(1-q)<5$, une indication de faible résolution dans la queue de la distribution. Le seuil s’applique individuellement à chaque indicateur. Le taux de dépassement de l’un ou l’autre doit être évalué directement.

La courbe cumulative donne $100\,\#\{i:I_i\le I_{\rm examiné}\}/n$. Ce rang tient compte des égalités et ne fournit aucune probabilité de défaillance. Les observations incomplètes sur les mesures du modèle sont comptabilisées comme non évaluables.

Dans le diagramme **Régions du diagramme T²–SPE**, la ligne verticale correspond au seuil de T², la ligne horizontale au seuil de SPE. Choisissez une région puis **Sélectionner les observations de cette région** pour reprendre ses observations visibles dans **Sélection et groupes** ou l’inspecteur. Le tableau des régions décrit les points visibles. Le tableau de synthèse des dépassements décrit tout l’ensemble à analyser.

- La division par chaque seuil donne un repère commun à 1. Ce réglage est disponible lorsque les deux seuils sont strictement positifs.
- L’affichage logarithmique utilise $\log_{10}(1+v)$, y compris au point zéro. Les infobulles indiquent les valeurs originales.
- L’histogramme et la distribution cumulative sont accessibles sous **Distribution de référence et rang d’une observation**. Les observations sélectionnées sur le diagramme peuvent y être examinées individuellement.

![Diagramme des régions et seuils de comparaison dans PlantMV](images/acp-regions-seuils.png)

## Évaluer les résultats sur des données indépendantes

Choisissez un ensemble de validation avant l’ajustement. Dans **Indicateurs T² et SPE**, ouvrez **Évaluer les seuils sur la validation indépendante** et cochez **Calculer les taux et les épisodes de validation**. Comparez le seuil actif et les six percentiles. Les proportions portent sur les observations complètes. Le nombre d’épisodes rassemble les dépassements consécutifs d’au moins un indicateur. L’ordre suit l’acquisition, avec interruption aux observations absentes ou invalides et, en présence d’un horodatage, aux retours en arrière et aux intervalles supérieurs à trois fois la cadence médiane positive. Une colonne de campagne permet de séparer des essais adjacents.

Avec un horodatage, la durée d’un épisode est la différence entre son dernier et son premier dépassement. La fréquence est le nombre d’épisodes divisé par la durée calendaire de validation, interruptions comprises. Un épisode isolé a une durée mesurée de zéro. Sans horodatage, seules les longueurs en observations sont disponibles.

Si vous disposez d’événements confirmés, indiquez le groupe ou les valeurs catégorielles désignant ces événements. Les autres observations étiquetées sont considérées négatives. Le taux de détection rapporte le nombre d’épisodes réels ayant au moins un dépassement à l’ensemble des épisodes réels. Les épisodes entièrement dépourvus de mesures restent dans cet effectif. Un second taux décrit uniquement les épisodes évaluables. Le taux de faux positifs porte sur les observations négatives dont les indicateurs sont évaluables. Le délai médian est évalué sur les épisodes détectés, du premier point de l’événement au premier dépassement. Sans étiquettes, les résultats décrivent uniquement les dépassements statistiques.

**Enregistrer l’analyse ACP dans le projet** conserve les coefficients, les identifiants des ensembles et les limites numériques. Pour réutiliser les mêmes seuils, ouvrez **Transférer le modèle à la surveillance**, cliquez sur **Utiliser pour la surveillance** puis **Ouvrir Surveillance**. Choisissez **SPE** ou **T²** et sélectionnez **ACP transférée** sous **Modèle ACP de l’analyse**. La formule reprend le seuil de cet indicateur.
