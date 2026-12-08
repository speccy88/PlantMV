# Épisodes, contributions et dérives dans les diagnostics ACP

Dans **Diagnostics ACP**, ajustez ou rouvrez un modèle, puis ouvrez **Épisodes et dérives**. Le repère des observations peut être un horodatage ou un numéro d’observation. Les filtres déterminent les lignes visibles dans cette vue. Les paramètres du modèle et les limites T² et SPE proviennent de la référence choisie dans les diagnostics.

## Examiner un épisode de dépassement

1. Dans **Épisodes de dépassement**, sélectionnez la colonne de campagne ou de lot si elle existe. Avec un horodatage, vérifiez **Intervalle maximal entre observations (minutes)**. La valeur proposée vaut trois fois la médiane des intervalles positifs de la source.
2. Réglez les multiples des limites d’avertissement et d’alarme. Le logiciel affiche les seuils numériques correspondants. Une observation dépasse le seuil lorsque T² ou SPE est strictement supérieur à sa limite. Le niveau « Alarme » indique qu’au moins une observation de l’épisode a dépassé un seuil d’alarme. La signification opérationnelle de ces niveaux dépend de la référence et de votre validation.
3. Choisissez **Dépassements consécutifs requis** et **Interruptions tolérées**. Avec trois dépassements consécutifs requis et une interruption tolérée, une suite de deux dépassements, un retour sous les seuils puis trois dépassements forme un seul épisode. Une suite de trois dépassements isolés séparés par des retours sous les seuils ne remplit pas le critère des trois dépassements consécutifs.
4. Examinez le repère de début et de fin, les indicateurs concernés, les maximums et les effectifs. **Observations** inclut les interruptions tolérées à l’intérieur de l’épisode. **Dépassements** compte uniquement les observations au-dessus d’au moins un seuil. La durée mesure le temps écoulé entre le premier et le dernier dépassement. Un dépassement isolé a une durée observée nulle.
5. Choisissez un **Épisode à examiner** pour voir sa première observation et classer les contributions moyennes au SPE ou au T². **Sélectionner les observations en dépassement** transmet leurs identifiants à la sélection commune. Vous pouvez en faire un groupe dans l’éditeur de l’analyse. Pour documenter l’événement, ouvrez **Rapport d’investigation** et consignez la sélection avec le même modèle et les mêmes limites. Le rapport reprend alors les repères de l’épisode et les critères de détection.

Le calcul suit l’ordre d’acquisition. Un changement ou une absence de campagne, une observation masquée ou inévaluable, un temps inconnu, un recul de l’horloge ou une lacune supérieure à la limite coupe l’épisode. Pour les observations indépendantes, une suite décrit seulement des lignes adjacentes dans l’ordre source. Les durées et les délais temporels nécessitent un horodatage.

## Lire et sélectionner la carte des contributions

Dans **Carte des contributions**, choisissez la métrique et les variables. Les colonnes représentent les observations visibles et évaluables. Les lignes correspondent aux variables. Les coefficients signés sont représentés sur une échelle divergente centrée sur zéro. Les couleurs des contributions quadratiques suivent une échelle croissante. Chaque page contient au plus 300 observations et adapte sa longueur au nombre de variables.

Survolez une cellule pour lire la valeur et le repère. Tracez un rectangle sur la carte. Le panneau sous la carte affiche les valeurs des variables et observations retenues sur la page. La sélection des observations est partagée avec les autres graphiques de l’analyse.

![Carte des contributions dans les diagnostics ACP](images/acp-carte-contributions.png)

| Mesure | Valeur dans une cellule |
| --- | --- |
| SPE | Carré du résidu standardisé de la variable |
| T² quadratique | Carré de la contribution signée dans l’espace pondéré du modèle |
| Résidu standardisé signé | Mesure standardisée moins reconstruction standardisée |
| Écart centré-réduit | Écart de la mesure à la moyenne d’apprentissage divisé par son écart-type d’apprentissage |
| CP choisie | Valeur standardisée multipliée par le coefficient de la variable sur cette composante |

## Rechercher une dérive ou un changement de distribution

Dans **Dérives et corrélations mobiles**, choisissez un indicateur, un score ou un résidu signé. Le signal brut met en évidence les pointes. Comparez-le à ses moyennes pour examiner les écarts persistants. Les calculs recommencent au début de chaque segment.

- **EWMA** utilise la récurrence $m_t=\alpha x_t+(1-\alpha)m_{t-1}$ avec la moyenne d’apprentissage comme valeur initiale. Augmenter le poids de l’observation actuelle réduit le lissage.
- **Moyenne et dispersion mobiles** utilisent les dernières $w$ observations complètes du segment. La dispersion est l’écart-type d’échantillon.
- **CUSUM** exprime le signal en écarts-types de la référence d’apprentissage. Pour ce signal standardisé $z_t$, les sommes partent de zéro et suivent $C_t^+=\max(0,C_{t-1}^++z_t-k)$ et $C_t^-=\min(0,C_{t-1}^-+z_t+k)$. Le réglage $k$ fixe la tolérance par observation. Un dépassement de $h$ ou de $-h$ signale une accumulation dans la direction correspondante. La somme reste indéterminée pour une référence constante.
- **Changement de distribution** compare les fonctions de répartition empiriques de deux blocs adjacents et complets de $w$ observations. La distance de Kolmogorov–Smirnov est le maximum de leur différence absolue. Le seuil descriptif, réglable entre 0 et 1, indique les fins de fenêtres à examiner. Vous pouvez sélectionner ces observations. Ce seuil demande une validation indépendante pour une utilisation en surveillance.
- **Corrélation mobile** affiche le coefficient de Pearson entre deux variables dans chaque fenêtre complète. Une fenêtre contenant une variable constante ou des valeurs manquantes produit une interruption de la courbe.

La fenêtre et le paramètre EWMA s’expriment en observations. À cadence irrégulière, deux fenêtres de même effectif peuvent couvrir des durées différentes. L’autocorrélation influence les dépassements cumulés et les distances entre distributions.

## Examiner les délais autour d’un épisode

Dans **Épisodes de dépassement**, choisissez l’événement et ouvrez **Corrélations selon le délai autour de cet épisode**. Le sélecteur propose en premier les principales variables contributrices. Réglez la largeur de la fenêtre de contexte, le pas en minutes et le nombre de pas. Le calcul reste dans le même segment que l’épisode.

Pour un délai $d$, PlantMV calcule $r(A_t,B_{t-d})$. Les paires doivent correspondre à deux instants présents dans les données. Un échantillonnage irrégulier peut fortement réduire l’effectif. Une même date associée à plusieurs observations dans la fenêtre rend l’appariement ambigu. Le logiciel indique ce cas. **Variations sur un pas** compare les variations de chaque variable entre deux instants séparés du pas choisi. Cette seconde lecture aide à examiner l’influence de tendances communes. Le tableau montre les paires disponibles à chaque délai. Il faut au moins deux paires dont les deux mesures varient pour calculer le coefficient. Un pic de corrélation au décalage choisi ne démontre pas une relation causale.
