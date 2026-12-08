# Comparaison des groupes, régimes et performances dans les diagnostics ACP

Dans **Diagnostics ACP → Groupes et régimes**, le menu **Analyse des conditions d’exploitation** donne accès aux cinq vues décrites ci-dessous. Pour préparer un lot ou une période, ouvrez **Définir un ensemble par période ou catégorie** au-dessus de l’ajustement de l’ACP. Les groupes de l’analyse, la sélection graphique active et la validation indépendante déjà définie sont également disponibles.

## Profils de deux ensembles

Choisissez les ensembles **A** et **B**, puis les **Variables du profil**. Une barre positive indique que la moyenne de A dépasse celle de B. La hauteur est la différence des moyennes divisée par l’écart-type d’échantillon de la référence ACP. Elle permet de comparer des variables exprimées dans différentes unités. Une référence constante laisse ce résultat indéterminé.

Le tableau conserve les mesures dans leurs unités, les effectifs de mesures finies, les moyennes, les écarts-types, les médianes et les quartiles. Le sélecteur de graphique permet d’examiner la dispersion des mesures individuelles par histogramme ou boîte à moustaches. La carte thermique et les coordonnées parallèles comparent les moyennes après centrage et réduction par la référence.

Le d de Cohen affiché est descriptif. Son dénominateur est l’écart-type groupé, soit la racine carrée de $[(n_A-1)s_A^2+(n_B-1)s_B^2]/(n_A+n_B-2)$. Le calcul requiert deux effectifs d’au moins deux, un dénominateur positif et des observations distinctes pour la variable. Le logiciel indique l’effectif commun aux deux ensembles. Les mesures successives d’un même procédé peuvent être autocorrélées. Le tableau ne fournit pas de test d’indépendance ni d’intervalle de confiance.

Dans **Différences relatives et méthode de calcul**, cochez uniquement les variables dont le zéro a un sens physique. Pour ces variables, le pourcentage est $100(\bar{x}_A-\bar{x}_B)/\bar{x}_B$ lorsque la moyenne B est non nulle.

![Comparaison des moyennes des deux ensembles en écarts-types de référence](images/acp-comparaison-profils.png)

## Conditions historiques comparables

1. Choisissez le groupe ou la sélection à examiner et l’ensemble historique admissible. La définition d’un ensemble par période permet de borner l’historique.
2. Choisissez la mesure à expliquer et les variables numériques qui définissent le régime. Ajoutez les catégories devant coïncider et, si nécessaire, les écarts maximaux en unités d’origine.
3. Activez **Rechercher les observations comparables**. Comparez la mesure examinée à la médiane de ses voisins, vérifiez le nombre de voisins avec une mesure disponible et leur distance. **Sélectionner les voisins historiques** les retrouve dans les autres feuilles.

Pour chaque observation, le logiciel classe les candidats selon la distance euclidienne $d(i,j)=\sqrt{\sum_k [(x_{ik}-x_{jk})/s_k]^2}$, où $s_k$ est l’écart-type du bassin historique admissible avec des critères complets. Les catégories et les tolérances s’appliquent avant le classement. Un critère constant dans le bassin doit être exactement égal pour les deux observations. En cas d’égalité de distance, l’ordre source départage les voisins. Les effectifs et la distance maximale aident à juger la représentativité. Un écart calculé sur peu de voisins ou des voisins éloignés demande d’examiner les conditions de comparaison.

Les observations examinées sont exclues du bassin. Avec un horodatage, le bassin entier doit précéder la première observation examinée. La variable à expliquer est exclue des critères. Un même voisin peut servir à plusieurs observations. En l’absence de temps, l’utilisateur détermine quels relevés forment l’historique.

## Classification des scores

Sélectionnez l’ensemble à classer et la méthode, puis activez **Calculer la classification**. Les distances euclidiennes sont mesurées dans toutes les composantes retenues à leur échelle de score. Une composante de variance importante pèse donc davantage. Le plan affiche les deux premières composantes disponibles. Avec une composante unique, l’axe vertical indique le numéro d’observation.

- **K-means** minimise l’inertie autour de centres. PlantMV fixe la graine à 42 et utilise dix initialisations.
- **Hiérarchique (Ward)** fusionne les classes selon l’accroissement de variance. Le calcul exact est limité à 5 000 observations en raison de sa consommation de mémoire.
- **DBSCAN** relie les voisinages dont l’effectif atteint le minimum choisi. Le rayon s’exprime en unités de score. Les observations isolées apparaissent sous **Hors classe**. Si l’ensemble des voisinages dépasse la capacité du calcul, réduisez le rayon ou choisissez un ensemble plus restreint.

Examinez les profils moyens, les distributions et, pour une source datée, les transitions observées entre relevés adjacents. Indiquez la campagne et l’écart temporel maximal. Les lacunes, les observations absentes et les changements de campagne séparent les séquences. Pour conserver une classe, cliquez sur **Sélectionner la classe pour créer un groupe**, puis attribuez un nom au groupe dans **Sélection et groupes**. La classe décrit une proximité statistique. La signification d’un régime dépend des informations d’exploitation.

## Variables de performance

Choisissez une ou plusieurs mesures de performance, y compris des mesures absentes du modèle ACP. Sélectionnez la performance à examiner et la population, puis indiquez si les valeurs recherchées sont hautes ou basses. Le plan des scores se colore selon cette mesure. Le profil compare la queue recherchée A à la queue opposée B. Par exemple, une part de 25 % utilise le premier et le troisième quartiles de la population. Les ex æquo aux bornes peuvent accroître les effectifs. Deux seuils identiques rendent la comparaison indéterminée.

Les rôles **Manipulable**, **Perturbation** et **Mesurée** sont attribués par l’utilisateur dans cette vue. Pour examiner si les écarts persistent à régime équivalent, sélectionnez les observations de A puis choisissez **Conditions historiques comparables** et un bassin antérieur. Les associations observées ne suffisent pas à établir la cause d’une performance ou une consigne.

## Comparaison de modèles

Sélectionnez deux ensembles disjoints d’apprentissage et de validation. Chaque comparaison utilise exactement les mêmes observations complètes entre ses modèles. Les effectifs affichés rendent visibles les pertes dues aux valeurs manquantes ou aux retards.

**PLS, OLS, PCR et Ridge.** L’utilisateur choisit la cible, les entrées, le nombre de composantes PLS et PCR et la pénalité Ridge. Le centrage et la réduction de X et Y utilisent uniquement l’apprentissage. La PLS utilise la relation aux cibles pour construire ses composantes. La PCR applique une régression linéaire aux premiers scores de l’ACP des entrées. OLS ajuste les entrées linéairement et Ridge pénalise la somme des carrés des coefficients standardisés. Le tableau donne les coefficients physiques et standardisés, les VIP de la PLS ainsi que ses scores et loadings. Les quatre méthodes utilisent MAE, RMSE, biais et R² sur la validation. Un R² de validation est indéterminé pour une cible constante. En **Validation chronologique**, toutes les observations doivent être datées et la première date de validation doit suivre la dernière date d’apprentissage. **Lots ou observations indépendantes** accepte un découpage disjoint sans imposer cet ordre. Les lots dépendants doivent être maintenus dans un même ensemble. Pour enregistrer un modèle prédictif à utiliser en surveillance, utilisez **Modélisation prédictive**.

**ACP à référence bornée.** Chaque variable d’apprentissage est bornée à $m \pm c \times 1{,}4826 \times \operatorname{médiane}(|x-m|)$, où $m$ est sa médiane et $c$ est choisi par l’utilisateur. L’ACP standardisée est ajustée sur ces mesures bornées. Le modèle classique conserve les mesures originales sur les mêmes lignes. Les deux modèles estiment les mesures masquées sur la validation originale. La comparaison est indisponible si la dispersion médiane d’une variable est nulle. Cette variante réduit l’influence d’extrêmes par variable. Elle peut aussi atténuer un régime rare et ne constitue pas une méthode de covariance robuste multivariée.

**ACP dynamique.** Choisissez une cadence exacte, des retards entiers positifs et, si nécessaire, une colonne de campagne. Le modèle augmente les entrées courantes des mesures retardées venant d’une séquence continue de la même campagne. Les changements de cadence, les inversions, les doublons et les changements de campagne interrompent l’historique. La validation doit suivre l’apprentissage et dispose de son propre historique. Pour une mesure masquée au temps courant, les autres mesures courantes ainsi que les mesures retardées sont disponibles. Le modèle classique est réajusté sur les mêmes lignes admissibles. Le tableau compare les erreurs de reconstruction de chaque variable en unités physiques. Un retard exige une cadence justifiée par les données ou une préparation préalable adaptée. Les résultats ne constituent pas une évaluation de prévision future.

Les erreurs de reconstruction indéterminées sont comptabilisées dans les effectifs. Réglez les variantes sur des données de développement et conservez une validation indépendante pour l’évaluation finale. Aucun de ces essais ne modifie les mesures sources ou le modèle ACP enregistré.
