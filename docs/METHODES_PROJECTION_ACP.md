# Projections, contributions aux axes et validation d’une ACP

Dans **Diagnostics ACP → Projections et validation**, choisissez les composantes horizontale et verticale. La projection des observations utilise les scores du modèle ajusté sur l’apprentissage. Les réglages du plan, de coloration et de cos² agissent sur les graphiques. Une sélection conserve les identifiants des lignes de la source.

## Cercle des corrélations et cos²

Sous **Projection des variables**, choisissez **Cercle des corrélations**. Une coordonnée de 0,8 sur CP1 signifie que la corrélation de Pearson entre la mesure et le score CP1 vaut 0,8 dans l’apprentissage. Le cercle utilise des échelles égales. Le mode **Vecteurs propres** reste disponible pour examiner les coefficients et régler indépendamment les bornes de chaque axe.

![Projection de six mesures synthétiques sous forme de cercle des corrélations dans PlantMV](images/acp-cercle-correlations.png)

Pour la matrice centrée-réduite d’apprentissage $Z=UDV^T$, les scores sont $T=ZV$. La valeur propre $\lambda_a=d_a^2/(n-1)$ est la variance d’échantillon de la composante $a$. Comme chaque mesure a un écart-type d’échantillon de 1, sa corrélation avec la composante est $r_{ja}=v_{ja}\sqrt{\lambda_a}$. La somme $r_{ja}^2+r_{jb}^2$ est la proportion de variance de la mesure représentée dans le plan. L’angle entre deux flèches aide à lire leur association lorsque les deux sont bien représentées.

Ouvrez **Qualité de représentation dans le plan**. Le cos² d’une observation est $(t_{ia}^2+t_{ib}^2)/\|z_i\|^2$. Le dénominateur comprend toutes les dimensions, même celles écartées par l’ACP. Au centre exact, le rapport est indéterminé. Le curseur **Cos² minimal affiché** permet d’écarter du graphique les projections peu représentatives. Le modèle, la référence et les groupes restent disponibles avec toutes leurs observations.

La contribution d’une variable à la construction de l’axe $a$, en pourcentage, vaut $100v_{ja}^2$. Pour une observation d’apprentissage, elle vaut $100t_{ia}^2 / [(n-1)\lambda_a]$. Dans chaque colonne, la somme sur les variables et la somme sur l’apprentissage valent chacune 100 %. Une observation projetée après l’ajustement possède des scores et un cos². Sa contribution à la construction des axes est laissée vide.

## Biplot et synthèse d’une composante

Cochez **Afficher le biplot**, sélectionnez **Échelle du biplot**, puis choisissez les variables à représenter. Le nombre maximal de flèches s’applique aux variables choisies, dans l’ordre décroissant de leur cos². Sélectionnez des observations à la souris pour afficher leurs mesures originales et les retrouver dans les autres vues.

Pour une convention $\alpha$, les coordonnées des points sont $G=UD^\alpha$ et les coordonnées des flèches sont $H=VD^{1-\alpha}$. Pour une nouvelle observation, $G=T D^{\alpha-1}$. Dans le plan choisi, $GH^T$ donne la reconstruction centrée-réduite à partir des deux composantes. Les coordonnées des points et des flèches partagent la même unité graphique sur les deux axes.

- **Distances des observations**, $\alpha=1$, conserve les distances entre scores dans le plan.
- **Relations entre les variables**, $\alpha=0$, privilégie les produits scalaires des variables. Dans le plan complet, leurs produits scalaires divisés par $n-1$ donnent les corrélations des mesures centrées-réduites.
- **Symétrique**, $\alpha=0{,}5$, répartit le facteur d’échelle entre les deux représentations.

Cochez **Examiner une composante** pour afficher les principaux coefficients des deux signes, les contributions, les cos², la distribution des scores et leur évolution si un horodatage est choisi. Le champ **Nom descriptif** conserve l’annotation pour ce modèle dans la feuille. Un changement simultané du signe d’une colonne de coefficients et de ses scores conserve le modèle reconstruit.

## Rang, conditionnement et validation

Cochez **Examiner la validation du modèle** pour obtenir le diagramme des valeurs propres, les proportions de variance et le rang numérique de l’apprentissage. Le seuil de rang est $\epsilon\max(n,p)d_1$. Le nombre de conditionnement de la matrice centrée-réduite est $d_1/d_p$ si les colonnes sont de rang complet, et l’infini sinon. Des valeurs propres faibles indiquent que des directions sont peu identifiables. Le simple pourcentage de variance expliquée ne permet pas d’établir la qualité de la surveillance.

Une base orthonormale carrée reproduit chaque mesure. PlantMV impose alors un SPE et des contributions SPE nuls. Pour une base tronquée, un résidu standardisé de valeur absolue inférieure ou égale à $\epsilon(p+k)\|z_i\|_2$ est ramené à zéro, où $p$ est le nombre de mesures, $k$ le nombre de composantes et $\epsilon$ la précision machine. Cette tolérance numérique évite d’utiliser des erreurs d’arrondi comme alarmes. Elle est proportionnelle à l’amplitude réelle de la ligne.

Avec un jeu de validation indépendant, le tableau compare les troncatures de 1 au nombre de composantes retenues. Il utilise les mêmes lignes évaluables pour tous les rangs et les paramètres d’apprentissage figés. Le R² de reconstruction vaut $1-\sum_i SPE_i/\sum_i\|z_i\|^2$, avec la moyenne d’apprentissage comme référence. Les MAE et RMSE sont calculées dans l’unité originale de chaque variable avec le modèle retenu. Une augmentation du rang fait décroître le SPE et peut rendre certaines anomalies moins visibles. Un jeu utilisé pour choisir un rang devient un jeu de développement.

Sous **Plan de validation croisée**, choisissez la méthode puis cochez **Calculer le Q² selon ce plan**.

- **Observations indépendantes** répartit les lignes dans cinq blocs contigus au maximum. Chaque bloc est évalué avec les autres blocs pour apprentissage.
- **Lots entiers** garde toutes les lignes ayant le même identifiant de lot dans un seul bloc. Indiquez la colonne qui porte cet identifiant.
- **Chronologique à origine croissante** regroupe les instants valides identiques, trie les instants puis les répartit dans six blocs successifs au maximum. Chaque bloc évalué utilise uniquement les blocs antérieurs pour ajuster les moyennes, écarts-types et coefficients. Le premier bloc sert à l’apprentissage initial avec au moins trois lignes et, lorsque l’effectif le permet, au moins une ligne de plus que le nombre de composantes à évaluer. La fenêtre est exprimée en nombre d’instants distincts. Pour des cadences irrégulières, les durées des blocs peuvent différer.

Le Q² global vaut $1-PRESS/\sum_{f,i,j}z_{fij}^2$. Chaque mesure de validation est centrée et réduite avec les paramètres de son pli. Pour évaluer la variable $j$, PlantMV estime ses scores à partir des autres variables et compare l’estimation au $z_{fij}$ réellement mesuré. $PRESS$ additionne ces erreurs standardisées au carré. Un Q² négatif indique que la moyenne du pli prédit mieux. La valeur reste indéterminée lorsqu’un rang ne peut être ajusté, qu’une mesure masquée est non identifiable ou que la somme de référence est nulle. La validation sur des blocs indépendants peut utiliser des observations futures et doit être réservée aux études pour lesquelles cet échange est approprié.

La définition algébrique du biplot suit K. R. Gabriel, « The biplot graphic display of matrices with application to principal component analysis », *Biometrika*, 58(3), 453–467 (1971). [Article](https://doi.org/10.1093/biomet/58.3.453)
