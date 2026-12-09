# Contributions, inspection et reconstruction en ACP

## Examiner une observation

1. Dans **Diagnostics ACP**, ajustez le modèle sur la population d’apprentissage choisie. Dans **Indicateurs T² et SPE**, cliquez sur un point ou sur **Sélectionner le maximum de SPE**.
2. Ouvrez **Inspecteur d’observations**. Une sélection multiple donne accès à un sélecteur d’observations. Le numéro correspond à la ligne de données, comptée à partir de 1. Consultez les groupes, l’horodatage lorsqu’il existe et, si nécessaire, choisissez la colonne d’identifiant ou de lot.
3. Comparez chaque indicateur à son seuil et à sa distribution de calibration. Un rang de 98 % signifie que 98 % des valeurs de calibration sont inférieures ou égales à celle de l’observation. Un ratio de 2 indique une valeur égale à deux fois le seuil. Le ratio reste indéterminé si le seuil est nul.
4. Sélectionnez une ligne du tableau **Mesures et contributions par variable**, puis choisissez **Série**, **Distribution** ou **Nuage de points**. La série utilise le repère des observations lorsque la source ne comporte aucune date. Pour le nuage de points, le second sélecteur définit la mesure de l’axe horizontal.
5. Comparez la mesure à sa valeur reconstruite. La description et l’unité proviennent du dictionnaire du classeur lorsqu’elles sont renseignées. Une observation avec une mesure du modèle manquante ou non finie donne accès à l’état de chaque mesure. Son T² et son SPE sont alors indéterminés.

![Indicateurs et mesures de l’observation sélectionnée dans l’inspecteur.](images/acp-inspecteur.png)

## Comparer les contributions

Dans **Contributions et mesures**, choisissez le **Profil à examiner** et le **Profil de comparaison**. Les deux menus permettent d’examiner une observation, un groupe ou une période lorsqu’un repère temporel est présent. Les profils utilisent les lignes complètes et visibles. **Référence du modèle** reprend les lignes complètes utilisées par l’ajustement. Le nombre de lignes communes permet de repérer un chevauchement.

Sélectionnez la question qui correspond à l’écart observé. Utilisez **Classement des barres** pour examiner en premier la plus grande contribution du profil, la plus grande hausse, la plus grande baisse ou la plus grande différence en valeur absolue. **Ordre des variables dans la source** reprend l’ordre des colonnes du tableau source. La colonne **Différence** est la valeur du profil examiné moins celle de la comparaison.

### Classer les contributions signées de deux groupes

1. Dans **Profil à examiner**, choisissez le groupe dont vous voulez classer les contributions. Dans **Profil de comparaison**, choisissez le second groupe.
2. Dans **Question à examiner**, choisissez **Dans quelle direction se produit le déplacement pondéré ? · T² signé** pour voir le sens du déplacement. Le **T² quadratique** indique son amplitude et ses barres sont positives ou nulles.
3. Dans **Classement des barres**, choisissez **Valeur ascendante** pour placer à gauche les contributions moyennes les plus négatives du premier groupe. **Valeur descendante** place les plus positives à gauche. Les deux barres de chaque variable restent côte à côte dans les deux classements.

![Comparaison de deux groupes simulés avec les contributions T² signées en ordre ascendant.](images/acp-contributions-tri-signe.png)

| Question | Quantité affichée | Interprétation |
|---|---|---|
| Quelles variables expliquent l’erreur de reconstruction ? | Contribution SPE | Carré du résidu standardisé. La somme donne le SPE. Le Pareto trie les variables par part décroissante du SPE et affiche le cumul. |
| Quelles variables expliquent le déplacement dans le modèle ? | Contribution T² quadratique | Chaque contribution est positive ou nulle. La somme donne le T². |
| Dans quelle direction se produit le déplacement pondéré ? | Contribution T² signée | Direction du déplacement projeté dans le modèle pondéré. Deux directions opposées peuvent s’annuler dans la moyenne. Le tableau sous le graphique montre aussi les contributions quadratiques moyennes. |
| Quelles composantes expliquent le déplacement ? | T² par composante | Contribution du score au carré, pondérée par l’inverse de la valeur propre. La somme donne le T². |
| Quelles mesures sont plus hautes ou plus basses ? | Écart centré-réduit | Écart signé à la moyenne d’apprentissage exprimé en écarts-types d’apprentissage. |
| Quelles variables déplacent le score sur une composante ? | Contribution au score | Contributions signées dont la somme donne le score. |
| Quelles variables distinguent les deux profils ? | Moyennes et dispersion | Le graphique exprime les moyennes sur une échelle standardisée. Le tableau présente les moyennes, écarts-types et différences en unités originales. |

![Diagramme de Pareto des contributions au SPE sur des mesures synthétiques.](images/acp-contributions-pareto.png)

### Définition des contributions

Soient $z$ une observation centrée-réduite avec les paramètres d’apprentissage, $P$ la matrice des vecteurs propres retenus en colonnes, $t=P^Tz$ ses scores et $\Lambda$ la diagonale des valeurs propres retenues. La reconstruction classique est $\hat z=Pt$ et le résidu standardisé est $e=z-\hat z$.

- La **contribution SPE** de la variable $j$ vaut $e_j^2$. Dans un groupe, PlantMV calcule la moyenne des carrés sur les observations. La part d’une variable est sa contribution moyenne divisée par le SPE moyen. Une erreur totale nulle donne une part indéterminée.
- Pour les **contributions au T²**, soit $u=P\Lambda^{-1/2}t$. Les coordonnées $u_j$ indiquent une direction dans l’espace pondéré et $u_j^2$ sont les contributions quadratiques. Comme $P^TP=I$, leur somme vaut $t^T\Lambda^{-1}t=T^2$. PlantMV moyenne directement les $u_j^2$ pour un groupe. L’écart centré-réduit fournit le sens de variation de la mesure dans ses coordonnées originales.
- La **contribution au T² par composante** vaut $t_a^2/\lambda_a$ pour chaque composante $a$.
- La **contribution au score de la composante $a$** vaut $z_jp_{ja}$. Changer simultanément le signe du vecteur propre et des scores correspondants inverse ces contributions au score et conserve la reconstruction et les indicateurs.
- Le **résidu en unités originales** vaut $x_j-\hat x_j=\sigma_j e_j$ avec $\hat x_j=\mu_j+\sigma_j\hat z_j$. L’écart centré-réduit $(x_j-\mu_j)/\sigma_j$ répond à la question de la position de la mesure par rapport à la référence. La contribution d’une variable décrit son association statistique à l’écart observé. L’identification de sa cause nécessite d’autres informations.

## Vérifier une mesure avec les autres variables

Dans **Reconstruction des mesures**, sélectionnez une variable, puis choisissez la méthode. Les trois panneaux partagent le même axe des observations. Ils affichent la mesure et son estimation, le résidu signé en unités originales et la contribution SPE classique. Utilisez le lasso ou le rectangle pour retrouver des observations dans les autres graphiques.

- **Reconstruction ACP classique** utilise toutes les variables de l’observation. Si le modèle conserve toutes les dimensions d’un espace de rang complet, la reconstruction peut être pratiquement exacte même pour une mesure inhabituelle.
- **Estimation à partir des autres variables** masque entièrement la mesure cible. Sa valeur enregistrée sert ensuite à évaluer l’erreur. Une cible absente peut donc avoir une estimation et un résidu indéterminé. L’axe de contribution au SPE conserve le carré du résidu de la reconstruction classique afin de permettre la comparaison avec l’indicateur du modèle.

![Comparaison de la mesure et de son estimation à partir des autres variables.](images/acp-reconstruction-masquee.png)

### Estimation masquée et identifiabilité

Pour estimer la variable $j$ avec l’ensemble $O$ des autres mesures disponibles, PlantMV recherche des scores dont la projection minimise $\lVert z_O-P_Ot\rVert^2$. La prédiction est $p_j^T\hat t$, puis est reconvertie dans les unités de $j$. Lorsque tous les autres prédicteurs sont disponibles, le calcul équivalent divise le produit scalaire $z_{-j}^TP_{-j}p_j$ par $1-\lVert p_j\rVert^2$. Cette même borne d’identifiabilité est utilisée dans le calcul du Q² par cellule masquée.

Avec des prédicteurs manquants, une décomposition en valeurs singulières de $P_O$ identifie les directions disponibles. L’estimation de la cible exige que son vecteur de poids appartienne à l’espace engendré par ces directions. Lorsque l’information est insuffisante, le graphique présente une valeur manquante. L’évaluation emploie une tolérance de $10^{-10}$ sur la fraction identifiable, soit $10^{-5}$ sur les valeurs singulières des sous-matrices de la base orthonormale.

### Erreurs en validation

Choisissez les observations de validation avant l’ajustement. Dans **Reconstruction des mesures**, consultez les erreurs de la variable choisie ou cochez **Évaluer toutes les variables du modèle**. L’histogramme correspond à la variable sélectionnée. Les nombres de paires évaluées et indéterminées précisent le dénominateur pour chaque variable.

Sur les paires disponibles, PlantMV calcule la MAE (moyenne des erreurs absolues), la RMSE (racine de la moyenne des carrés des erreurs), le biais moyen signé (mesuré moins reconstruit) et les percentiles 50, 95 et 99 des erreurs absolues. Le R² de validation vaut $1-\sum(x-\hat x)^2/\sum(x-\bar x_{val})^2$. Il reste indéterminé si les valeurs de validation sont constantes. Un R² négatif indique que la moyenne de ces valeurs fournit une erreur quadratique plus petite. Une validation indépendante renseigne sur les conditions et la plage de mesures effectivement représentées dans cet ensemble.
