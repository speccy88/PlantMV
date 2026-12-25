# PlantMV — Projets et espaces de travail

Ce guide décrit la création d’un projet, l’importation des données et les parcours d’analyse de procédé et de modélisation énergétique.

## Démarrer

Lancez PlantMV depuis la racine du dépôt.

```bash
uv sync --locked --python 3.12 --extra ui
uv run --no-sync streamlit run app.py --server.address 127.0.0.1
```

Le navigateur ouvre normalement `http://localhost:8501`.

## Créer et rouvrir un projet

L’accueil s’affiche au démarrage lorsqu’aucun projet n’est ouvert.

1. Cliquez sur **Nouveau**. Dans la fenêtre **Nouveau projet**, conservez le nom proposé, par exemple « Projet 1 », ou remplacez-le par un nom comme « Suivi chaudière ». Cliquez sur **Créer**.
2. PlantMV crée un dossier sous `projects/`, à la racine de l’installation. Le projet conserve la référence à sa source et les analyses enregistrées.
3. Pour reprendre une analyse, cliquez sur **Ouvrir**. Dans la fenêtre **Ouvrir un projet**, sélectionnez un nom dans **Projet à ouvrir** et cliquez sur **Ouvrir le projet**. À la réouverture, un projet avec une préparation énergétique enregistrée s’affiche dans **Données et préparation**. Les autres projets s’ouvrent dans **Analyse multivariée**.

## Choisir un espace de travail

La barre latérale affiche **Espace de travail** une fois le projet ouvert.

- **Analyse multivariée** regroupe les feuilles, le prétraitement, les séries temporelles et les diagnostics ACP.
- **Modélisation prédictive** guide le choix entre capteur logiciel, prévision future, modèle énergétique et suivi d’efficacité.
- **Surveillance** donne les formules à appliquer à une observation et les paramètres du modèle sélectionné.
- **Analyse énergétique** regroupe **Données et préparation**, **Modèles OLS et PLS**, **Résultats et export** et **Modèle énergétique figé**.

Le lien **Exercices de formation**, dans la barre latérale, ouvre le tutoriel dans une fenêtre séparée. Vous pouvez y consulter le guide pendant que vous travaillez dans votre projet. Les exercices sur les jeux de données installés s’exécutent dans un atelier temporaire. [Guide des exercices](EXERCICES_FORMATION.md)

## Créer plusieurs analyses à partir d’une source commune

La bibliothèque commune se trouve dans `PlantMV/data`. Le projet enregistre une référence au fichier choisi. Deux projets peuvent utiliser le même fichier et conserver des préparations différentes. Si vous changez de source, chaque analyse utilise le nouveau fichier. En revenant à une source déjà configurée, vous retrouvez la feuille et les variables retenues pour cette analyse. Chaque analyse conserve ses groupes, ses filtres et ses étapes de prétraitement. Les **Séries temporelles**, l’**ACP** et les autres vues permettent d’étudier les observations de l’analyse active.

1. Dans la barre latérale, ouvrez **Bibliothèque de données**, choisissez votre fichier puis cliquez sur **Valider et importer dans data**. PlantMV vérifie le CSV, le classeur XLSX, le Parquet ou la base SQLite avant de le copier. En cas de refus, corrigez la cause affichée puis soumettez le fichier corrigé. Dans **Analyse multivariée → Source du projet**, choisissez le jeu validé. Pour un classeur, sélectionnez l’onglet de mesures. Pour SQLite, choisissez **Table de données → Utiliser cette table** ou configurez une **Extraction temporelle**.
2. Sous **Analyses du projet**, ouvrez **Nouvelle analyse** et conservez ou modifiez le **Nom de l’analyse** proposé. Sélectionnez **Toutes les variables** pour utiliser toute la feuille Excel. Pour un sous-ensemble, sélectionnez **Choisir les variables**, saisissez un nom ou un préfixe dans **Rechercher par nom**, puis choisissez les mesures dans **Variables à inclure** ou cliquez sur **Ajouter les correspondances**. Vérifiez la liste de droite avant de cliquer sur **Créer l’analyse**. Un horodatage reconnu, comme `Time`, reste disponible pour les séries temporelles.
3. Pour étudier un autre aspect du procédé, créez une deuxième analyse sur la même source. Par exemple, dans la feuille `Data` du classeur BLRB, une analyse de production peut retenir les mesures `FIC_vapeur` et `FIC_LiqueurNoire`. Une analyse des fumées peut retenir `AI_SO2Chem` et `AIC_oxygene`. Les deux utilisent `Time` comme axe temporel.
4. Dans **Analyses du projet**, cliquez sur la carte d’une analyse pour reprendre ses réglages. Chaque carte indique le nom, **Basée sur le temps** ou **Basée sur les observations**, et le nombre de variables hors horodatages. La carte sélectionnée porte la mention **Active**. Au-delà de six analyses, utilisez **Rechercher une analyse** ou **Page des analyses**. Pour modifier une analyse nommée, ouvrez **Variables de l’analyse** et confirmez avec **Enregistrer les variables**. Dans une série temporelle, **Variables à tracer** sert ensuite à choisir les courbes du graphique courant.

Un fichier déjà présent dans `data` apparaît dans le sélecteur dès que PlantMV a pu le lire. **Fichiers à corriger dans data** explique pourquoi un fichier a été écarté. Par exemple, le diagnostic CSV indique la ligne dont le nombre de champs diffère de l’en-tête. Un classeur doit avoir au moins un onglet contenant des colonnes nommées et une observation. Seuls les onglets exploitables sont proposés. Les filtres et les rognages modifient la préparation de l’analyse. La bibliothèque conserve les mesures d’origine.

![Choix de la source du projet parmi les fichiers validés de la bibliothèque et diagnostic d’un CSV à corriger.](images/bibliotheque-source-projet.png)

Une **Nouvelle analyse** démarre sans groupe, même si elle utilise le même fichier, le même onglet et les mêmes variables. Elle propose un nom disponible comme « Analyse 1 ». Vous pouvez le modifier avant de créer l’analyse. Une **Nouvelle feuille** retrouve les groupes de son analyse. **Enregistrer l’analyse ACP dans le projet** sauvegarde un modèle dans l’analyse active.

La carte **Analyse principale** donne accès au travail réalisé avant la création des analyses nommées.

Dans les séries temporelles, le lasso ou le rectangle met en évidence les points retenus. Les autres points restent visibles en transparence. Ouvrez **Sélection et groupes** pour enregistrer les observations sélectionnées.

Un groupe créé sur le plateau de SO₂ dans l’analyse des fumées peut servir à comparer ces mêmes observations dans son ACP. Dans l’analyse de production, vous pouvez créer un groupe différent sur les arrêts et fixer des plages de débit propres à cette analyse.

### Organiser les feuilles de travail d’une analyse

Une feuille de travail PlantMV réunit les graphiques, tableaux et outils que vous choisissez pour une analyse. Par exemple, une projection des observations permet de repérer un régime de fonctionnement. Un tableau statistique placé juste en dessous permet de comparer les mesures de ce régime à celles d’un autre groupe. Les éléments de la feuille exploitent la source du projet, les groupes de l’analyse et l’étape de préparation choisie.

1. À la création d’une analyse, **Feuille principale** s’ouvre vide. Pour reprendre une composition enregistrée, sélectionnez-la sous **Feuille active**. **Nouvelle feuille** propose un nom d’après le **Type de feuille**. Par exemple, une deuxième grille peut s’appeler « Grille des variables (2) ». Pour une composition libre, le nom proposé suit la série « Feuille 1 », « Feuille 2 ». Conservez le nom ou modifiez-le avant de cliquer sur **Créer la feuille**.
2. Ouvrez **Composer la feuille**. Sous **Éléments à afficher**, toutes les cases sont visibles et regroupées par sujet. Cochez les graphiques et les tableaux à réunir. Survolez le point d’interrogation à côté d’une case pour lire son utilité. La même aide est accessible à côté du titre du graphique ou du tableau affiché, même après l’avoir renommé. Le point d’interrogation à côté du nom de la feuille dans le rappel du projet indique les éléments de sa composition. Cliquez ensuite sur **Appliquer à la feuille**. Décochez une occurrence puis appliquez votre choix pour la retirer de la feuille et de la liste **Élément à modifier**. Recochez-la pour retrouver ses réglages.
3. Pour ajouter une **Projection des observations (scores)**, cochez le graphique sous **Projections et validation ACP** puis ouvrez **Réglages à l’ajout d’une projection des observations** avant de cliquer sur **Appliquer à la feuille**. Choisissez **Par groupe** pour identifier les régimes déjà nommés. Pour limiter les points affichés, décochez **Tous les groupes de l’analyse**, puis sélectionnez les noms sous **Groupes à afficher**. Choisissez **Par valeur de variable** et une **Variable de coloration de la projection** pour repérer où cette mesure est élevée ou faible.
4. Sous **Ordre et disposition**, choisissez un **Élément à modifier**. **Dupliquer** ajoute une deuxième occurrence que vous pouvez régler séparément. Dans la copie, choisissez l’autre coloration et donnez-lui un **Titre dans la feuille**, par exemple « Scores par débit ». Cliquez sur **Enregistrer les réglages**. Les deux projections se réfèrent au **Modèle ACP de la feuille**.
5. Utilisez **Monter** ou **Descendre** pour fixer l’ordre des éléments. Pour comparer deux graphiques sur la même ligne, placez-les l’un après l’autre dans la liste. Dans les réglages du second, cochez **Placer à côté de l’élément précédent**, puis **Enregistrer les réglages**. Pour masquer une seule des deux occurrences, décochez **Afficher cet élément** et enregistrez.
6. Dans la barre latérale, cliquez sur un titre sous **Dans cette feuille** pour faire défiler la page jusqu’à cet élément. Le sommaire suit l’ordre d’affichage. Ce sommaire est également disponible dans l’atelier de formation. Lorsqu’un titre apparaît deux fois, les mentions **(1/2)** et **(2/2)** distinguent les liens.

![Nom Diagnostics ACP proposé lors du choix du type de feuille.](images/nouvelle-feuille-nom-propose.png)

![Catalogue de la feuille principale. Les rubriques affichent toutes leurs cases à cocher.](images/feuille-catalogue-elements.png)

![Réglages de la deuxième projection. La disposition côte à côte est cochée et la coloration utilise le débit de vapeur.](images/feuille-composition-reglages.png)

![Deux projections ACP des mêmes mesures simulées. La première identifie les groupes et la deuxième indique le débit de vapeur. Les liens de la barre latérale mènent aux deux graphiques et au tableau statistique.](images/feuille-composition.png)

Une seule feuille peut aussi réunir un tableau des scores, les valeurs propres et des indicateurs de diagnostic. Pour comparer une distribution à des statistiques par groupe sur une période précise, cochez les deux éléments et choisissez les mêmes bornes sous **Limiter à une période** dans chacun.

Pour modifier les mesures avant le calcul, passez de **Feuilles** à **Prétraitement** sous **Espace de l’analyse**. Sous **Rubrique de prétraitement**, choisissez **Rognage**, **Lissage** ou **Autres transformations**. **Revenir à la feuille** ramène au graphique ou au tableau ouvert dans cette analyse. Pour comparer deux vues de la même source avec les mêmes groupes et les mêmes opérations, créez deux feuilles dans cette analyse. Pour conserver des règles de préparation propres à un autre essai, créez une **Nouvelle analyse**.

![Accès au prétraitement de l’analyse, choix de la rubrique et retour à la même feuille.](images/pretraitement-navigation.png)

Dans les séries temporelles, utilisez **Présentation** pour passer de la grille au détail ou à la superposition dans la feuille ouverte. Dans le détail, **Variable affichée** choisit la mesure à examiner.

## Modélisation énergétique et export

Si vous disposez d’un paquet ZIP contenant un modèle déjà établi, ouvrez **Analyse énergétique → Modèle énergétique figé**. Pour suivre les étapes dans la fenêtre du tutoriel, sélectionnez **Modèle énergétique dans PlantMV** sous **Parcours**, puis choisissez un **Chapitre du modèle énergétique**. [Tester un modèle énergétique figé](TUTORIEL_MODELE_ENERGETIQUE.md)

### 1. Données et préparation

1. Dans **Bibliothèque de données**, choisissez le fichier et cliquez sur **Valider et importer dans data** si le jeu de données manque à la bibliothèque.
2. Dans **Analyse énergétique → Données et préparation**, choisissez la **Source du projet**. Avec une base SQLite, sélectionnez la table ou l’extraction à préparer.
3. Pour XLSX, choisissez la feuille. Pour CSV, vérifiez séparateur, décimales, encodage et ligne
   d’en-tête.
4. Mappez le temps, la cible et les variables de procédé.
5. Déclarez explicitement : puissance moyenne, puissance instantanée ou énergie d’intervalle;
   rôle de l’horodatage; unité; fuseaux IANA; durée nominale; fréquence; couverture et politiques de
   qualité.
6. Choisissez l’agrégation et l’étiquette d’unité de chaque variable de procédé.
7. Cliquez **Préparer et enregistrer le projet**, puis examinez la qualité et les périodes.

### 2. Variables et filtres

1. Ajoutez les variables structurées nécessaires : addition, soustraction, interaction, ratio,
   retard positif ou moyenne mobile arrière. Vous pouvez garder le nom proposé d’après l’opération. Chaque variable exige une raison procédé.
2. Dans **Drapeaux**, choisissez la mesure et la méthode (IQR ou écart-type). Sous **Référence des seuils**, choisissez **Plage d’entraînement**. Réglez les dates UTC de début inclus et de fin exclue. Pour réserver le 1er avril à la validation, placez la fin sur le premier intervalle du 1er avril en tenant compte du fuseau de l’usine.
3. Documentez le motif, cliquez sur **Ajouter le drapeau**, puis sur **Appliquer et enregistrer les variables/filtres**. Consultez les seuils et les lignes repérées. Le calcul utilise les mesures non manquantes de la plage avant les exclusions. L’option **Toutes les valeurs disponibles (exploration)** convient à un aperçu descriptif.
4. Dans **Filtres**, utilisez une plage de dates, la présence d’une mesure, un minimum, un maximum, un arrêt, un drapeau revu ou une exclusion manuelle. Inscrivez la raison puis appliquez les recettes. Examinez le compte avant/après de chaque règle et le masque Parquet.
5. Pour réviser une référence enregistrée, choisissez les deux nouvelles dates dans **Drapeaux**, puis ouvrez **Réviser la référence d’un drapeau existant**. Sélectionnez le drapeau et cliquez sur **Affecter cette plage au drapeau**. Appliquez les recettes et revérifiez les exclusions.

### 3. Modèles OLS et PLS

1. Dans **Modèles OLS et PLS**, choisissez Y et jusqu’à cinq termes X par défaut.
2. Choisissez une coupure chronologique ou deux plages explicites, chacune avec un début inclus et une fin exclue. Les références des drapeaux utilisés pour exclure des périodes doivent rester dans l’entraînement. Si le bouton d’ajustement est désactivé, révisez les références signalées dans **Données et préparation → Drapeaux**.
3. Déclarez si la validation a déjà servi à choisir le modèle.
4. Choisissez le nombre de composantes PLS. Conservez le **Nom du candidat** proposé d’après la cible ou saisissez un nom qui distingue cet ajustement des candidats précédents.
5. Cliquez **Ajuster OLS + PLS et sauvegarder**. Les deux méthodes utilisent exactement les mêmes
   observations complètes et la même séparation.

### 4. Résultats et export

1. Comparez un ou plusieurs candidats sauvegardés. Cette table lit l’historique et ne réajuste pas.
2. Sélectionnez un candidat pour les diagnostics complets.
3. Consultez le bilan des critères OLS et les vérifications en attente. Comparez les mesures prédites et les résidus des deux méthodes. Sous **Population de la matrice de Pearson**, examinez **Entraînement** puis **Validation**. La matrice d’ensemble est descriptive. Sous **Références des drapeaux avant filtrage**, vérifiez les limites et les périodes utilisées. Le rapport HTML autonome et le classeur XLSX contiennent ces informations et les trois matrices, quel que soit le choix à l’écran.
4. Ouvrez **Quels termes X tester au retrait ?** et choisissez OLS ou PLS. Le tableau indique pour chaque terme son coefficient normalisé absolu et, pour PLS, son IVP. Pour essayer un retrait, revenez dans **Modèles OLS et PLS → Termes X** et ajustez un nouveau candidat. Gardez la même cible, les mêmes filtres et les mêmes périodes. Vérifiez que les deux candidats ont utilisé les mêmes observations avant de comparer leurs erreurs.

## Analyse en composantes principales

1. Ouvrez **Analyse multivariée** et choisissez l’analyse à étudier. Pour une nouvelle source Excel, importez le classeur et sélectionnez la feuille. **Importer un classeur du dossier data/** donne accès aux classeurs déjà placés dans ce dossier.
2. Sous **Espace de l’analyse → Feuilles**, ouvrez une feuille **ACP** ou créez-la avec **Nouvelle feuille** pour projeter les mesures de l’analyse active. PlantMV présélectionne la feuille `Data` lorsqu’elle existe.
3. Sélectionnez les colonnes numériques à projeter. Sous **Couleur des observations**, choisissez
   **Par groupe** pour retrouver les styles enregistrés ou **Par valeur de variable** pour
   comparer les mesures d’une colonne numérique. Dans ce cas, choisissez la **Variable de
   coloration**. Elle peut aussi être extérieure aux variables retenues pour l’ACP.
4. Comparez les deux graphiques. Les scores positionnent les observations et les coefficients
   positionnent les variables. Les axes indiquent la variance expliquée par chaque composante.

Le calcul centre et réduit les variables sélectionnées et utilise leurs observations complètes
avec des valeurs finies. L’ellipse est délimitée par le 95e percentile des distances des scores
standardisés. Elle apparaît lorsque la projection comporte deux dimensions de variance non nulle.

#### Choisir le nombre de composantes et comparer R² et Q²

1. Dans **Composer la feuille**, sous **Projections et validation ACP**, cochez **Résumé du modèle ACP (R² et Q²)**, puis cliquez sur **Appliquer à la feuille**.
2. Ouvrez **Modèle ACP de la feuille**, choisissez les **Mesures du modèle ACP**, réglez le **Nombre de composantes retenues** et cliquez sur **Ajuster le modèle ACP**. Les graphiques ACP de cette feuille utilisent le même modèle. La feuille conserve le nombre choisi à sa réouverture.

![Réglage du nombre de composantes et bouton Ajuster le modèle ACP dans une feuille.](images/acp-nombre-composantes.png)

3. Lisez les barres par paire. Par exemple, **CP 3** décrit le modèle qui utilise CP1, CP2 et CP3 ensemble. **R²** indique le pourcentage de variance expliquée sur les observations d’apprentissage. **Q²** évalue dans quelle mesure les autres variables permettent de reconstruire une mesure masquée sur des observations tenues à l’écart.
4. Comparez les gains successifs. Sur l’exemple simulé ci-dessous, R² atteint presque 100 % dès CP3 et Q² diminue avec CP4. Les données de validation sont ici mieux reconstruites avec trois composantes qu’avec quatre. Un Q² négatif signifie que la moyenne d’apprentissage reconstruit mieux la mesure. La barre Q² est absente quand le calcul est indéterminé.

![Résumé du modèle ACP sur dix mesures simulées, avec R² et Q² pour une à cinq composantes.](images/acp-resume-r2-q2.png)

#### Régler les axes de la projection des variables

La vue initiale centre les deux axes sur zéro et montre toutes les variables retenues. Une variable à droite de la croix a un coefficient positif sur la composante horizontale. Au-dessus de la croix, son coefficient est positif sur la composante verticale. Un quadrant vide indique qu’aucune variable affichée ne présente cette combinaison de signes.

![Projection de trois variables simulées sur CP1 et CP2 avec les axes centrés sur zéro.](images/acp-quadrants-loadings.png)

1. Sous **Projection des variables (loadings)**, ouvrez **Bornes des axes**. Dans **Diagnostics ACP**, ce panneau se trouve sous **Projections et validation** et utilise les composantes retenues pour les axes horizontal et vertical.
2. Pour distinguer des coefficients proches sur CP1, saisissez ses bornes dans **CP1 minimum** et **CP1 maximum**. L’exemple ci-dessous affiche CP1 de 0,285 à 0,360 avec des données simulées. Les champs de CP2 contrôlent la plage verticale indépendamment. Une borne vide utilise une limite automatique.
3. Survolez un point pour lire ses deux coefficients. **Réinitialiser CP1** ou **Réinitialiser CP2** rétablit la plage initiale de l’axe correspondant. La feuille retrouve ses bornes à la réouverture. Dans **Diagnostics ACP**, chaque paire de composantes possède ses propres réglages.

![Bornes indépendantes de CP1 et CP2 dans la projection des variables sur données simulées.](images/acp-bornes-axes.png)

#### Retrouver une sélection du score plot dans les mesures de la chaudière

1. Dans une même analyse de `Chaudiere-BLRB-Detection.xlsx`, feuille Excel `Data`, créez deux feuilles de travail, une **ACP** et une **Série temporelle détaillée**. Choisissez **Brutes**. Pour l’ACP, sélectionnez `FIC_LiqueurNoire`, `FIC_vapeur`, `FIC_air1`, `FIC_air2` et `FIC_air3`. Avec les 12 139 relevés du classeur fourni, CP1 explique **58,7 %** de la variance de ces cinq débits et CP2 **26,2 %**. Les coordonnées d’un point donnent ses scores sur ces axes. Les pourcentages décrivent la variance du jeu de données.
2. Choisissez **Couleur des observations → Par groupe**. Dans **Projection des observations (scores)**, choisissez le lasso dans la barre du graphique et entourez un petit ensemble de points. Pour un repère reproductible, les relevés entre 1 et 2 sur chacun des deux axes comprennent celui du **1ᵉʳ juin 2015 à 21 h 50**. Le panneau **Sélection et groupes** s’ouvre. Dans **Nom du nouveau groupe**, PlantMV propose le premier nom numéroté disponible, comme « Groupe 1 ». Vous pouvez l’enregistrer tel quel. Pour cet exercice, remplacez-le par « Zone des scores », choisissez une couleur bleue et le symbole **Losange**, puis cliquez sur **Enregistrer le groupe**.

![Nom Groupe 1 proposé pour enregistrer une sélection dans les scores ACP.](images/nouveau-groupe-nom-propose.png)
3. Sous la projection des observations, cliquez sur **Créer une grille pour examiner les groupes**. Si une grille existe déjà, le bouton **Ouvrir la grille « nom »** reprend la première grille de l’analyse et indique son nom. Vous pouvez aussi choisir une série temporelle dans **Feuille active** ou créer une autre **Grille des variables** avec **Nouvelle feuille**. Sélectionnez `Time` comme horodatage, ajoutez `FIC_air3` aux **Variables à tracer** et choisissez le tracé **Points**. Affichez le 1ᵉʳ juin au soir. Si votre lasso contenait le relevé de 21 h 50, un losange bleu identifie cette même observation, dont le débit d’air vaut environ **214,35 m³/min**. Ce losange garde aussi son style dans une superposition.
4. Faites le parcours inverse sur la série de `FIC_air3`. Entourez au lasso des points d’une autre période, enregistrez-les dans un groupe « Période à vérifier » et choisissez un **Triangle** d’une autre couleur. Rouvrez la feuille **ACP**. Les triangles identifient les observations de ce groupe qui ont un score. Dans **Contributions au score moyen**, sélectionnez le groupe pour consulter la contribution signée de chaque débit à son score moyen sur CP1 et sur CP2.

Pour examiner le débit dans les scores, passez de **Par groupe** à **Par valeur de variable** et choisissez `FIC_air3` sous **Variable de coloration**. L’échelle continue va des débits les plus faibles aux plus élevés, en m³/min dans ce classeur. Elle colore aussi les points des groupes. Le nom dans la légende, le symbole et la taille du marqueur permettent toujours d’identifier chaque groupe. Revenir à **Par groupe** rétablit ses couleurs et conserve la sélection. Ces couleurs décrivent soit un groupe que vous avez défini, soit une valeur de débit. Pour qualifier le fonctionnement de normal ou d’anormal, vérifiez les mesures, les conditions d’exploitation et les limites de référence pertinentes.

![Mêmes observations synthétiques sur CP1 et CP2, colorées par groupe à gauche et selon le débit FIC_air3 à droite.](images/acp-coloration.png)

![Les 26 losanges orange et les 17 carrés verts de ces deux groupes sur quatre séries temporelles du même jeu de données simulées.](images/acp-groupes-series.png)

Le lasso sélectionne les mêmes observations de la feuille source dans les graphiques de l’analyse. Vous pouvez les examiner dans l’autre vue dès la sélection ou enregistrer le groupe pour le retrouver à la réouverture. L’ACP projette les lignes de l’étape choisie qui ont une valeur finie pour chacune des variables du modèle. Les filtres d’affichage peuvent masquer des scores déjà calculés. La série temporelle affiche les lignes visibles qui ont un horodatage et une mesure valides dans la période choisie. Si un point semble manquer, vérifiez la période, les groupes masqués, les filtres et les mesures requises par l’ACP.


## Mener une investigation avec les diagnostics ACP

Dans **Exercices de formation → Fonctions de PlantMV**, choisissez **Mener une investigation avec les diagnostics ACP** et cliquez sur **Ouvrir dans l’atelier de formation**. Le fichier synthétique fourni contient 520 observations, six mesures numériques, une colonne de lot et un horodatage. Vous pouvez aussi importer `examples/fixtures/diagnostics_acp.csv` dans un projet à vous.

1. Dans **Diagnostics ACP**, ouvrez **Définir un ensemble par période ou catégorie**. Cochez **Définir un ensemble d’observations**, choisissez **Catégorie**, puis la colonne **Ensemble**. Sous **Valeurs incluses**, sélectionnez **Apprentissage** et cliquez sur **Ajouter aux choix d’ensembles**. Répétez séparément pour **Calibration**, **Validation** et **Analyse**.
2. Dans **Mesures du modèle ACP**, retenez **X01** à **X06** et **1** composante. Dans **Observations d’apprentissage**, choisissez l’ensemble **Apprentissage**. Dépliez **Ensembles de calibration, de validation et d’analyse** et assignez respectivement **Calibration**, **Validation** et **Analyse**. Cliquez sur **Ajuster le modèle ACP**. Choisissez **Horodatage** dans **Repère des observations** pour lire les heures des relevés. Les 160 lignes d’apprentissage fixent le centrage, les échelles et la direction de la composante. Les 96 lignes de calibration fixent les seuils. Les 96 lignes de validation servent à vérifier leur comportement sur un autre échantillon.
3. Dans **Indicateurs T² et SPE**, conservez le seuil de 95 %. Vous devriez lire environ **1,78343** pour T² et **0,017584** pour SPE. Sur les 168 lignes de l’ensemble **Analyse**, 167 sont évaluables. Dans le diagramme combiné, choisissez la région de dépassement du SPE seul et cliquez sur **Sélectionner les observations de cette région**. Pour suivre ces mêmes lignes sur plusieurs feuilles, ouvrez **Sélection et groupes** et enregistrez le groupe avec le nom proposé ou celui de votre choix.

![Deux limites et répartition des observations du jeu synthétique dans les quatre régions T² et SPE.](images/acp-regions-seuils.png)

4. Ouvrez **Inspecteur d’observations**. Choisissez une observation de la sélection, relevez son rang percentile et les variables qui contribuent le plus au SPE. Cliquez sur la ligne d’une variable dans le tableau pour examiner sa série ou sa distribution. Dans **Contributions et mesures**, comparez le profil de la **Sélection active** à la **Référence du modèle**. Le résidu signé indique le sens de l’écart. La contribution au SPE mesure son importance au carré.

![Mesures, reconstructions et contributions d’une observation dans l’inspecteur ACP.](images/acp-inspecteur.png)

Pour comparer la direction du déplacement de deux groupes, choisissez-les sous **Profil à examiner** et **Profil de comparaison**. Sous **Question à examiner**, choisissez **T² signé**. Sous **Classement des barres**, choisissez **Valeur ascendante** ou **Valeur descendante**. Les variables suivent la valeur moyenne du premier groupe et chaque paire de barres compare les deux groupes pour la même variable.

![Deux profils de groupe avec les contributions T² signées classées par valeur ascendante.](images/acp-contributions-tri-signe.png)

5. Sous **Reconstruction des mesures**, sélectionnez une variable et alternez entre **Reconstruction ACP classique** et **Estimation à partir des autres variables**. Comparez mesure et estimation sur le même repère. Consultez l’erreur obtenue sur la validation pour juger de la précision habituelle de cette estimation.

![Reconstruction d’une mesure masquée à partir des autres mesures du jeu synthétique.](images/acp-reconstruction-masquee.png)

6. Dans **Épisodes et dérives**, choisissez **Carte des contributions** pour suivre les variables impliquées au fil des observations. Dans la vue des épisodes, indiquez la colonne **Campagne** et un écart temporel maximal adapté à votre acquisition. Dans **Groupes et régimes**, choisissez **Profils de deux ensembles** pour comparer les mesures entre deux conditions, ou **Conditions historiques comparables** pour chercher des observations qui satisfont vos contraintes.

![Carte des contributions individuelles au fil des observations.](images/acp-carte-contributions.png)

7. Dans **Rapport d’investigation**, choisissez les observations à consigner, saisissez le titre et vos hypothèses, puis cliquez sur **Enregistrer l’investigation**. **Investigations enregistrées** permet de télécharger le rapport HTML autonome ou l’archive ZIP des résultats et du modèle. Pour joindre le biplot, le Pareto ou une autre vue, cliquez d’abord sur **Joindre les graphiques et tableaux à une investigation** dans cette vue. Les numéros affichés à l’écran et dans les CSV commencent à 1. Les identifiants internes du manifeste JSON commencent à 0.

Le sélecteur **Choisir une analyse selon l’objectif** ouvre directement le graphique ou l’outil adapté à la question. Les observations sélectionnées conservent leurs identifiants. Sur une autre feuille de l’analyse, **Ouvrir l’inspecteur ACP pour la sélection** reprend l’étape de préparation affichée. Si aucune feuille de diagnostic n’existe, PlantMV en crée une.

**Obtenir les coefficients et les seuils depuis Surveillance.**

1. Dans **Surveillance**, choisissez **SPE** ou **T²**. Dans **Ajuster ou transférer une ACP**, cliquez sur **Ouvrir les réglages ACP**. PlantMV ouvre une feuille ACP de l’analyse active ou crée une feuille **Diagnostics ACP** s’il en faut une.

![Bouton Ouvrir les réglages ACP et étapes pour un premier transfert.](images/espace-surveillance-ouvrir-acp.png)

2. Dans une feuille composée, ouvrez **Modèle ACP de la feuille**. Choisissez les **Mesures du modèle ACP** et les **Observations d’apprentissage**, puis cliquez sur **Ajuster le modèle ACP**.
3. Dépliez **Transférer le modèle à la surveillance**, cliquez sur **Utiliser pour la surveillance**, puis sur **Ouvrir Surveillance**. Choisissez **SPE** ou **T²** puis **ACP transférée** sous **Modèle ACP de l’analyse**. Le code Python contient les moyennes, les échelles, les coefficients et, quand il est disponible, le seuil de l’indicateur choisi.

![Deux actions de la feuille ACP pour transférer le modèle puis ouvrir Surveillance.](images/acp-transfert-surveillance.png)

Pour retrouver le modèle dans une autre session, dépliez **Enregistrer l’analyse ACP dans le projet**, donnez-lui un nom, puis cliquez sur **Enregistrer l’analyse ACP**. Vous retrouverez le modèle sous **Modèle ACP de l’analyse** dans **Surveillance** et sous **Bibliothèque des analyses ACP** dans la feuille, en reprenant la même analyse et la même source.

**Appliquer une formule à une observation.** Choisissez SPE pour une combinaison de mesures mal reconstruite, ou T² pour un déplacement dans les composantes retenues. Relevez le seuil et sa calibration. Cliquez sur **Télécharger la formule Python**, importez la fonction dans votre environnement NumPy et appelez `surveiller(observation)` avec un dictionnaire dont les clés sont les noms de variables du modèle. Fournissez les mesures avec les unités et les transformations de l’apprentissage. La fonction renvoie la valeur et le dépassement. Un résultat indéterminé demande de vérifier les entrées ou la disponibilité du seuil.

![Espace Surveillance avec la formule de Hotelling et le seuil de calibration d’une ACP simulée.](images/espace-surveillance-formule.png)

Pour surveiller directement une pression ou une température, choisissez **Mesure individuelle** et renseignez une ou deux limites de procédé. **Résidu de prédiction** exprime l’écart entre une mesure et la valeur attendue au même instant. Pour une consommation, un résidu positif traduit un dépassement de la consommation prévue dans ces conditions.

## Séries temporelles

1. Dans **Analyse multivariée**, cliquez sur la carte de votre analyse. Sous **Feuilles**, ouvrez une feuille de série temporelle avec **Feuille active** ou créez une **Série temporelle détaillée** avec **Nouvelle feuille**. Sous **Variables et horodatage**, choisissez la colonne de temps. Pour le classeur de la chaudière BLRB, utilisez `Time` dans la feuille `Data`.
2. Dans **Variables à tracer**, choisissez les mesures à examiner, ou utilisez **Toutes les variables**. Le catalogue indique l’unité documentée, le nombre de mesures et les dates du premier et du dernier relevé de chaque variable.
3. Repérez l’intervalle voulu dans **Période affichée**. L’aperçu montre la variable sur toute la chronologie. Cliquez au début de l’intervalle et faites glisser la souris jusqu’à la fin pour le surligner. Déplacez ensuite la poignée verticale **Début** ou **Fin** pour affiner une borne. Au clavier, atteignez la poignée avec la touche de tabulation et déplacez-la avec les flèches. Pour entrer une date et une heure précises, ouvrez **Saisir les dates et heures**. L’aperçu et les calendriers règlent le même intervalle pour les trois présentations, l’histogramme et le tableau statistique. **Toute la période** rétablit les dates extrêmes du fichier.
4. Sous **Tracé**, choisissez **Points** pour repérer les relevés individuels ou **Courbes** pour suivre leur évolution. Une cellule manquante interrompt la courbe de la variable concernée.

Quand la source précise un décalage horaire, PlantMV affiche les heures en UTC. Les horodatages sans fuseau conservent l’heure du fichier.

| Présentation | Utilisation |
| --- | --- |
| **Grille des variables** | La grille automatique affiche une mesure par graphique. La grille personnalisée permet de choisir les graphiques visibles et de superposer plusieurs mesures dans chacun. La grille automatique présente jusqu’à six graphiques par page, sur deux colonnes. Choisissez **Ordre de sélection** ou **Ordre alphabétique** sous **Tri de la grille**, puis cliquez sur **Ouvrir le détail** à côté du nom de la variable qui vous intéresse. |
| **Vue détaillée** | Examinez une mesure en grand. **Variable affichée** permet de passer à une autre mesure. Utilisez **Bornes Y** pour rapprocher la vue d’un plateau ou d’une pointe. **Revenir à la grille** restitue la comparaison. |
| **Superposer les variables** | Affichez les mesures sur le graphique **Variables multiples**. Cliquez sur une variable dans la légende pour masquer ou réafficher sa série. Par exemple, un axe commun convient aux puissances mesurée et calculée d’une turbine, toutes deux en MW. |

Les **Bornes Y** règlent l’échelle du graphique. Laissez une borne vide pour la calculer automatiquement. Pour retenir uniquement les observations qui satisfont une condition de valeur, utilisez **Filtres d’affichage de l’analyse**. Pour créer un groupe, tracez un rectangle ou un lasso sur les points du graphique principal et ouvrez **Sélection et groupes**. Le bouton de visibilité d’un groupe dans l’inspecteur agit aussi sur les autres feuilles de cette analyse. En superposition, les marqueurs des groupes gardent leur couleur, leur symbole et leur taille. Pour les observations sans groupe, **Couleur des points → Par variable** distingue chaque mesure et **Par groupe** utilise une couleur commune.

Pour comparer les groupes, ouvrez **Distribution et statistiques**. En **Vue détaillée**, l’histogramme décrit la variable affichée. Si la grille ou la superposition contient plusieurs mesures, choisissez la **Variable à décrire**. Sous **Distribution**, le **Nombre de classes** est réglable de 1 à 250, avec 10 classes au départ. Les groupes utilisent les mêmes limites de classe.

Le tableau **Statistiques de groupes** indique les effectifs, les extrêmes, la moyenne, la médiane, l’écart-type, l’écart médian absolu et la variance. Lorsqu’un groupe a été créé, la ligne **Ensemble des observations** permet de comparer chaque groupe visible à l’ensemble des mesures, y compris les observations **Sans groupe**. Les calculs portent sur les valeurs finies de la période après application des filtres.

### Choisir les graphiques et les courbes d’une grille temporelle

Pour examiner une boucle de vapeur, vous pouvez superposer le débit et la pression dans un graphique, puis suivre la température dans le graphique voisin. Les deux couvrent la même période. Les captures utilisent des mesures simulées.

1. Ouvrez une feuille **Grille des variables** ou ajoutez cet élément dans **Composer la feuille → Séries temporelles et relations entre variables**. Sous **Organisation de la grille**, choisissez **Personnalisée**. Lors du premier passage, chaque variable déjà sélectionnée fournit un graphique de départ. Pour tracer des lignes, choisissez **Courbes** sous **Tracé**.
2. Ouvrez **Configurer les graphiques de la grille**. Dans **Graphique à configurer**, choisissez le premier graphique. Saisissez son **Titre du graphique**, par exemple « Débit et pression », puis sélectionnez vos deux mesures dans **Courbes du graphique**. Chaque graphique peut aussi contenir une seule mesure.
3. Sous **Échelle Y**, choisissez **Axe Y commun** pour comparer des mesures de même unité. Pour le débit et la pression, choisissez **Un axe Y par variable**. Dans cet exemple, le débit se lit à gauche de 15 à 35 t/h et la pression à droite de 4 à 7 bar. Sélectionnez d’abord le débit dans **Courbe à régler** et réglez son côté, ses bornes et sa couleur. Répétez pour la pression. Pour laisser PlantMV recalculer une seule limite de l’axe choisi, cliquez sur **Minimum automatique** ou **Maximum automatique**. L’autre borne conserve son réglage. Sous **Coloration des points**, choisissez **Par variable** pour que les points reprennent la couleur de leur courbe ou **Par groupe** pour retrouver les groupes de l’analyse.
4. Pour garder une vue séparée de la température, choisissez son graphique de départ ou cliquez sur **Ajouter un graphique**. Intitulez-le « Température » et sélectionnez uniquement cette mesure. Dans **Graphiques visibles**, décochez « Température » pour examiner le débit et la pression seuls. Cochez-le de nouveau pour retrouver les deux graphiques avec leurs réglages. Sous **Graphiques par rangée**, choisissez **2** pour les comparer côte à côte ou **1** pour lire chaque axe en pleine largeur.

![Sélection des graphiques visibles et des mesures dans la configuration de la grille temporelle.](images/grille-temporelle-reglages.png)

![Deux graphiques temporels sur données simulées. Le premier superpose le débit et la pression avec une échelle propre à chaque mesure. Le second affiche la température.](images/grille-temporelle-courbes.png)

### Superposer cinq débits de la chaudière

1. Ouvrez `Chaudiere-BLRB-Detection.xlsx`, feuille Excel `Data`. Dans **Nouvelle analyse**, donnez un nom à l’analyse, choisissez **Choisir les variables** et saisissez `FIC` dans **Rechercher par nom**. La recherche trouve `FIC_LiqueurNoire`, `FIC_vapeur`, `FIC_air1`, `FIC_air2` et `FIC_air3`. Cliquez sur **Ajouter les correspondances**, vérifiez les cinq noms dans la sélection, puis cliquez sur **Créer l’analyse**. La colonne de temps `Time` est conservée automatiquement.
2. Cliquez sur **Nouvelle feuille**, nommez-la « Débits chaudière » et choisissez **Superposition de variables**. Après **Créer la feuille**, vérifiez les cinq **Variables à tracer** sous **Variables et horodatage**. Dans une analyse existante, cette même recherche permet aussi d’ajouter les courbes à une sélection en cours. L’ajout conserve les variables déjà tracées.
3. Choisissez **Courbes**, puis **Un axe Y par variable** sous **Échelle Y**. Ouvrez **Réglages des axes Y**. Dans **Variable à régler**, choisissez `FIC_LiqueurNoire` et placez son **Côté** à **Gauche**. Répétez pour `FIC_vapeur` à **Droite**. **Y minimum** et **Y maximum** règlent les bornes de la variable choisie. Conservez également les trois débits d’air dans **Axes gradués visibles** pour voir leurs échelles. Chaque axe porte le nom, l’unité et la couleur de la variable. Masquer les graduations d’une variable laisse sa courbe visible.
4. Pour attribuer une couleur précise à l’une des cinq courbes, ouvrez **Couleurs des courbes**, choisissez la **Variable à recolorer** puis sa **Couleur de la courbe**. **Rétablir la couleur par défaut** rétablit la couleur de cette variable. Les marqueurs de groupe conservent le style enregistré dans l’analyse.
5. Dans les données brutes, le 1ᵉʳ juin 2015 à 0 h, le débit de liqueur noire est d’environ 1 017,1 l/min sur son axe de gauche et la production de vapeur d’environ 134,0 mT/h sur son axe de droite. Les trois débits d’air sont en m³/min. Utilisez l’axe associé à chaque courbe pour comparer les valeurs au même instant.

## Nuage de points X/Y et diagramme de quartiles

Dans une analyse du classeur de chaudière, créez une feuille **Nuage de points X/Y**. Choisissez `FIC_LiqueurNoire` en X et `FIC_air1` en Y. Chaque point est une observation avec deux mesures finies. **Afficher la droite de régression** ajuste Y sur X sur les paires visibles et indique la pente et R². Une sélection au lasso sur le nuage peut devenir un groupe de l’analyse.

Créez ensuite une feuille **Diagramme de quartiles** et choisissez une ou plusieurs mesures. Sous **Comparer selon**, choisissez **Groupes de l’analyse** pour retrouver vos sélections au lasso, ou **Une colonne** pour comparer des catégories de la source. Par exemple, avec `FIC_vapeur` comme mesure et `Equipe` comme colonne de comparaison, vous pouvez afficher côte à côte les équipes A, B, C et D. Pour chaque mesure, les boîtes partagent une échelle. Le trait central indique la médiane et la boîte s’étend du premier au troisième quartile. Les moustaches rejoignent les mesures extrêmes à l’intérieur des seuils de Tukey. Les observations au-delà de ces seuils apparaissent comme des points individuels. Sélectionnez ces points pour retrouver les mêmes observations dans le nuage, les séries temporelles et les scores.

Dans **Tableau des données**, la colonne **Groupe** identifie les membres de chaque groupe parmi les lignes affichées. Reprenez **Grille des variables** et **Toute la période** pour examiner ces observations sur l’ensemble des dates et des mesures retenues dans l’analyse.

## Matrice de corrélation de toutes les variables du projet

1. Dans l’analyse ouverte, cliquez sur **Nouvelle feuille**, donnez-lui un nom et choisissez **Corrélations**. Sous **Variables à comparer**, choisissez **Toutes les variables du projet** pour inclure chaque mesure numérique de la feuille source active. Cette portée est disponible même dans une analyse limitée à deux variables. Les deux autres choix affichent les mesures de l’analyse ou une sélection de celles-ci.
2. La couleur de chaque cellule représente le coefficient de Pearson. Le bleu correspond à une corrélation négative, le blanc à une valeur proche de zéro et le rouge à une corrélation positive. Le gris indique que le coefficient est indéfini, par exemple si une mesure est constante ou que la paire compte moins de deux observations valides. Pour consulter les valeurs exactes de toute la matrice, ouvrez **Tableaux des coefficients et des effectifs**.
3. Cliquez sur une cellule pour afficher le nuage de points des deux variables, leur coefficient et leur nombre de mesures appariées. Vous pouvez aussi choisir **Variable X** et **Variable Y** directement. Par exemple, dans les données brutes du classeur BLRB, `FIC_LiqueurNoire` et `FIC_air1` ont une corrélation de **0,3613** sur **12 139 paires**. **Afficher la droite de régression** ajoute l’ajustement linéaire.
4. Dans **Groupes et période**, choisissez un groupe ou une plage de temps pour recalculer la matrice et le nuage sur les mêmes observations. La feuille conserve la portée, la paire et ces réglages. Un groupe créé depuis le nuage reste disponible dans les autres feuilles de l’analyse.

La matrice du classeur BLRB comprend **33 mesures** et **528 paires distinctes**. Les colonnes `STR`, `Excès d'air` et `AI_NOxChem` contiennent à la fois des nombres et des messages de qualité de l’historien. Le calcul utilise les mesures finies communes à chaque paire. L’horodatage `Time` sert à choisir la période et la catégorie `Equipe` sert aux comparaisons entre équipes.

## Corrélations par variable de référence

1. Ouvrez une feuille **Corrélations**, ou créez-en une avec **Nouvelle feuille → Corrélations**. Sous **Vue des corrélations**, choisissez **Par variable de référence**.
2. Sous **Variables à comparer**, choisissez **Toutes les variables du projet** ou limitez la comparaison aux variables de l’analyse. Choisissez ensuite la **Variable de référence**, par exemple `FIC_vapeur`. Chaque barre représente le coefficient de Pearson entre cette référence et la variable indiquée sous la barre.
3. Pour reproduire la vue EXPLORE, choisissez l’ordre **Croissant** et laissez **Valeur absolue |r|** décochée. Les barres sous zéro indiquent que les deux mesures tendent à varier en sens inverse. Au-dessus de zéro, elles tendent à varier dans le même sens. Une valeur proche de zéro indique un lien linéaire faible. Une référence qui varie est corrélée à elle-même avec **r = 1**.
4. Pour trouver les liens les plus forts dans les deux sens, cochez **Valeur absolue |r|** et choisissez **Décroissant**. La hauteur représente alors la force du lien. La couleur et l’infobulle conservent le signe du coefficient.
5. Cliquez sur une barre pour examiner le **Nuage de points de la paire**, avec la référence en X. Vous pouvez aussi choisir la **Variable comparée** dans la liste. Sous **Groupes et période**, vous pouvez restreindre les observations utilisées par le graphique et le nuage. Le **Tableau des corrélations avec la référence** indique l’effectif de chaque paire, y compris lorsque le coefficient est indéfini et que sa barre est absente.

Pour vérifier le résultat avec le classeur de formation `Chaudiere-BLRB.xlsx`, ouvrez l’onglet `Data`, affichez les données brutes sur toute la période et choisissez `FIC_vapeur` comme référence. Avec toutes les variables du projet et sans filtre, `AIC_oxygene` donne **r = −0,9462** et `TI_Eco-gas In` donne **r = +0,9180**, chacun sur **20 302 paires**. Le tableau contient 33 variables et le graphique affiche les 32 coefficients définis.

![Vue par variable de référence dans PlantMV, avec le classement signé des corrélations de FIC_vapeur sur des données de démonstration synthétiques.](images/correlations-reference.png)

## Statistiques des variables

Ouvrez **Composer la feuille**, cochez **Statistiques de toutes les variables** ou **Statistiques par groupe**, puis cliquez sur **Appliquer à la feuille**. Vous pouvez afficher les deux tableaux sur une même feuille. Le tableau utilise les observations visibles après application de l’étape de préparation et des filtres de l’analyse.

Une nouvelle feuille statistique décrit d’abord toute cette population. Avec des mesures datées, cochez **Limiter à une période**. Sous **Période des statistiques**, choisissez l’**Horodatage des statistiques** et délimitez l’intervalle avec les poignées de l’aperçu ou le calendrier. Dans l’affichage classique de la feuille principale, le tableau reprend la période des séries temporelles. Dans une composition, la période se règle pour chaque élément. Décochez **Limiter à une période** pour inclure toutes les dates qui satisfont les filtres de l’analyse.

Le tableau **Statistiques de toutes les variables** donne une ligne par variable numérique. Dans **Statistiques par groupe**, choisissez les **Groupes à comparer** pour obtenir une ligne par variable et par groupe. Dans **Colonnes affichées**, cochez les indicateurs à comparer. **Compte** dénombre les mesures finies de chaque variable. Une valeur manquante dans une colonne laisse les autres mesures de la ligne disponibles.

- **Premier quartile** (Q1), **Médiane** et **Troisième quartile** (Q3) correspondent aux 25ᵉ, 50ᵉ et 75ᵉ percentiles. **Minimum statistique** et **Maximum statistique** donnent les seuils théoriques de Tukey, respectivement Q1 − 1,5 × (Q3 − Q1) et Q3 + 1,5 × (Q3 − Q1). Comparez ces seuils au **Minimum** et au **Maximum** observés pour repérer une valeur à examiner.
- **Écart-type** et **Variance** utilisent le dénominateur d’échantillon n − 1. L’**Écart médian absolu** est la médiane des écarts absolus à la médiane.
- **Asymétrie** utilise le coefficient de Pearson 3 × (moyenne − médiane) / écart-type. **Aplatissement** donne l’excès d’aplatissement corrigé de Fisher. Il exige au moins quatre mesures et un écart-type positif.
- **Mode** affiche une valeur lorsqu’elle se répète plus souvent que chacune des autres. La cellule reste vide si toutes les valeurs sont uniques ou si plusieurs valeurs sont à égalité en tête.

## Types de feuilles d’EXPLORE et vues correspondantes dans PlantMV

| Type de feuille dans EXPLORE | Où trouver la fonction dans PlantMV |
| --- | --- |
| Générique | **Nouvelle feuille → Composition libre** ouvre une feuille vide. Utilisez **Composer la feuille** pour y réunir des graphiques, des tableaux et des outils. **Synthèse de l’analyse** permet de conserver les commentaires. |
| Variables, Variables d’analyse | Une feuille de type **Catalogue des variables** décrit les colonnes et les observations visibles. **Analyses → Variables de l’analyse** définit les colonnes retenues pour cette analyse. |
| Variable, Variables multiples | Dans **Composer la feuille**, cochez **Série temporelle détaillée**, **Grille des variables** ou **Superposition de variables**. |
| Corrélations | **Corrélations** affiche la matrice de Pearson ou les coefficients classés par rapport à une variable de référence. Cliquez sur une cellule ou une barre pour ouvrir le nuage X/Y correspondant. |
| Analyse de délai | Sous **Prétraitement → Autres transformations**, activez **Analyser les corrélations par décalage temporel** pour tracer la corrélation selon le retard entre deux mesures. L’opération **Décalage temporel** permet ensuite de créer une variable décalée du délai choisi. |
| Diagramme de quartiles | **Diagramme de quartiles** compare les médianes, les quartiles, les moustaches et les valeurs atypiques par variable et par groupe. |
| Distributions | Cochez **Distribution** pour tracer un histogramme et régler le **Nombre de classes**. |
| Résumé du modèle | Dans **Diagnostics ACP → Projections et validation**, examinez la variance expliquée et les résultats de validation par composante. Après un ajustement prédictif, **Modélisation prédictive** permet de comparer les erreurs sur les observations réservées à la validation. |
| Scores, Loadings | Cochez **Projection des observations (scores)** et **Projection des variables (loadings)**. Les contrôles des axes permettent de choisir les composantes de chaque graphique. |
| Indicateur T², Indicateur SPE | Cochez **Indicateur T² de Hotelling** ou **Indicateur SPE** pour examiner un indicateur par observation. **Indicateurs T² et SPE** montre aussi leur relation et les dépassements conjoints. **Surveillance** fournit leurs formules et les seuils du modèle pour évaluer une observation. |
| Contributions | **Diagnostics ACP → Contributions et mesures** compare les contributions des variables pour une observation ou un groupe. |
| Projection double | Cochez **Biplot des observations et des variables** pour examiner les scores et les directions des variables dans le même plan. |
| Coefficients de régression, IVP | Après un ajustement PSL dans **Modélisation prédictive**, examinez les coefficients normalisés et l’importance des variables en projection. **Coefficients physiques et loadings PSL** donne également les coefficients en unités physiques. |
| Prédiction | Dans **Modélisation prédictive**, estimez la sortie à partir des autres mesures ou prévoyez sa trajectoire à partir de son historique. Comparez le résultat aux valeurs mesurées. |
| Matrice des corrélations | Dans **Corrélations**, choisissez **Toutes les variables du projet** pour obtenir la matrice complète. **Synthèse** permet aussi de comparer les corrélations de Pearson avant et après préparation. |
| Statistiques de groupes, Statistiques | Cochez **Statistiques par groupe** pour comparer les groupes et **Statistiques de toutes les variables** pour décrire la population filtrée. |
| Données des variables | Créez une feuille de type **Tableau des données**. Sous **Données de l’analyse**, le tableau présente toutes les observations visibles de l’étape de préparation et des colonnes retenues. |
| Résultats des modèles | **Diagnostics ACP** donne les résultats du modèle ACP. **Modélisation prédictive** permet de télécharger les mesures, prédictions et résidus par observation. **Analyse énergétique → Résultats et export** fournit le rapport et le classeur des candidats énergétiques. |

## Groupes et filtres communs aux vues d’une analyse

1. Sur une série temporelle ou dans **Projection des observations (scores)**, cliquez sur un point ou
   utilisez le rectangle ou le lasso de la barre du graphique.
2. Dans **Sélection et groupes**, vous pouvez saisir le nom avant ou après la sélection des points.
   Pendant la session, vous retrouvez le nom saisi si vous ajustez le lasso ou consultez une autre
   feuille de travail, puis revenez à la même analyse et à la même source. Choisissez la couleur,
   le symbole et la taille.
3. Si **Observations déjà dans un groupe** apparaît, choisissez **Déplacer les points vers ce groupe**
   pour retirer les points sélectionnés de leurs autres groupes. Choisissez **Ajouter les points et
   conserver leurs groupes actuels** pour conserver les appartenances existantes et y ajouter ce
   groupe. Cliquez sur **Enregistrer le groupe**. Vous retrouvez le même choix si vous cochez
   **Ajouter la sélection à ce groupe** lors de la modification d’un groupe existant.
4. Dans l’espace **Feuilles**, ouvrez **Filtres d’affichage de l’analyse**. Sous **Groupes masqués**, un point commun reste visible tant qu’au moins un de ses groupes est affiché. Utilisez **Afficher uniquement la sélection** pour isoler les points choisis, ou **Variables à filtrer par valeur** pour indiquer un minimum ou un maximum. Les bornes sont incluses. Une valeur manquante pour une mesure filtrée écarte la ligne. Les critères actifs s’appliquent ensemble. Comparez l’effectif visible à celui qui précède les filtres. Une série ou un tableau statistique peut encore retenir moins de mesures selon la période affichée et les valeurs manquantes. L’ACP simple conserve son ajustement sur toutes les lignes complètes de son étape, même lorsqu’un filtre masque certains scores.
5. Dans l’ACP, ouvrez **Contributions au score moyen** et choisissez un groupe ou la sélection
   active. Les contributions signées d’un axe s’additionnent pour donner son score moyen.

![Choix d’affectation pour un point déjà groupé, avec une sélection sur des données simulées.](images/affectation-groupes.png)

Dans un graphique coloré **Par groupe**, les marqueurs d’un point commun se superposent et l’infobulle liste ses groupes. Dans **Tableau des données**, la colonne **Groupe** liste aussi les appartenances sur la même ligne. Un point commun compte dans les statistiques de chacun de ses groupes. Les statistiques sur l’ensemble des observations et les corrélations calculées sur plusieurs groupes comptent ce point une seule fois.

![Exemple simulé où la borne FIC_air1 ≤ 30 affiche 17 des 144 observations.](images/filtres-analyse.png)

Cliquez sur **Réinitialiser les filtres** pour retirer les critères d’affichage de l’analyse. Les groupes, la sélection de points, les rognages et les réglages propres à la feuille (période, axes) restent disponibles. Pour modifier les valeurs utilisées dans le modèle, ouvrez **Prétraitement**. Un rognage retire des lignes ou masque des cellules. Un lissage transforme une mesure à partir de ses observations précédentes.

À la réouverture de l’analyse, ses groupes et ses filtres sont disponibles dans le projet.
Une même observation peut apparaître dans une seule des deux vues si l’autre utilise une période
différente ou une variable manquante sur cette ligne.

#### Supprimer un groupe

1. Dans **Séries temporelles** ou **ACP**, ouvrez **Sélection et groupes** et choisissez le nom dans **Groupe à modifier**.
2. Cliquez sur **Supprimer le groupe**, puis sur **Confirmer la suppression**. Le groupe disparaît de toutes les feuilles de l’analyse. Chaque observation conserve ses autres appartenances et devient **Sans groupe** si celle-ci était sa seule appartenance. Les rognages créés à partir de ce groupe continuent de s’appliquer selon leur état dans **Prétraitement → Rognage**.

![Confirmation de la suppression du groupe Vapeur stable dans une analyse sur données simulées.](images/supprimer-groupe.png)

## Prétraitement et comparaison des données

Les étapes de préparation appartiennent à l’analyse. Ses feuilles partagent les règles de rognage, tandis que chacune peut afficher un état différent des données. Choisissez **Préparées** pour rejouer, dans l’ordre enregistré, toutes les transformations et uniquement les rognages actifs. PlantMV recalcule les graphiques et l’ACP de la feuille sur les données ainsi obtenues. Les captures ci-dessous proviennent d’une analyse PlantMV de 144 relevés synthétiques. Son ACP à quatre variables compte 140 observations complètes avant rognage.

#### Retirer les lignes d’une sélection ou d’un groupe

Dans **Prétraitement → Rognage**, choisissez **Bornes fixes**, une variable et au moins une limite. Validez la saisie de la limite avec Entrée. **Aperçu du rognage** montre en orange les points concernés et en bleu les points conservés. Les lignes pointillées indiquent les limites. Une valeur égale à une limite est conservée. **Données concernées** présente les valeurs à cette étape et le numéro de chaque observation source. Vérifiez les effectifs avant de saisir le motif et de cliquer sur **Ajouter les bornes fixes**.

![Aperçu des observations qui seraient retirées pour un débit inférieur à 120 l/min sur des données simulées.](images/apercu-rognage-bornes.png)

Le même aperçu est disponible pour une sélection et pour un ou plusieurs groupes. En mode de masquage, le tableau montre les colonnes ciblées. Les cellules déjà vides ne sont pas comptées et les lignes restent disponibles pour les autres variables.

1. Dans une série temporelle ou la projection des observations de l’ACP, choisissez le rectangle ou le lasso et entourez les points à examiner. Pour les garder comme groupe, ouvrez **Sélection et groupes**, vérifiez le nom proposé et cliquez sur **Enregistrer le groupe**. Notez le nombre d’observations.
2. Sous **Espace de l’analyse**, choisissez **Prétraitement**, puis sélectionnez **Rognage** dans **Rubrique de prétraitement**. Dans **Opération**, choisissez **Rognage de la sélection** pour agir sur les points actuellement sélectionnés. Pour utiliser un groupe enregistré, choisissez **Rognage par groupe**, puis son nom dans **Groupes à rogner**. La règle mémorise les numéros de ligne source à sa création, y compris les membres du groupe masqués par un filtre d’affichage. Le groupe peut ensuite évoluer indépendamment.
3. Sous **Traitement des observations**, choisissez **Retirer les lignes entières**. Vérifiez le nombre de lignes ciblées et le nombre encore présentes. Renseignez le **Motif du rognage** et cliquez sur **Ajouter le rognage**. Dans l’exemple, retirer les 26 lignes du groupe « Débit vapeur élevé » laisse 118 des 144 observations et ramène l’effectif de l’ACP de 140 à 114.

![Rognage par groupe dans PlantMV avec le groupe Débit vapeur élevé, la cible en lignes entières et le motif.](images/rognage-groupe.png)

#### Masquer des cellules et gérer les règles enregistrées

1. Cliquez sur **Revenir à la feuille**. Dans la série de `FIC_air1`, sélectionnez au rectangle les relevés à vérifier. Revenez dans **Prétraitement → Rognage** et choisissez **Rognage de la sélection → Masquer les cellules de certaines variables**, puis indiquez les **Variables à masquer**. Dans l’exemple, le rectangle cible 17 observations et les variables choisies sont `FIC_air1` et `FIC_air3`. Entrez le motif et validez. Ces 17 lignes restent dans les données préparées avec leurs mesures sur les autres variables.
![Sélection au rectangle sur le graphique et formulaire Rognage de la sélection avec ses variables, son motif et le bouton d’ajout.](images/rognage-selection.png)

2. Chaque combinaison d’origine et de variable donne une règle distincte. Ouvrez **Historique des étapes** pour lire les **Observations retirées**, les **Valeurs masquées** et le motif. Le groupe vapeur correspond au premier rognage. Les deux variables masquées donnent les deuxième et troisième rognages, chacun portant sur 17 cellules des mêmes lignes. L’ACP sur les quatre variables compte alors 97 observations complètes parmi les 118 lignes préparées. Les 21 autres comprennent quatre relevés déjà incomplets au départ et les 17 relevés masqués sur les deux variables.
3. Dans **Rognages enregistrés → Rognage à modifier**, repérez la règle par son étape, son état, son origine, sa cible et son motif. **Désactiver le rognage** conserve la règle à sa place en état **inactif**. **Réactiver le rognage** rétablit son effet. **Supprimer ce rognage** retire uniquement la règle choisie. Les étapes suivantes sont recalculées dans l’ordre. Dans l’exemple, désactiver le premier rognage fait passer l’ACP de 97 à 123 scores. Le réactiver ramène l’effectif à 97. Réafficher seulement les cellules de `FIC_air1` laisse 97 scores, car `FIC_air3` manque encore sur les mêmes 17 observations.

![Rognages enregistrés dans PlantMV avec la règle choisie et les commandes pour la désactiver ou la supprimer.](images/rognage-regles.png)

#### Choisir l’état utilisé par l’ACP

Cliquez sur **Revenir à la feuille**, puis ouvrez la feuille **ACP** dans **Feuille active**. Réglez **Données à afficher** selon la comparaison voulue.

| Choix | Données utilisées |
| --- | --- |
| **Brutes** | La feuille source avant toute étape. |
| **Étape intermédiaire** | Les opérations jusqu’à l’**Étape de préparation à analyser** incluse, dans leur ordre d’enregistrement. Les rognages inactifs sont ignorés. |
| **Après le dernier rognage actif** | Les opérations jusqu’au dernier rognage actif, y compris les transformations qui le précèdent. Si toutes les règles sont désactivées, la feuille affiche les données brutes. |
| **Préparées** | Toutes les transformations et uniquement les rognages actifs, dans l’ordre enregistré. Les graphiques et l’ACP sont recalculés sur ce résultat, y compris après un calcul ou un lissage placé en dernier. |

![Choix du premier rognage intermédiaire, puis du dernier rognage actif avec 97 observations analysées par l’ACP.](images/rognage-etape-acp.png)

Ouvrez **Opérations incluses dans cette feuille** pour lire l’état de chaque étape. **Appliquée** indique une opération exécutée. Elle peut retirer zéro ligne si un rognage précédent a déjà exclu toutes les observations ciblées. **Désactivée** indique une règle ignorée dans la partie sélectionnée et **Après l’étape choisie** une opération située au-delà de l’étape affichée. Les effectifs au-dessus du tableau distinguent les lignes source, les lignes après prétraitement et les lignes visibles après application des filtres communs.

Dans l’exemple illustré, une quatrième étape calcule « Rapport vapeur sur air primaire » (`FIC_steam / FIC_air1`). **Après le dernier rognage actif** s’arrête à l’étape 3 et **Préparées** inclut aussi cette nouvelle variable.

Pour étudier **les trois premiers rognages** quand une quatrième règle ou une transformation suit, sélectionnez **Étape intermédiaire**, puis l’étape correspondant au troisième rognage. Par exemple, une variable calculée entre les rognages 1 et 2 place le rognage 3 à l’étape 4. L’ACP utilise alors les données après l’étape 4. Si vous supprimez un rognage antérieur, cette feuille conserve l’opération choisie et actualise son numéro. Si vous supprimez l’opération choisie, la feuille revient aux données brutes et vous en informe. Le parcours **Formation EXPLORE dans PlantMV → Prétraitement de la chaudière** donne les effectifs à vérifier sur le classeur BLRB.

Les **Filtres d’affichage de l’analyse** règlent les observations visibles. Dans l’ACP simple, masquer un groupe à l’écran conserve les scores calculés. À l’inverse, un rognage actif de lignes ou de cellules peut modifier les observations complètes et les composantes de l’ACP. Dans **Synthèse**, **Brutes** affiche la matrice de Pearson de la source. Choisissez une étape pour comparer côte à côte la matrice brute et celle de cette étape. Les matrices utilisent les observations avant les filtres d’affichage et indiquent le nombre de paires valides pour chaque coefficient. Les autres graphiques de la feuille utilisent également l’étape choisie.

## Lisser une mesure et comparer l’aperçu

Le lissage permet d’examiner une tendance lorsque les relevés successifs fluctuent. Il transforme une variable dans les données préparées de l’analyse. Pour masquer provisoirement des observations dans les graphiques, utilisez les **Filtres d’affichage de l’analyse**. Pour écarter des lignes ou des cellules du calcul, utilisez un **Rognage**.

1. Ouvrez l’analyse qui contient la mesure et son horodatage. Sous **Espace de l’analyse**, choisissez **Prétraitement**, puis **Lissage** dans **Rubrique de prétraitement**. Sélectionnez la **Variable à lisser** et l’**Horodatage du lissage**.
2. Choisissez une **Méthode de lissage** et réglez la **Fenêtre de lissage (observations)** avec le curseur ou saisissez le nombre dans **Fenêtre exacte**. Une fenêtre de trois utilise la mesure courante et jusqu’à deux mesures antérieures, dans l’ordre des dates.

| Méthode | Calcul et effet du réglage |
| --- | --- |
| **EWMA** | La moyenne exponentielle repart de la première valeur de la fenêtre. À chaque relevé suivant, elle combine ce relevé avec la moyenne précédente. Augmenter le **Poids de la dernière valeur** rapproche le résultat du relevé courant. Avec un poids de 1, le résultat suit exactement la mesure. |
| **Moyenne mobile** | Chaque observation de la fenêtre a le même poids. Une hausse isolée influence la moyenne tant qu’elle reste dans la fenêtre. |
| **Médiane mobile** | Le résultat est la valeur centrale des observations de la fenêtre ordonnées par grandeur, ou la moyenne des deux valeurs centrales si leur nombre est pair. Une hausse isolée a généralement moins d’effet sur la médiane. |

3. Dans **Aperçu du lissage**, comparez **Entrée** et **Après lissage**. L’entrée tient compte des opérations déjà enregistrées. Déplacez les deux poignées d’**Observations affichées** pour examiner une portion de la chronologie. Déplacez **Observation repère** sur une hausse ou une baisse. Le trait vertical marque la date examinée et la zone teintée montre la partie visible de sa fenêtre de calcul. Sous le graphique, lisez la date, le numéro de la ligne source, les deux valeurs et le nombre de mesures utilisées.
4. Essayez plusieurs méthodes ou plusieurs fenêtres avant de cliquer sur **Enregistrer le lissage**. Ce bouton ajoute une étape sur toutes les lignes retenues, quelle que soit la portion affichée dans l’aperçu. Cliquez sur **Revenir à la feuille** et choisissez **Données à afficher → Préparées** pour voir le résultat dans le graphique ou le modèle. Pour comparer avec l’entrée, choisissez l’étape précédente dans **Étape intermédiaire**, ou **Brutes** si le lissage est la première opération.

![Débit de vapeur simulé à 09 h 28, de 131,954 en entrée à 121,459 après un EWMA de 18 observations avec un poids de 0,20.](images/lissage-ewma.png)

Les trois méthodes utilisent les mesures déjà disponibles au début de la série. Une valeur manquante interrompt la fenêtre. Le calcul reprend au relevé fini suivant, même si la fenêtre contient encore moins d’observations que le nombre demandé. Une ligne écartée par rognage est simplement ignorée. La fenêtre est exprimée en **observations** et sa durée varie si les mesures sont irrégulières.

**Reproduire la comparaison sur la chaudière.** Ouvrez une nouvelle analyse de `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`, avec `Time` et `AIC_oxygene`. Conservez les mesures brutes pour cet essai. Dans l’aperçu, réglez chaque méthode sur une fenêtre de **3 observations** et placez le repère au **1er juin 2015 à 00 h 30**. Les trois mesures d’oxygène, espacées de dix minutes, sont de **1,0092 %**, **1,0502 %** et **1,6374 %**. Comparez les méthodes avant tout enregistrement pour conserver la même entrée.

| Réglage | Oxygène au repère après lissage |
| --- | ---: |
| EWMA avec un poids de 0,25 | 1,1739 % |
| Moyenne mobile | 1,2323 % |
| Médiane mobile | 1,0502 % |

Le parcours **Formation EXPLORE dans PlantMV → Prétraitement de la chaudière** utilise un autre réglage sur cette mesure. Le PDF demande un EWMA de 120 observations avec un poids de 0,01 après application des bornes d’oxygène.

## Régression tabulaire et prévision de séries temporelles

Dans la barre latérale du projet, ouvrez **Modélisation prédictive**. Sous **Quel est votre objectif ?**, choisissez votre usage. **Estimer une mesure actuelle** ouvre le capteur logiciel. **Prévoir une valeur future** ouvre les prévisions à horizon choisi. **Créer un modèle énergétique** donne accès à la préparation et à la validation d’une référence de consommation. **Suivre l’efficacité ou un écart de fonctionnement** ouvre l’évaluation d’une référence saine à charge comparable.

![Choix de l’objectif et guide des méthodes dans l’espace Modélisation prédictive.](images/espace-predictif-objectifs.png)

Pour un capteur logiciel, OLS fournit une équation linéaire, Ridge stabilise ses coefficients et PLS résume les capteurs corrélés. XGBoost ou un réseau neuronal peuvent saisir des relations non linéaires. Comparez leurs erreurs et leur biais sur les mêmes dates de validation. Pour une prévision future, comparez les méthodes à la persistance ou à une référence saisonnière sur chaque horizon.

**Configurer le PSL.** Sous **Variables à prédire (Y)**, les cibles choisies apparaissent en violet. Sous **Variables explicatives (X)**, les prédicteurs sont en bleu. Survolez le **?** du réglage à examiner. Par exemple, **Validation chronologique (%)** réserve les observations les plus récentes pour évaluer le modèle, tandis que **Blocs de validation croisée** règle le calcul de Q² à l’intérieur de la période d’apprentissage.

![Sélection de la cible Énergie et aide du réglage des blocs de validation croisée.](images/predictif-aide-reglages.png)

**Lire les deux graphiques du PSL.** Un coefficient normalisé de −0,4 indique qu’une hausse de X d’un écart-type correspond à une baisse de 0,4 écart-type de la prédiction de Y, les autres entrées étant fixes. L’IVP (VIP) indique le poids de X dans les composantes qui expliquent les sorties. Une IVP élevée peut accompagner un faible coefficient lorsque plusieurs capteurs portent une information commune. Dans un modèle à plusieurs sorties, les coefficients concernent la sortie affichée et l’IVP est commune aux sorties.

![Coefficients normalisés et IVP de trois capteurs pour une consommation simulée.](images/predictif-interpretation-psl.png)

Sur cet exemple simulé, la pression a le coefficient positif le plus élevé et l’IVP la plus forte. Le débit a un coefficient proche de zéro. Pour évaluer son utilité, comparez les erreurs de validation avant et après son retrait.

**Lire le plan des loadings PSL.** Après **Ajuster le modèle**, ouvrez **Coefficients physiques et loadings PSL**. Choisissez deux composantes distinctes. Les cercles bleus représentent les prédicteurs X et les losanges violets les cibles Y. Les axes se croisent à zéro. Dans la capture, Énergie et Pression ont toutes deux un loading positif sur la première composante et négatif sur la seconde. Un quadrant vide signifie qu’aucune variable n’a cette combinaison de signes pour ces deux composantes. Avec une seule composante ajustée, consultez la colonne du tableau.

![Loadings des trois prédicteurs et de la cible Énergie dans le plan des deux composantes PSL.](images/predictif-loadings-xy.png)

**Choisir les prédicteurs à tester au retrait.** Après l’ajustement, ouvrez **Réduire le modèle et comparer**.

![Tableau des prédicteurs de la pompe simulée avec le motif de chaque proposition et le choix des variables conservées.](images/guide-retrait-predicteurs.png)

1. Lisez le motif de chaque proposition. Pour OLS et Ridge, le guide utilise la valeur absolue du coefficient normalisé. Pour PLS, les seuils proposés sont 0,1 pour ce coefficient et 0,8 pour l’IVP. Avec **ET**, le prédicteur doit atteindre les deux seuils pour être conservé. Avec **OU**, atteindre l’un des deux suffit. Vous pouvez ajuster les seuils.
2. Pour XGBoost, examinez le gain que les arbres attribuent au prédicteur. Pour le réseau neuronal, cochez **Évaluer les prédicteurs par permutation**. Une faible hausse de l’erreur lorsque les valeurs du capteur sont mélangées en fait un candidat au retrait. Les deux indicateurs sont calculés sur les données d’apprentissage.
3. Sous **Variables conservées après révision**, essayez d’abord de retirer un seul capteur, surtout si deux capteurs sont corrélés. Le compteur indique sur combien d’observations toutes les entrées retenues sont disponibles. Cliquez sur **Reconstruire le modèle réduit**.
4. Comparez la MAE, la RMSE et le biais sur les mêmes observations de validation, pour chaque sortie. Si le retrait améliore la disponibilité tout en respectant la précision requise pour le procédé, vous pouvez enregistrer le modèle réduit. Si vous avez testé plusieurs retraits sur cette validation, confirmez votre choix sur une autre période.

Pour reproduire les exemples ci-dessous, choisissez **Données à afficher → Brutes** et **Toutes les observations** sous **Observations pour l’ajustement**.

| Question | Parcours | Données utilisées pour une estimation |
| --- | --- | --- |
| Quelle est la valeur de la sortie lorsque je connais les autres mesures au même instant ? | **Estimation tabulaire** | Les variables explicatives X disponibles à cet instant permettent d’estimer la réponse Y. |
| Quelles seront les prochaines valeurs de la mesure à partir de son historique ? | **Prévision chronologique** | Le modèle utilise les valeurs de la cible connues jusqu’à la date de départ de chaque prévision. |

#### Comparer les régressions sur une même période

1. Ouvrez `Distillation.xlsx`, onglet `Données`. Dans l’espace **Modélisation prédictive**, choisissez **Estimation tabulaire**, puis **Comparer les modèles** sous **Objectif**.
2. Choisissez `xD` dans **Variables à prédire (Y)**, puis `DateHeure` dans **Colonne de temps**. Dans **Variables explicatives (X)**, retenez uniquement `Température Top` et `Pression condenseur`. PlantMV écarte `xDcalc`, qui contient l’estimation de l’ancien modèle de distillation.
3. Choisissez **Régression linéaire (OLS)** et **Régression Ridge** dans **Méthodes à comparer**. Ajoutez XGBoost si sa bibliothèque est installée. Réglez **Validation chronologique (%)** sur **20** et cliquez sur **Comparer les estimations**.

- **OLS** ajuste une régression linéaire par moindres carrés. Elle fournit une référence pour lire l’erreur obtenue avec ces deux mesures.
- **Ridge** ajuste une régression linéaire avec une pénalité sur la taille des coefficients. Le réglage **Pénalité Ridge (alpha)** détermine la force de cette pénalité, utile lorsque plusieurs capteurs varient ensemble.
- **XGBoost** ajuste successivement des arbres de décision aux erreurs du modèle. Il peut représenter une relation non linéaire entre les entrées et la sortie.

Comparez les méthodes en conservant les mêmes entrées et les mêmes observations. L’**erreur absolue moyenne (MAE)** décrit l’écart moyen en unités de la cible. La **racine de l’erreur quadratique moyenne (RMSE)** accorde plus de poids aux écarts importants. Sous **Comparaison sur les mêmes observations**, examinez les écarts sur la période réservée à la validation. **Télécharger la comparaison (CSV)** conserve les indicateurs et **Télécharger les prédictions comparées (CSV)** donne les résultats par observation.

![Chaudière simulée, comparaison OLS, Ridge et XGBoost pour estimer le débit de vapeur sur 48 heures de validation.](images/prediction-tabulaire.png)

Sur les 250 relevés horaires du classeur de distillation brut, cette répartition réserve 200 observations à l’apprentissage et les 50 dernières à la validation. Le **13 septembre 2002 à 09 h**, `xD` vaut **27,2**. À partir des deux entrées mesurées à 09 h, OLS donne **34,57**. Sur l’ensemble de la validation, sa MAE vaut **9,23** et sa RMSE **11,76**.

#### Évaluer Kumo Tabular sur une cible numérique

Kumo Tabular utilise des exemples étiquetés du procédé pour estimer la cible d’une nouvelle observation. Un exemple étiqueté contient les entrées X et la valeur connue de Y. Les entrées peuvent être numériques ou catégorielles, par exemple une pression, un grade de produit ou une équipe. Choisissez des entrées connues au moment où vous voulez estimer Y. Les poids préentraînés restent fixes pendant cette opération.

1. Installez l’option `kumo` avec `uv sync --locked --python 3.12 --extra ui --extra kumo`, en conservant les autres options que vous utilisez. Relancez PlantMV avec `uv run --no-sync streamlit run app.py`.
2. Dans **Modélisation prédictive → Estimer une mesure actuelle · Capteur logiciel**, choisissez **Objectif → Évaluer Kumo Tabular**. Pour reprendre l’exemple de distillation, utilisez `DateHeure` comme colonne de temps, `xD` comme **Variable à prédire (Y)** et les deux capteurs `Température Top` et `Pression condenseur` comme **Variables explicatives (X)**. Réglez **Validation chronologique (%)** sur **20**.
3. Dans **Taille du modèle Kumo**, commencez avec **Small**. Sous **Processeur pour Kumo**, choisissez **CPU** pour un premier essai sur le portable. **Observations de contexte au maximum** limite la mémoire en conservant les exemples complets les plus récents avant la validation, jusqu’à 512 par défaut. Cliquez sur **Évaluer Kumo sur les observations**. Au premier essai, la bibliothèque télécharge les poids de cette taille depuis Hugging Face et les conserve pour un usage local. Les observations du projet restent sur la machine qui exécute PlantMV.
4. Sous **Erreurs sur les mêmes observations de validation**, comparez la médiane prédite par Kumo à la **Moyenne du contexte**. Une MAE plus faible traduit une diminution de l’erreur absolue moyenne dans l’unité de la cible. La RMSE est plus sensible aux grandes erreurs. Le tableau indique **Prédiction seule** pour les observations ultérieures dont les entrées sont complètes et la cible manquante. Seules les lignes disposant d’une cible mesurée servent à calculer les erreurs. Cliquez sur **Télécharger les résultats Kumo (CSV)** pour retrouver les valeurs par observation.

Sur le classeur de distillation brut, les deux capteurs et le partage indiqués donnent 200 exemples de contexte et 50 observations de validation. Avec Small sur CPU, la MAE est de **9,33** pour Kumo et de **9,11** pour la moyenne du contexte. Les RMSE correspondantes sont **11,96** et **10,83**. Dans cet exercice, la moyenne historique obtient donc la plus faible erreur sur la période évaluée.

![Réglages et résultats d’une évaluation chronologique de Kumo Tabular dans PlantMV.](images/predictif-kumo-tabular.png)

Small, Medium et Large comptent respectivement environ 28, 62 et 216 millions de paramètres pour la régression. Une taille supérieure demande plus de mémoire. La commande d’installation de PlantMV installe PyTorch pour CPU sous Windows et Linux. Sur un portable Ryzen AI, **CPU** utilise le processeur qui héberge PlantMV. **GPU NVIDIA (CUDA)** nécessite une carte NVIDIA compatible, son pilote et un environnement Python équipé de PyTorch pour CUDA. **Automatique** utilise CUDA lorsqu’il est disponible, sinon le CPU. Ouvrir PlantMV dans Edge laisse ce calcul sur la machine qui exécute Python. [Guide NVIDIA de Kumo Tabular](https://docs.nvidia.com/sdgm/structured-data-models/guides/kumo-tabular)

**Essayer Kumo Small sur le GPU Radeon sous Windows.** Ce parcours utilise le GPU de l’ordinateur Windows x64 sur lequel vous lancez PlantMV. Il nécessite un pilote graphique compatible DirectX 12.

1. Dans le dossier PlantMV de cet ordinateur, exécutez `uv sync --locked --python 3.12 --extra ui --extra kumo-directml`, en ajoutant les autres options utilisées. Relancez avec `uv run --no-sync streamlit run app.py`.
2. Gardez **Small** sous **Taille du modèle Kumo**, choisissez explicitement **GPU Windows (DirectML, expérimental)** sous **Processeur pour Kumo**, puis cliquez sur **Évaluer Kumo sur les observations**. Au premier essai avec DirectML, PlantMV télécharge `onnx/small_regression.onnx` (environ 120 Mo) depuis la révision fixée d’une conversion communautaire de Kumo Small. Le cache de ce graphe est distinct de celui des poids PyTorch de NVIDIA. [Modèle ONNX et provenance](https://huggingface.co/mrfakename/Kumo-Tabular-ONNX/tree/0727174f9d3eeccc33845b1a57e4717b3dab926d)
3. Comparez avec le résultat **CPU** sur les mêmes variables, le même contexte et les mêmes dates. Après deux essais avec des moteurs différents, **Comparaison des moteurs sur les mêmes données** réunit la durée, la MAE et la RMSE. Répétez chaque calcul une fois le téléchargement terminé pour comparer les durées. SDM prépare les données sur CPU. ONNX Runtime peut répartir le graphe entre CPU et GPU. Lorsque le bilan indique DirectML, PlantMV a vérifié qu’une partie du graphe a utilisé ce moteur. Si aucun calcul ne lui est affecté, le message d’erreur permet de distinguer ce cas d’une exécution sur GPU. [Prise en charge de DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

![Menu de Kumo Small avec DirectML sélectionné sur un hôte Linux. Le message précise les versions de Windows et Python requises.](images/predictif-kumo-directml.png)

#### Calculer les prédictions d’un capteur logiciel dans Edge

1. Dans **Modélisation prédictive → Estimer une mesure actuelle**, choisissez **Ajuster un capteur logiciel**, sélectionnez OLS, Ridge ou PSL, puis ajustez le modèle. Le navigateur peut ensuite appliquer les coefficients ajustés aux entrées de plusieurs observations.
2. Ouvrez **Calculer les prédictions dans le navigateur**. Réglez **Première observation du lot** et **Nombre d’observations du lot**, puis **Calculer avec WebGPU** pour utiliser l’adaptateur graphique exposé par Edge, ou **Calculer avec WebNN** pour essayer le moteur de réseaux neuronaux proposé par Edge. Ces interfaces nécessitent un contexte sécurisé. En local, ouvrez PlantMV sur `http://127.0.0.1:8501`. Pour une installation distante, utilisez HTTPS.
3. PlantMV compare les résultats du lot au calcul Python sur un échantillon allant jusqu’à 64 lignes complètes. Après vérification, cliquez sur **Télécharger les prédictions (CSV)**. L’état du calcul affiche le moteur et le périphérique lorsque le navigateur fournit son nom. Pour vérifier l’activité du NPU sur un portable Ryzen AI, ouvrez **Gestionnaire des tâches → Performances → NPU** pendant un calcul WebNN. La disponibilité de WebNN et le choix du périphérique dépendent de la version d’Edge et des pilotes. [Interface WebNN](https://webmachinelearning.github.io/webnn/#api-mlcontextoptions)

![Calcul dans le navigateur sur un lot de 100 observations avec l’adaptateur logiciel WebGPU SwiftShader et comparaison avec Python.](images/prediction-navigateur.png)

**Appliquer un capteur enregistré à de nouvelles observations.** Dans la source à évaluer, ouvrez **Utiliser un capteur logiciel enregistré**. Choisissez d’abord **Exécuter les prédictions sur → Navigateur**, puis un capteur dans **Modèles du projet**, ou chargez son fichier avec **Importer un capteur logiciel JSON**. Choisissez la **Sortie à calculer dans le navigateur**, vérifiez que la source contient les variables X requises et exécutez le même calcul par lot. Seul l’échantillon de contrôle est évalué par le modèle Python.

#### Comparer les prévisions dans le temps

1. Dans **Prévision chronologique**, choisissez `xD` comme **Variable à prévoir** et `DateHeure` comme **Horodatage des prévisions**.
2. Dans **Méthodes de prévision**, retenez la persistance. Choisissez **24** dans **Longueur du contexte (pas)** pour fournir les 24 mesures précédant la prévision, puis saisissez `1, 2, 3` sous **Horizons de prévision (pas)**. Dans ce classeur horaire, ces horizons correspondent à 1 h, 2 h et 3 h après chaque départ.
3. Réglez **Test chronologique (%)** sur **20**, puis cliquez sur **Évaluer les prévisions**. Sous **Évaluation sur les mesures de test**, comparez les méthodes horizon par horizon. **Horizon affiché (pas)** choisit la courbe. **Prévisions par origine et par horizon** détaille chaque départ, sa date cible et la mesure correspondante.

- **Persistance** reprend à chaque horizon la dernière mesure connue au départ. Elle permet de vérifier ce qu’apportent les autres méthodes.
- **Réseau GRU** entraîne un réseau récurrent PyTorch à partir de poids initialisés pour cet essai. Il apprend la relation entre les observations passées de votre série et ses valeurs aux horizons choisis. Dans **Paramètres du réseau GRU**, choisissez les époques et le nombre d’unités cachées. Conservez la même **Graine aléatoire** pour reproduire un essai.
- **Chronos T5 Tiny** utilise les poids préentraînés du modèle de séries temporelles de Hugging Face. Il reçoit le contexte disponible à chaque départ et renvoie une prévision médiane. PlantMV charge les poids de Chronos au moment de leur utilisation. Le calcul s’effectue sur l’ordinateur qui exécute PlantMV. Seul le bouton **Télécharger Chronos depuis Hugging Face** demande les poids au dépôt distant. Les mesures du projet restent sur cet ordinateur.

- **Chronos-Bolt Tiny** utilise ses propres poids préentraînés et renvoie directement la médiane de la distribution prévue. Il accepte de 1 à 2 048 observations de contexte et des horizons de 1 à 64 pas. Il s’utilise sans ajustement. Au premier chargement, le bouton **Télécharger Chronos-Bolt depuis Hugging Face** permet de remplir son cache dédié.

![Débit de vapeur simulé, test de la persistance, du GRU et de Chronos sur 25 dates de départ avec affichage des prévisions à six heures.](images/prevision-temporelle.png)

Au premier départ de la période de test du classeur de distillation, le 13 septembre à **08 h**, la dernière valeur observée est **24,0**. La persistance prévoit donc **24,0** à 09 h, 10 h et 11 h. Les trois mesures effectivement relevées sont **27,2**, **23,3** et **24,3**. Le test utilise ici **48 dates de départ** communes aux trois horizons. Les MAE de la persistance sont de **3,87**, **5,80** et **7,13** aux horizons de 1, 2 et 3 h. Vérifiez la cadence et le nombre de départs pour vos propres données. Un trou dans la chronologie ou une mesure manquante dans le contexte peut réduire le nombre de prévisions évaluables. À 09 h, l’estimation OLS de l’exemple précédent utilisait les capteurs de 09 h, alors que la prévision faite à 08 h utilisait uniquement l’historique connu à 08 h.

Si les dates source comportent un fuseau, les dates d’origine et les dates cibles exportées sont indiquées en UTC avec le décalage `+00:00`. Si la source donne des heures locales sans fuseau, les tableaux et les CSV conservent ces heures.

#### Ajuster Chronos sur la série du projet

Le modèle **Chronos T5 Tiny ajusté** part des poids préentraînés et les modifie à partir de fenêtres de votre série. Une fenêtre associe les observations connues à une date de départ et les valeurs qui les suivent. Lors du test chronologique, toutes les valeurs utilisées pour ajuster les poids précèdent la période réservée au test.

1. Conservez **Données à afficher → Brutes**, ou choisissez une étape de préparation qui utilise uniquement des mesures déjà disponibles à chaque date. Une interpolation entre un relevé antérieur et un relevé ultérieur introduirait de l’information future. Dans **Méthodes de prévision**, ajoutez **Chronos T5 Tiny ajusté**. Conservez la cible, l’horodatage, la longueur du contexte, les horizons et la fraction de test établis pour cette comparaison. Si les poids d’origine sont déjà dans le cache local, poursuivez directement.
2. Dans **Paramètres de l’ajustement Chronos**, **Époques Chronos** indique le nombre de passages sur les fenêtres retenues. Le **Taux d’apprentissage Chronos** règle l’amplitude des mises à jour des poids. **Fenêtres d’apprentissage maximales** limite le nombre d’exemples employés. Si davantage de fenêtres complètes sont disponibles, PlantMV en répartit la sélection sur toute la période d’apprentissage, dans l’ordre chronologique. Pour un premier essai, gardez les réglages proposés de deux époques, un taux de 0,0001 et un maximum de 64 fenêtres. Notez aussi la **Graine aléatoire**.
3. Cliquez sur **Ajuster et comparer sur le test**. Le tableau inclut **Chronos T5 Tiny** avec ses poids d’origine et **Persistance** comme références. Pour chaque horizon, comparez les lignes des trois méthodes sur les mêmes dates de départ. Sous **Écart d’erreur après ajustement**, le gain de MAE ou de RMSE est la différence entre l’erreur de Chronos d’origine et celle du modèle ajusté, dans l’unité de la cible. Un gain positif indique que l’erreur a baissé. Un gain négatif indique qu’elle a augmenté. Si la MAE descend mais que la RMSE monte, inspectez les écarts importants sur la courbe de cet horizon.
4. Le bilan indique la perte initiale et la perte finale sur l’ensemble des fenêtres retenues pour l’apprentissage. Cette perte mesure l’entropie croisée sur les valeurs codées par Chronos. Une diminution indique que les poids correspondent mieux à ces exemples. Pour juger les prévisions sur des observations ultérieures, utilisez les erreurs du test. Dans **Horizon affiché (pas)**, sélectionnez l’échéance importante pour le procédé. **Prévisions par origine et par horizon** permet de retrouver les valeurs mesurées aux dates qui expliquent l’écart. Téléchargez les résultats avec **Télécharger les métriques (CSV)** pour les gains par horizon et **Télécharger les prévisions de test (CSV)** pour les écarts individuels. Si vous choisissez vos réglages en fonction de ces résultats, cette période vous sert à la mise au point. Réservez alors une nouvelle période chronologique intacte pour l’évaluation finale.

![Chaudière simulée, une époque sur 16 fenêtres. Sur 25 dates de test, le gain de MAE atteint 0,0835 unité de débit à 6 h.](images/chronos-ajustement.png)

Dans l’exemple de `Distillation.xlsx` ci-dessus, conservez les 48 dates de départ, le contexte de 24 relevés et un test de 20 %. Avec 64 fenêtres, deux époques, un taux de 0,0001 et une graine de 42, voici les MAE obtenues sur `xD`.

| Horizon | Persistance | Chronos préentraîné | Chronos ajusté | Gain de MAE après ajustement |
| --- | ---: | ---: | ---: | ---: |
| 1 h | 3,867 | 4,553 | 5,517 | −0,964 |
| 2 h | 5,796 | 6,632 | 6,730 | −0,098 |
| 3 h | 7,125 | 8,257 | 6,967 | +1,290 |

À 1 h, la persistance présente ici la plus petite erreur moyenne. À 3 h, l’ajustement réduit la MAE de Chronos de 1,290 unité de `xD` et passe sous celle de la persistance. Ces valeurs concernent la période de test et les réglages indiqués.

#### Prévoir après les dernières mesures

1. Pour reprendre l’exemple de distillation, sélectionnez **Persistance**, conservez les horizons `1, 2, 3` et cliquez sur **Prévoir après la dernière observation**. La dernière mesure de `xD` est **43,3** le **15 septembre 2002 à 10 h**. La persistance donne **43,3** aux trois dates suivantes du même jour, **11 h, 12 h et 13 h**. Choisissez aussi le GRU pour l’entraîner sur tout l’historique disponible.
2. Avec **Chronos T5 Tiny ajusté**, cliquez sur **Ajuster et prévoir après la dernière observation**. PlantMV repart des poids préentraînés et ajuste le modèle jusqu’au dernier relevé, avec les paramètres choisis. Les erreurs mesurées pendant le test décrivent l’ajustement réalisé sur la première partie de la série. Les nouvelles prévisions proviennent du modèle ajusté sur tout l’historique retenu.
3. **Télécharger les prévisions futures (CSV)** conserve ces dates et les valeurs attendues dans `previsions-futures.csv`. Une erreur de prévision pourra être calculée lorsque les mesures correspondantes seront disponibles.

![Débit de vapeur simulé, prévisions des trois méthodes pour le 11 juin à 00 h, 05 h et 23 h à partir du dernier relevé du 10 juin à 23 h.](images/prevision-future.png)

#### Réutiliser les poids Chronos d’une analyse

1. Après **Ajuster et prévoir après la dernière observation**, saisissez un nom dans **Nom du modèle ajusté**, puis cliquez sur **Enregistrer le modèle ajusté**.
2. À la réouverture de l’analyse, ouvrez **Modèles Chronos ajustés enregistrés**, choisissez le **Modèle Chronos à utiliser** et cliquez sur **Reprendre les paramètres du modèle** si nécessaire. Après la mise à jour de la source de l’analyse, conservez la même cible, la même colonne de temps et sa convention horaire, la même cadence et la même longueur de contexte. Vous pouvez choisir des horizons allant de 1 au pas maximal appris. La date de départ doit être égale ou postérieure à la fin de son entraînement.
3. Cliquez sur **Prévoir avec le modèle enregistré** pour appliquer ces poids après la dernière observation. PlantMV charge les poids enregistrés dans l’analyse. Avec le classeur de distillation et les réglages du tableau, le modèle enregistré donne **44,61**, **42,16** et **40,36** pour le 15 septembre à 11 h, 12 h et 13 h. **Télécharger les prévisions du modèle enregistré (CSV)** exporte les résultats.

![Chaudière simulée, ajustement de Chronos jusqu’au dernier relevé, prévisions aux trois horizons et réutilisation des poids du modèle enregistré.](images/chronos-ajustement-futur.png)

**Installer les méthodes facultatives.** Depuis le dossier de PlantMV, la commande suivante installe l’interface, XGBoost, PyTorch et le logiciel de chargement de Chronos. Redémarrez PlantMV après l’installation.

```bash
uv sync --locked --extra ui --extra xgboost --extra huggingface
```

Pour ajouter uniquement XGBoost à l’interface, utilisez `uv sync --locked --extra ui --extra xgboost`. Pour utiliser seulement le GRU avec l’interface, exécutez `uv sync --locked --extra ui --extra torch`. Conservez les options des bibliothèques voulues à chaque `uv sync`, y compris lors des mises à jour. Relancez PlantMV avec `uv run --no-sync streamlit run app.py`. Le calcul des prévisions s’exécute localement sur le processeur. Pour Chronos T5 Tiny, la longueur de contexte maximale est de 512 observations et le plus grand horizon accepté est de 64 pas.

## Prévisions saisonnières, régressions sur retards et Granite TTM

Pour savoir si les cycles du procédé ou les mesures récentes suffisent à prévoir la cible, ouvrez **Modélisation prédictive → Prévision chronologique**. Sous **Informations utilisées**, gardez **Historique de la cible**. Choisissez une variable numérique, son horodatage et des horizons en pas. Une série horaire avec des horizons `1, 6, 24` permet d’examiner séparément les prévisions à une heure, six heures et un jour.

| Méthode | Valeurs utilisées |
| --- | --- |
| **Persistance** | La dernière mesure connue au départ de la prévision. |
| **Persistance saisonnière** | La mesure connue au même emplacement d’un cycle précédent. Avec une période de 24 pas horaires, la valeur d’hier à 14 h sert à prévoir celle d’aujourd’hui à 14 h. |
| **Régression Ridge sur retards** | Les observations successives de la cible forment les entrées d’une régression directe pour les horizons demandés. La pénalité limite l’amplitude des coefficients. |
| **Régression Elastic Net sur retards** | Les mêmes retards alimentent une régression dont la pénalité combine régularisation quadratique et pénalité L1. Augmenter la part L1 peut ramener certains coefficients à zéro. |

1. Sélectionnez les méthodes à évaluer ensemble. Si les mesures sont horaires et qu’un cycle journalier est pertinent, saisissez 24 sous **Période saisonnière (pas)** et utilisez au moins 24 pas de contexte. Réglez **Pénalité Ridge (prévision)**, **Pénalité Elastic Net (alpha)** et **Part L1 Elastic Net** si vous retenez les régressions correspondantes.
2. Dans **Définition du test**, gardez **Pourcentage final** pour réserver la fin de la série, ou choisissez **Dates de début et de fin**. Le **Début du test (inclus)** appartient au test et la **Fin du test (exclue)** est sa borne supérieure. L’apprentissage précède le début du test. Les dates cibles de chaque prévision évaluée se trouvent dans la période choisie. Cliquez sur **Évaluer les prévisions**. À chaque horizon, comparez les erreurs sur les mêmes dates de départ. Le **P95 erreur absolue** est le 95ᵉ percentile des erreurs absolues, dans l’unité du signal. La **MASE** divise la MAE de test par la moyenne des variations absolues au retard saisonnier dans les observations d’apprentissage. Une MASE de 0,8 correspond à 80 % de cet écart de référence. Une échelle nulle ou l’absence de paires exploitables rend la MASE indéfinie.
3. Dans **Horizon affiché (pas)**, examinez les dates où l’écart est important. La **MAE** résume l’erreur typique en moyenne et le P95 décrit les écarts les plus élevés. Pour comparer deux méthodes au même horizon, utilisez leurs lignes dans le tableau et les valeurs correspondantes à une même date cible.

![Sur une chaudière simulée, comparaison de quatre méthodes aux mêmes horizons avec un cycle journalier de 24 observations.](images/prevision-saison-retards.png)

Sur la série horaire simulée illustrée, 179 départs sont possibles pour l’ensemble des horizons choisis. À six heures, la MAE vaut 2,80 pour la persistance saisonnière et 1,76 pour Ridge. L’Elastic Net a la plus petite MAE, 1,73, tandis que son P95 de 4,21 dépasse légèrement celui de Ridge, 4,14.

**Utiliser le modèle Granite TTM R2**

1. Dans **Méthodes de prévision**, choisissez **Granite TTM R2**, puis **Utiliser un contexte de 512 pas**. Le modèle reçoit exactement 512 mesures passées de la cible et fournit une trajectoire jusqu’à 96 pas. Choisissez les horizons entre 1 et 96 à consulter. Vérifiez que l’historique est assez long pour former des fenêtres continues et en réserver pour le test.
2. Avec les poids IBM disponibles en cache, **Évaluer les prévisions** applique le modèle préentraîné. Si le cache est vide, utilisez **Télécharger TTM depuis Hugging Face**. Le téléchargement porte sur le modèle. Les mesures restent sur l’ordinateur qui exécute PlantMV.
3. Pour adapter le modèle au procédé, ajoutez **Granite TTM R2 ajusté**. Dans **Paramètres de l’ajustement TTM**, fixez le nombre d’époques, le taux d’apprentissage et le nombre maximal de fenêtres. **Ajuster et comparer sur le test** utilise la première partie de la série pour l’entraînement et compare les méthodes sur des dates ultérieures communes. Le décodeur et la tête de prévision sont ajustés. Les poids du réseau qui extrait les caractéristiques temporelles restent figés.
4. Examinez les erreurs du test à chaque horizon. La perte d’entraînement de TTM est une erreur quadratique moyenne dans l’unité de la cible au carré. Après la comparaison, **Ajuster et prévoir après la dernière observation** réajuste sur l’historique disponible et calcule des valeurs pour les dates futures.

![Modèle IBM sur la chaudière simulée, contexte de 512 heures, MAE par méthode et courbes de prévision sur la période de test.](images/granite-ttm.png)

**Prévoir plusieurs indicateurs avec les historiques des capteurs**

1. Dans **Informations utilisées**, choisissez **Historiques multicanaux avec Granite TTM**. Sélectionnez **Horodatage des canaux** puis les **Cibles multicanales à prévoir**, par exemple le débit et la vibration. Ajoutez la charge et la température dans **Autres capteurs disponibles à l’origine** si ces valeurs sont effectivement connues au départ. Toutes les séries doivent suivre la même cadence. **Colonne de campagne** évite d’assembler des fenêtres à cheval sur deux marches.
2. Renseignez les **Horizons multicanaux (pas)** et la part **Apprentissage multicanal (%)**. Le modèle de base traite chaque cible indépendamment. **Granite TTM R2 ajusté** entraîne un décodeur qui peut apprendre des relations entre les canaux des 512 instants passés. Dans ce parcours, la perte d’entraînement combine les erreurs après normalisation par la dispersion de chaque cible sur les fenêtres d’apprentissage.
3. Cliquez sur **Évaluer sur les observations de test**. Choisissez la **Cible du graphique** puis l’**Horizon du graphique (pas)**. Les erreurs de débit et de vibration sont chacune exprimées dans leur propre unité. Examinez le résultat pour chaque cible. **Prévoir les prochaines observations** utilise l’historique complet jusqu’au dernier relevé pour produire les dates et les valeurs à venir. Conservez le CSV des prévisions et les **paramètres multicanaux (JSON)** pour retrouver la coupure d’apprentissage et, en cas d’ajustement, la graine et la révision des poids.

![Deux cibles simulées de débit et vibration, deux canaux historiques de charge et de température et comparaison de Granite ajusté, de la base et de la persistance.](images/granite-multicanal.png)

Dans la figure, l’ajustement du décodeur sur huit fenêtres, avec une époque, fait passer la MAE à six heures de 2,02 à 8,21 pour le débit et de 0,113 à 0,317 pour la vibration. Ce réglage est moins précis que la base pour les deux cibles sur cette période.

Pour reprendre un ajustement Granite après la fermeture de l’application, conservez la source, le périmètre des observations et les paramètres, puis relancez l’ajustement avec la même graine. La bibliothèque des poids ajustés enregistrés dans l’analyse prend en charge Chronos T5 Tiny.

Installez l’interface et le module TTM avec `uv sync --locked --python 3.12 --extra ui --extra ttm`. Le module TTM de cette version de PlantMV prend en charge Python 3.12 et 3.13. Incluez aussi les autres options dont vous avez besoin à chaque synchronisation. Relancez avec `uv run --no-sync streamlit run app.py`. PlantMV utilise la version 512-96 du dépôt public `ibm-granite/granite-timeseries-ttm-r2`.

## Prévoir une cible à partir des mesures du procédé

Une variation de charge peut précéder de plusieurs heures la variation d’un débit. Pour vérifier l’apport de cette information, utilisez **Modélisation prédictive → Prévision chronologique → Informations utilisées → Historiques de la cible et du procédé**.

1. Choisissez la **Cible à prévoir**, l’**Horodatage du procédé** et les **Variables de procédé** réellement disponibles lors de la prévision. Précisez la **Convention d’horodatage**. Un début et une fin d’intervalle n’indiquent pas le même moment de disponibilité d’une mesure agrégée.
2. Entrez les **Retards historiques (pas)**, puis les **Délais de publication** des variables. Les délais se saisissent en minutes pour la cible et chaque mesure. Sur une série horaire, saisissez par exemple 120 pour un résultat de laboratoire publié deux pas après prélèvement. **Fenêtre de moyenne historique (pas)** ajoute une moyenne qui se termine à la dernière mesure disponible. Pour un résultat de laboratoire, retenez le délai réel entre le prélèvement et sa publication.
3. Sélectionnez les **Horizons directs (pas)** et les **Méthodes de régression directe**. Sous **Découpage chronologique direct**, réservez une validation et un test ultérieurs, par pourcentage ou par dates de coupure. Vous pouvez indiquer une **Fin exclusive du test direct (facultatif)**. Avec une série horaire et un cycle journalier, réglez la **Période saisonnière du MASE direct (pas)** sur 24. Plusieurs plis de validation permettent de répéter la comparaison en avançant les dates de départ. Cliquez sur **Comparer les prévisions directes**. Pour chaque horizon, la comparaison porte sur les mêmes départs et les mêmes cibles observées. Comparez le modèle utilisant seulement l’historique de la cible et celui qui ajoute les variables de procédé.
4. Examinez les erreurs par horizon et le nombre d’observations communes. Un gain sur le test indique que les mesures additionnelles ont apporté de l’information sur cette période. Il dépend des variables, de leur délai de disponibilité et du régime de marche. **Exporter la comparaison directe** fournit les valeurs par origine, les erreurs et la configuration. **Prévoir avec les historiques disponibles** utilise les mesures déjà publiées pour prévoir après le dernier relevé.

![Débit de vapeur sur la chaudière simulée, mesures de procédé disponibles au départ et courbes du test avec et sans ces mesures.](images/prevision-historiques-procede.png)

Dans l’exemple illustré, Ridge donne à six heures une MAE de 3,98 unités de débit sur les 179 origines de test avec la cible seule. Ajouter l’historique de la charge et de la température d’entrée ramène cette erreur à 1,68 unité sur les mêmes dates.

## Surveiller les écarts à une référence de fonctionnement sain

Une pompe peut vibrer davantage lorsque sa charge augmente. Pour examiner les écarts qui subsistent après prise en compte des conditions d’exploitation, ouvrez **Modélisation prédictive** et choisissez **Suivre l’efficacité ou un écart de fonctionnement**.

1. Sous **Colonnes et états du procédé**, choisissez l’horodatage, l’actif, l’identifiant de campagne et la colonne de période. Pour des dates locales, indiquez le fuseau. Associez les valeurs de la colonne de période à l’apprentissage, la calibration et le test, dans cet ordre chronologique. Indiquez les colonnes et les valeurs correspondant à un état sain vérifié, une bonne qualité des mesures et une marche stable.
2. Dans **Indicateurs de condition (Y)**, choisissez les mesures à surveiller. Dans **Covariables de fonctionnement (X)**, choisissez les mesures disponibles au même instant qui expliquent leur variation en fonctionnement normal. Une régression Ridge ajuste la valeur attendue sur la première période saine. Le résidu est la mesure moins la valeur attendue.
3. Sous **Paramètres de référence et de surveillance**, vérifiez la cadence et choisissez la **Direction de la déviation**. Utilisez **Hausse** pour surveiller une vibration excessive ou **Deux sens** si un écart dans chaque direction mérite une revue. Pour chaque méthode et chaque indicateur, la calibration saine donne la médiane des résidus et leur dispersion, estimée par 1,4826 fois l’écart absolu médian. Le score retient le plus grand écart standardisé des indicateurs dans la direction choisie. La calibration demande au moins 30 résidus sains et une dispersion mesurable.
4. Le **Quantile de calibration (%)** fixe le seuil à partir des scores sains. Par défaut, une observation est signalée à partir du troisième dépassement strict consécutif du seuil au quantile 99,5 %. Un trou dans les mesures, une qualité insuffisante ou un changement de campagne ou de période interrompt le décompte. Vous pouvez modifier la durée ou choisir un seuil manuel.
5. Cliquez sur **Calculer les scores de surveillance**. Dans **Méthode de surveillance**, **Référence saine (Ridge)** compare à chaque mesure sa valeur attendue au même régime. Si vous activez **Comparer à une innovation de persistance**, la valeur attendue est la mesure connue au départ de l’horizon choisi. Consultez **Indicateur à afficher**, puis les courbes de la mesure, de la valeur attendue, du résidu et du score. Le score devient disponible à la date de la mesure. Retrouvez les dates marquées et les seuils avec **Télécharger les observations et scores (CSV)** et **Télécharger la calibration (CSV)**.

Sur la pompe simulée du pilote, créez d’abord la variable d’élévation de température `temperature_rise_c = bearing_temp_c − ambient_c` si elle ne figure pas dans la source. Surveillez cette variable et `vibration_rms_mm_s` en fonction de la puissance du moteur, la vitesse, la température et la pression d’huile, la température ambiante et le débit. Le fichier est échantillonné toutes les cinq minutes. Vérifiez sur les courbes si un écart suit une variation normale de régime ou apparaît à conditions comparables. Une observation signalée donne une date à examiner avec les informations d’exploitation.

![Pompe simulée, deux indicateurs de condition, six variables de fonctionnement et score de la référence Ridge pendant le test.](images/surveillance-reference-saine.png)

Dans cet exemple, la référence Ridge utilise 6 336 relevés d’apprentissage sain et 1 728 de calibration. Pendant le test, 1 518 des 2 304 observations évaluées atteignent la règle de revue. Consultez le premier dépassement, la durée de la séquence et la fin de l’intervalle pour décider quelle période de fonctionnement examiner.

**Comparer des résidus de prévision à horizon fixe**

1. Dans **Paramètres de référence et de surveillance**, ouvrez **Innovations Granite TTM**. Choisissez **Poids d’origine**, **Décodeur ajusté sur l’apprentissage sain** ou **Comparer les deux modèles Granite**. Renseignez **Avance des innovations (pas)**. Pour une cadence de cinq minutes, six pas correspondent à 30 minutes. Si vous avez installé l’option TTM et que ses poids sont absents du cache, **Télécharger les poids Granite TTM pour la surveillance** les récupère.
2. Chaque prévision utilise 512 observations consécutives de la même campagne et de la même période. Pour le décodeur ajusté, réglez les époques, le nombre maximal de fenêtres saines, le taux d’apprentissage et la graine. L’ajustement se fait sur l’apprentissage sain. Les mêmes poids servent ensuite à la calibration et au test.
3. Cliquez sur **Calculer les scores de surveillance**. Ouvrez **Comparer les erreurs aux mêmes instants du test** pour lire la MAE et la RMSE par indicateur. **Persistance sur les fenêtres Granite** utilise les mêmes départs de prévision que Granite. Dans **Méthode de surveillance**, examinez les résidus, le seuil et les périodes signalées pour chaque méthode. Une innovation compare une mesure à une prévision émise auparavant. Chaque méthode dispose de sa propre calibration pour standardiser cet écart et fixer son seuil.

![Décodeur Granite ajusté sur la pompe simulée, horizon de six pas et innovations mesurées pendant le test après calibration sur des fenêtres saines.](images/surveillance-innovations-ttm.png)

Sur la capture, l’ajustement utilise 32 fenêtres saines pendant deux époques. Les 1 211 résidus de calibration établissent un seuil d’environ 2,849. Sur les 1 787 scores de test, quelques valeurs dépassent ce seuil mais aucune séquence ne remplit le critère des trois dépassements consécutifs. Une dérive progressive peut être suivie de près par une prévision à court horizon tout en restant éloignée de la référence saine. Les deux vues aident à distinguer ces situations.

La comparaison des méthodes sur leurs départs communs est disponible via **Télécharger la comparaison des erreurs (CSV)**. Conservez aussi les observations et scores de chaque méthode pour examiner les signalements aux mêmes dates.

## Reconstituer un capteur pendant une panne simulée

Utilisez **Modélisation prédictive → Estimation tabulaire → Objectif → Simuler une panne de capteur** pour mesurer la précision avec laquelle un autre capteur ou les autres mesures peuvent remplacer temporairement une cible indisponible.

1. Sur une période où la cible est mesurée, choisissez l’horodatage, le capteur à masquer et les autres mesures disponibles pendant une panne. Utilisez les données brutes ou une préparation dont chaque étape emploie uniquement l’information disponible à la date considérée.
2. Dans **Copies et variables dérivées de la cible à exclure**, déclarez les copies ou conversions déjà présentes dans le fichier importé. PlantMV exclut aussi les variables préparées qui dépendent de la cible ou de ces copies et les entrées utilisant des observations futures. La comparaison avec la vérité et le maintien de la dernière valeur utilisent les mesures d’origine encore admises dans la feuille. Dans **Capteurs disponibles pendant la panne**, retenez les mesures indépendantes qui restent disponibles au même instant. Choisissez la **Part d’apprentissage (%)**, les **Durées des coupures (pas)** et le nombre de **Coupures par durée**. Les valeurs réellement mesurées de la cible sont masquées pour la reconstitution. Elles servent ensuite de référence pour calculer les erreurs.
3. Choisissez les **Modèles de reconstitution** et cliquez sur **Évaluer la reconstitution**. La référence **Dernière mesure avant la panne** conserve la dernière valeur connue pendant l’épisode entier. Avec **Durée de panne à examiner (pas)** et **Début de la coupure à examiner**, examinez chaque coupure dans le temps, puis comparez les méthodes sur les mêmes observations masquées. Dans **Départs admissibles et erreurs par pas depuis la panne**, vérifiez si l’erreur croît pendant la coupure. Le biais de ce parcours est l’estimation moins la mesure masquée. **Télécharger les coupures et les estimations (CSV)** conserve les résultats. **Télécharger les paramètres de la simulation (JSON)** permet de retrouver les durées, les entrées et la coupure chronologique de l’essai. La source conserve les valeurs réellement observées.

![Reconstitution du débit de vapeur simulé à partir de la température d’entrée, avec comparaison Ridge et maintien de la dernière mesure pour une coupure de 24 heures.](images/capteur-coupures.png)

Sur les huit coupures simulées d’une heure de cette figure, le maintien de la dernière valeur donne une MAE de 2,06 unités de débit et Ridge de 10,44. Pour les coupures de 24 heures, les MAE sur les 192 observations masquées sont respectivement de 10,25 et 7,98. Le choix dépend donc de la durée de panne que l’on cherche à couvrir.

## Artefacts à conserver

Pour sauvegarder votre travail, conservez le dossier complet du projet sous `projects/`. Il contient les sources importées et les analyses enregistrées. Un projet énergétique préparé y conserve aussi sa recette `project.json`, les artefacts de préparation et de filtrage, ainsi que l’historique et les résultats des candidats que vous avez ajustés.

## Études statistiques et dictionnaire des mesures

1. Créez un projet ou rouvrez votre analyse dans **Analyse multivariée**. Vérifiez la source active, les colonnes de l’analyse et l’étape sous **Données à afficher**. Sous **Espace de l’analyse**, ouvrez **Études statistiques**. Un filtre d’affichage modifie l’échantillon des études.
2. Sous **Guide**, choisissez la décision et l’unité d’observation. Pour comparer des configurations, préférez un identifiant de campagne à des milliers de lignes consécutives issues d’une même marche. Pour une mesure répétée, conservez l’identifiant de la paire.
3. Sous **Dictionnaire**, définissez le rôle, la source ou formule, l’unité, la disponibilité, la base temporelle et l’agrégation de chaque colonne utile. Pour une mesure, indiquez au besoin des limites plausibles. Cliquez sur **Enregistrer la définition**. Vérifiez les absences et dépassements. Un zéro mesuré reste une valeur.
4. Utilisez **Code** pour un grade, **Identifiant** pour une campagne, **Résultat** pour la réponse. Les contrôles de rôle s’appliquent aux nouvelles études. Les feuilles historiques et les modèles déjà ajustés conservent leurs réglages. Exportez le dictionnaire JSON pour le réutiliser. Lors d’une fusion, vérifiez les colonnes reconnues avant de remplacer leurs définitions.
5. Sous **Corrélation**, sélectionnez **Mesure X**, **Mesure Y** et les **Variables de contrôle**. Les deux graphiques conservent les identifiants d’origine. La même fonction est accessible dans les feuilles de corrélations sous **Spearman et corrélation partielle**. Pearson mesure une liaison linéaire. Spearman utilise le rang moyen en cas d’égalité. Le coefficient partiel compare les résidus de deux régressions sur les mêmes contrôles, avec constante.
6. Contrôlez le nombre de paires complètes après ajustement. La matrice principale peut avoir plus de lignes que le diagnostic ajusté. En cas de contrôles redondants ou sans variation résiduelle, retirez un terme seulement si sa signification le justifie. Une association ne suffit pas pour estimer un effet causal.
7. Cliquez sur **Archiver le résultat** pour conserver un instantané. Dans **Archives**, choisissez le résultat et consultez ses paramètres sans recalcul. Le CSV des points conserve les indices source à partir de zéro. Les repères affichés commencent à un. Conservez les fichiers exportés dans l’espace privé du projet.

![Définition d’une énergie spécifique simulée](images/guide/03-dictionnaire.png)

![Même échantillon avant et après le contrôle](images/guide/04-correlation.png)

## Variance représentée par capteur

1. Ajoutez **Résumé du modèle ACP (R² et Q²)** à une feuille. Sous **Modèle ACP de la feuille**, choisissez des mesures continues et des observations d’apprentissage. Retirez les numéros de campagne, codes de grade et états binaires.
2. Dans **Ensembles de calibration, de validation et d’analyse**, réservez un groupe ultérieur à la validation. Cliquez sur **Ajuster le modèle ACP**. Sous le résumé, ouvrez **Variance représentée par capteur**.
3. Changez le nombre de composantes du diagnostic. Pour chaque variable centrée et réduite, la couverture est la somme des corrélations au carré avec les composantes retenues. La validation retire la mesure avant de l’estimer avec les autres capteurs. Consultez la RMSE, le biais mesuré moins estimé et le nombre de paires valides.
4. Une erreur absente peut signaler une reconstruction non identifiable. Comparez les erreurs à la tolérance du capteur, puis cliquez sur **Exporter la couverture CSV**. Le réglage de ce tableau ne change ni le modèle ni ses seuils. Si vous changez le rang du modèle, reprenez la calibration et la validation.

![Couverture par capteur sur trois mesures simulées](images/guide/11-acp.png)

### Comparer des campagnes et évaluer les alarmes

Ouvrez **Analyse multivariée → Études statistiques → Essais et événements** et repérez **Analyse des campagnes**. Vérifiez d'abord le filtre des observations. Un intervalle supprimé peut interrompre une séquence d'alarmes ou rendre un bloc incomplet.

Pour reproduire les résultats de cette section, exécutez `uv run --no-sync python examples/essais_procede.py` depuis la racine du dépôt. Importez `essais_procede.csv` sans agréger les heures et conservez toutes les colonnes. Ce fichier synthétique contient 64 campagnes indépendantes de 24 mesures chacune, espacées de 15 minutes. Les identifiants, grades et alarmes sont des codes. Les résultats ne représentent aucune usine.

#### Comparer des campagnes indépendantes, appariées ou répétées

1. Sélectionnez **Comparer des campagnes**, puis **Condition ou phase** = `configuration`, **Plan** = **Indépendant** et **Identifiant de campagne** = `campagne`. Une même campagne ne peut appartenir à deux groupes indépendants.
2. Dans **Conditions dans l’ordre du contraste**, placez la référence 0 en premier et l'essai 1 en second. Le résultat principal est l'essai moins la référence. Pour une comparaison plus large, ajoutez les autres conditions après ce contraste.
3. Choisissez `kwh_t` puis **Moyenne** et indiquez `kWh/t`. Ici, les observations simulées ont le même poids. Pour des productions inégales, choisissez **Rapport des sommes**, fournissez les kWh d'intervalle en numérateur et les tonnes positives en dénominateur. PlantMV divise les kWh cumulés par les tonnes cumulées pour chaque campagne et chaque condition. **Une ligne** exige une seule valeur par campagne et condition.
4. Indiquez le seuil pratique de l'essai, puis activez **Afficher les résultats**. Les 1 536 mesures donnent 32 campagnes par condition. L'écart global est de −8,29 kWh/t. Vérifiez l'intervalle dans **Contrastes** et examinez la composition des groupes avant d'interpréter la moyenne.
5. Pour des unités suivies sous plusieurs conditions, choisissez **Apparié ou répété**, puis l'identifiant commun de paire ou de bloc. Par exemple, comparez les deux premières heures aux heures sept et huit après un changement de grade, en donnant le même identifiant aux deux phases de chaque séquence. Consultez **Blocs incomplets** et **Unités analysées**. Toute cellule contenant une mesure nécessaire manquante est écartée et le test apparié exige des blocs complets.

| Plan | Deux conditions | Trois conditions ou plus | Avec **Tests de rangs** |
|---|---|---|---|
| Indépendant | t de Welch | ANOVA de Welch | Mann-Whitney ou Kruskal-Wallis |
| Apparié ou répété | t apparié | ANOVA répétée avec correction de Greenhouse-Geisser | Wilcoxon signé ou Friedman |

Les comparaisons deux à deux utilisent la correction de Holm sur les valeurs p. Les intervalles à 95 % portent individuellement sur les écarts de moyennes. Un test de rangs répond à une autre question sur les distributions. Vérifiez l'indépendance entre campagnes, la dispersion et les valeurs extrêmes. Pour le test t apparié, examinez la distribution des différences au sein des paires.

#### Comparer les configurations par grade et à charge comparable

![Comparaison des deux configurations par grade](images/guide/06-grade.png)

1. Sélectionnez **Ajuster par grade et charge**. Reprenez les conditions 0 et 1, `campagne`, `kwh_t` et **Moyenne**. Choisissez `grade` et activez **Ajuster sur la charge initiale** avec `charge`. Utilisez une charge mesurée avant l'intervention et fixe dans chaque campagne. Laissez la case décochée pour comparer les configurations par grade sans covariable.
2. Activez **Afficher les résultats**. Vérifiez **Couverture par grade**. Dans chaque grade, PlantMV ajuste les mesures dans l'intersection des plages de charge et estime l'écart au milieu de cette plage. Une plage absente ou un plan non identifiable suspend le calcul. Inspectez aussi la densité des mesures à proximité de la cible.
3. Lisez **Contrastes par grade**. À la charge 53,5, l'écart atteint −22,00 kWh/t pour le grade 0 et +5,42 kWh/t pour le grade 1. Consultez **Interaction configuration × grade** pour tester directement les différences d'effet. **Pentes distinctes par condition** permet de vérifier si l'écart varie avec la charge. Lorsque les cibles diffèrent et que les pentes varient, le test global est suspendu.
4. Répétez l'analyse avec un indicateur de qualité finale comme résultat distinct. Une variable modifiée par l'essai peut masquer une partie de l'effet si elle intervient dans l'ajustement. Conservez les résultats comme étude exploratoire.

#### Valider des alarmes contre un historique confirmé

![Épisodes et détections sur événements simulés](images/guide/07-alarmes.png)

1. Sélectionnez **Valider des alarmes**. Choisissez `period_start_utc`, `campagne`, `panne` et `alarme`. Sur des données réelles, codez uniquement le **début** de chaque événement confirmé par 1. Utilisez 0 pour une absence vérifiée et laissez les périodes inconnues vides. Une panne persistante ne doit pas devenir plusieurs débuts successifs.
2. Réglez **Cadence (min)** à 15 et **Horizon (pas)** à 2. Inscrivez « Débuts simulés par essais_procede.py » comme source et activez **Afficher les résultats**. Une alarme survenant au même instant qu'un défaut ne le prédit pas.
3. Ouvrez **Épisodes** et **Événements**. Chaque début d'alarme vise le premier événement dans les 30 minutes suivantes. Un signal continu forme un seul épisode. Le premier avertissement compte comme détection, les suivants comme répétitions. Les lacunes et changements de campagne interrompent la séquence.
4. Vérifiez **Couverture**. Le rappel exige un historique complet et une fausse alarme exige un horizon futur complet. L'exemple donne 39 détections, 29 événements manqués et 121 fausses alarmes sur 352 heures couvertes, soit environ 0,344 fausse alarme par heure.

#### Prévoir un événement par régression logistique

![Validation chronologique et étalonnage](images/guide/08-logistique.png)

1. Sélectionnez **Prédire un événement**. Gardez le même horodatage, les campagnes et les débuts confirmés. Sélectionnez `vibration` comme seule mesure disponible à l'instant de prévision. Excluez les résultats de l'inspection et toute variable dérivée de mesures futures.
2. Choisissez la campagne 49 comme **Première campagne de validation**. Conservez 15 minutes et 2 pas. Fixez le seuil illustratif à 0,15 avant le calcul. Renseignez la source des événements et activez **Afficher les résultats**.
3. Examinez **Fenêtres par période**. L'apprentissage utilise 1 056 fenêtres et la validation 352. Aucune campagne ni fenêtre de prédiction ne traverse la coupure. Les mesures sont standardisées sur l'apprentissage. Le modèle logistique régularisé estime la probabilité d'au moins un événement dans les deux prochains pas.
4. Comparez **Prévisions en validation** au taux constant d'apprentissage. Le score de Brier passe d'environ 0,0873 à 0,0833. Un score plus faible indique une erreur quadratique de probabilité plus faible. Les fenêtres se chevauchent. Utilisez également les résultats par épisode, qui comptent chaque événement au plus une fois.
5. Ouvrez **Étalonnage**, **Coefficients** et **Prévisions détaillées**. Comparez les fréquences observées aux probabilités moyennes. Un rapport de cotes supérieur à 1 indique une hausse des cotes pour une unité supplémentaire, toutes choses égales par ailleurs. Tout réglage guidé par la validation nécessite une nouvelle période indépendante d'évaluation.

Pour chaque étude, **Télécharger les réglages et résultats (JSON)** conserve les paramètres et les tableaux. Gardez également le fichier source et la sélection active dans un emplacement privé. Les résultats peuvent contenir des horodatages et des identifiants de campagnes.

### Références des drapeaux et exclusions

![Choix de la plage de référence](images/guide/21-drapeaux.png)

1. Dans **Analyse énergétique → Données et préparation**, allez à **1.4 Variables, anomalies et filtres → Drapeaux**. Sélectionnez la mesure et l’une des méthodes suivantes.
   - **IQR** utilise les quartiles. Avec un multiplicateur de 1,5, les limites valent Q1 − 1,5 × (Q3 − Q1) et Q3 + 1,5 × (Q3 − Q1).
   - **Écart-type échantillon** centre les limites sur la moyenne et ajoute ou retranche le nombre choisi d’écarts-types. Il faut au moins deux mesures disponibles.
2. Vérifiez **Multiplicateur** et **Côté**. Choisissez `both` pour les deux côtés, `lower` pour les valeurs sous la borne basse ou `upper` pour les valeurs au-dessus de la borne haute. Une valeur égale à la limite reste dans la plage.
3. Sous **Référence des seuils**, choisissez **Plage d’entraînement**. Sélectionnez le début inclus et la fin exclue en UTC. Par exemple, si la validation commence le 22 mars à 04 h UTC, terminez la référence à cette date ou avant. Le calcul utilise les valeurs disponibles avant l’application des filtres. Les mêmes limites s’appliquent ensuite à toutes les périodes. Réservez **Toutes les valeurs disponibles (exploration)** aux aperçus descriptifs.
4. Saisissez la **Raison du repérage**, cliquez sur **Ajouter le drapeau**, puis sur **Appliquer et enregistrer les variables/filtres**. Examinez les seuils et les dates sous **Revue distincte des drapeaux persistés**. Vérifiez dans les journaux d’exploitation ce que représente chaque anomalie. Le drapeau seul conserve toutes les lignes.
5. Pour une exclusion justifiée, choisissez **Filtres → Exclure un drapeau revu**. Sélectionnez le drapeau, saisissez la raison, vérifiez **Actif**, puis cliquez sur **Ajouter le filtre**. Réappliquez les recettes. Contrôlez les décomptes et les dates sous **Audit avant/après par filtre**. Une exclusion fondée sur la consommation observée peut retirer des journées difficiles à prévoir et rendre l’erreur de validation trop optimiste.
6. Pour corriger un ancien projet, réglez les deux dates dans **Drapeaux**, ouvrez **Réviser la référence d’un drapeau existant**, sélectionnez le drapeau et cliquez sur **Affecter cette plage au drapeau**. Réappliquez les recettes puis contrôlez de nouveau les exclusions. Le candidat historique conserve ses résultats et signale toute référence qui déborde de l’entraînement.

### Validation et interprétation des résultats énergétiques

![Population de la matrice de Pearson](images/guide/17-populations.png)

1. Dans **Analyse énergétique → Modèles OLS et PLS**, sélectionnez la cible Y, les termes X et le nombre de composantes PLS. Choisissez **Une coupure** pour fixer le début de la validation ou **Plages explicites** pour isoler deux périodes. Le début de chaque plage est inclus et sa fin exclue. La référence de chaque drapeau qui exclut des lignes doit tenir entièrement dans l’entraînement. Une plage qui déborde empêche le nouvel ajustement.
2. Si vous avez utilisé la validation pour sélectionner des variables, des filtres ou des composantes, cochez **Validation réutilisée pour choisir le modèle**. Réservez alors une autre période intacte pour la vérification finale. Nommez le candidat puis cliquez sur **Ajuster OLS + PLS et sauvegarder**.
3. Dans **Résultats et export**, sélectionnez le candidat. Lisez le bilan OLS et les vérifications en attente. Un critère en échec est signalé en rouge. Les points à revoir restent visibles même si les critères quantitatifs sont satisfaits. Vérifiez le détail dans l’onglet **OLS**. Le statut de la méthode PLS reste distinct.
4. Sous **Population de la matrice de Pearson**, examinez **Entraînement** puis **Validation**. Comparez les effectifs, le signe et l’amplitude de chaque association. Ouvrez **Valeurs de la matrice affichée** pour lire les coefficients. Une case vide correspond à une corrélation indéfinie, par exemple quand la mesure ne varie pas. L’option **Ensemble descriptif** peut masquer un changement de régime.
5. Ouvrez **Références des drapeaux avant filtrage**. Vérifiez les dates, l’unité, l’effectif et les deux limites. La valeur `True` repère chaque période utilisée pour estimer le seuil. Les lignes qui ont servi à la régression se trouvent dans **Exclusions et lignes**.
6. Choisissez **Télécharger le rapport HTML autonome** ou **Télécharger le classeur XLSX**. Les deux exports contiennent les trois matrices. Les feuilles `Correlation`, `Correlation_Validation` et `Correlation_Ensemble` correspondent respectivement à l’entraînement, à la validation et à leur réunion. La feuille `Summary` précise les effectifs. Les feuilles `Flag_References` et `Flag_Reference_Rows` documentent les drapeaux actifs.

**Exemple reproductible sur les données simulées du projet.** Le scénario `run_sanitized_walkthrough` calcule les limites IQR de `target_energy_mwh` avec 79 mesures comprises entre le 2 janvier 2026 à 05 h UTC et le 22 mars 2026 à 04 h UTC, fin exclue. Les limites sont de 643,75 et 975,59 MWh. Après les filtres et la sélection des lignes complètes, le candidat utilise 74 jours en entraînement et 28 en validation. La corrélation entre production et énergie passe de 0,9860 à 0,9997. Ce jeu sert à vérifier le calcul et les écrans. Ces limites ne constituent pas des seuils d’exploitation pour l’usine.

### Examiner une régression OLS

Dans **Analyse énergétique → Résultats et export**, choisissez **Candidat détaillé** puis cochez **Examiner la régression OLS**. PlantMV reconstruit les lignes du candidat, vérifie les dates et les prédictions archivées, puis calcule les variantes en mémoire. Si le contrôle échoue, ouvrez une copie intacte du projet. Aucune simulation ne remplace le candidat ni ses contrôles de conformité.

#### Vérifier l’influence d’une journée

![Influence de la journée de 23 heures](images/guide/18-influence.png)

1. Dans **Influence des observations**, choisissez une période d’entraînement. La liste commence par la plus grande distance de Cook. Le levier décrit une combinaison inhabituelle de prédicteurs. Le résidu studentisé interne rapporte l’écart de prédiction à son écart-type estimé en tenant compte du levier.
2. Repérez le point orange dans les trois graphiques. Cherchez une rupture dans le temps, une dispersion croissante avec le niveau prédit ou un écart à la droite attendue dans le diagramme quantile-quantile.
3. Ouvrez **Mesures de la période et classement complet**. Vérifiez les conditions de production, les heures couvertes et les interventions consignées. Un levier unitaire ou une variance résiduelle presque nulle peut empêcher le calcul de l’influence.
4. Cochez **Simuler le retrait de la période choisie** et documentez le motif. Comparez la RMSE de prédiction et le biais sur les mêmes dates ultérieures. Ouvrez **Prévisions de validation avec et sans retrait** pour examiner chaque différence. Une baisse d’erreur, à elle seule, ne justifie aucune exclusion.

#### Mesurer l’apport des prédicteurs

![Comparaison des prédicteurs sur les mêmes jours](images/guide/19-blocs.png)

1. Ouvrez **Ordre des blocs et retard maximal**. Affectez le bloc 1 à la charge, le bloc 2 à la composition de la matière, puis le bloc 3 aux autres conditions. Les termes de même numéro entrent ensemble. Les interactions devraient normalement suivre leurs composantes.
2. Consultez **Blocs de prédicteurs**. Toutes les étapes utilisent les dates complètes pour l’ensemble des termes. Vérifiez l’effectif perdu, puis comparez le gain de R² à l’entraînement à la variation de RMSE en validation. Une variation négative indique une amélioration de la prédiction. Un biais négatif indique une surestimation moyenne.
3. Comparez les signes et les amplitudes des coefficients. Le dernier bloc doit retrouver le modèle complet. Si ces résultats servent à choisir les termes, marquez la validation comme réutilisée au prochain ajustement et gardez une période indépendante pour la vérification finale.

#### Examiner les résidus et conserver le diagnostic

![Erreurs-types et corrélations par retard](images/guide/20-residus.png)

1. Réglez **Retard maximal en périodes**, par exemple 7 pour une semaine de données quotidiennes. Dans **Dépendance des résidus**, lisez les heures réellement écoulées et les nombres de paires. Ouvrez **Séquences d’entraînement continues** pour repérer les interruptions. Aucune paire ne traverse une lacune.
2. Comparez les erreurs-types classiques, HC3 pour une variance non constante et HAC pour une dépendance temporelle éventuelle. HAC exige ici des intervalles réguliers sans lacune et un retard inférieur à l’effectif. Les colonnes robustes sont exploratoires. Elles ne modifient ni les tests OLS enregistrés ni les résultats PLS.
3. Cliquez sur **Télécharger le diagnostic OLS en JSON**. Le fichier conserve les paramètres, les dates, les tableaux, les prévisions et le motif d’une simulation active. Protégez-le comme le projet source.

#### Exemple reproductible avec passage à l’heure avancée

Pour créer un projet synthétique indépendant, lancez cette commande depuis la racine de PlantMV avec les dépendances installées. Utilisez un nouveau dossier sous le répertoire de projets par défaut.

```sh
uv run --no-sync python -c "from pathlib import Path; from plant_energy_modeler.workbench import run_sanitized_walkthrough; run_sanitized_walkthrough(Path('projects/ExempleOLS'))"
```

Ouvrez **ExempleOLS**, puis examinez le candidat avec les réglages initiaux. Les 74 jours d’entraînement et 28 jours de validation donnent des RMSE de validation de 9,512, 6,108 puis 2,020 MWh/j quand la température puis son interaction avec la production entrent dans le modèle. Le 8 mars 2026 dure 23 heures à Toronto. Son résidu atteint −32,12 MWh et sa distance de Cook vaut environ 0,601. Simuler son retrait ramène la RMSE à 0,296 MWh/j. Cette journée civile est valide. Vérifiez d’abord si le modèle doit tenir compte de la durée réelle du jour.

#### Application à un historique de production

Sur une copie de travail locale, comparez successivement un indicateur de charge, un indicateur de composition pondéré par la charge, puis la vitesse et le débit matière de la machine. Pour la composition pondérée, calculez le produit heure par heure avant la moyenne quotidienne. Fixez le calendrier de validation et les règles d’admissibilité avant la comparaison. Un OLS quotidien avec constante libre et une équation énergétique figée pondérée par la durée du jour répondent à des spécifications différentes.
