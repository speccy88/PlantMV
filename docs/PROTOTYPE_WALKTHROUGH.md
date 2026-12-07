# PlantMV 0.1.0 — Parcours du prototype

Ce parcours utilise uniquement des données synthétiques et ne demande aucune modification de code.

## Démarrer

Depuis la racine du dépôt :

```bash
uv sync --extra dev
uv run streamlit run app.py
```

Le navigateur ouvre normalement `http://localhost:8501`.

## Parcours assaini en un clic

1. Dans **Dossier du projet**, entrez un nouveau dossier, par exemple
   `projects/demonstration-assainie`.
2. Cliquez **Exécuter l’exemple assaini**.
3. Attendez la fin du parcours. L’application crée environ 109 jours synthétiques, incluant le jour
   de 23 heures du passage à l’heure avancée de Toronto.
4. Le résultat s’ouvre dans **Résultats et export**.

Vérifiez les éléments suivants :

- quatre lignes de comparaison : OLS/PLS × entraînement/validation;
- l’étiquette OLS de dépistage quantitatif, sans affirmation de base officielle;
- l’étiquette exacte **PLS candidate — Hydro-Québec method review required**;
- les coefficients OLS, Student-t, p-values, intervalles, VIF et vérifications orientées guide;
- les coefficients PLS en espace original, VIP, scores, poids, chargements et rotations;
- les graphiques réel/prédit, prédit/réel, résidus, corrélation, VIP, chargements et scores;
- l’audit des sept types de filtres P0 et le masque inclus/exclus;
- les deux boutons d’export HTML et XLSX.

Fermez ensuite l’application, relancez la commande, saisissez le même dossier et cliquez **Ouvrir**.
Le candidat et ses résultats réapparaissent depuis les artefacts sauvegardés, sans réajustement.

## Parcours avec un fichier réel ou assaini

### 1. Données et préparation

1. Choisissez **Nouveau**, puis téléversez un CSV, XLSX ou Parquet.
2. Enregistrez la copie locale; un nom assaini et un identifiant de contenu évitent les chemins
   temporaires du navigateur.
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
   retard positif ou moyenne mobile arrière. Chaque variable exige une raison procédé.
2. Ajoutez un drapeau IQR ou écart-type. Un drapeau est seulement un aperçu.
3. Ajoutez des filtres explicites et motivés : plage, non-manquant, minimum, maximum, arrêt,
   drapeau revu ou exclusion manuelle exacte.
4. Appliquez les recettes. Examinez le compte avant/après de chaque règle et le masque Parquet.

### 3. Modèles

1. Choisissez Y et jusqu’à cinq termes X par défaut.
2. Choisissez une coupure chronologique ou des plages explicites; aucune coupure aléatoire n’est
   offerte.
3. Déclarez si la validation a déjà servi à choisir le modèle.
4. Choisissez le nombre de composantes PLS et un nom de candidat unique.
5. Cliquez **Ajuster OLS + PLS et sauvegarder**. Les deux méthodes utilisent exactement les mêmes
   observations complètes et la même séparation.

### 4. Résultats et export

1. Comparez un ou plusieurs candidats sauvegardés. Cette table lit l’historique et ne réajuste pas.
2. Sélectionnez un candidat pour les diagnostics complets.
3. Téléchargez le rapport HTML autonome et le classeur XLSX.

## Analyse en composantes principales

1. Ouvrez **Analyse multivariée**. Téléversez un classeur XLSX et enregistrez sa copie locale.
   Pour un classeur déjà présent dans `data/`, utilisez **Importer un classeur du dossier data/**.
2. Choisissez la feuille. PlantMV présélectionne `Data` lorsqu’elle existe. Les sources importées
   sont accessibles en rouvrant le dossier du projet.
3. Sélectionnez les colonnes numériques à projeter. La coloration des scores peut utiliser une
   autre colonne numérique du fichier. Pour les classeurs BLRB, `FIC_vapeur` est la colonne de
   débit de vapeur en t/h.
4. Comparez les deux graphiques. Les scores positionnent les observations et les coefficients
   positionnent les variables. Les axes indiquent la variance expliquée par chaque composante.

Le calcul centre et réduit les variables sélectionnées et utilise leurs observations complètes
avec des valeurs finies. L’ellipse est délimitée par le 95e percentile des distances des scores
standardisés. Elle apparaît lorsque la projection comporte deux dimensions de variance non nulle.

## Séries temporelles

1. Dans **Analyse multivariée**, choisissez **Séries temporelles**. Importez un fichier ou
   sélectionnez une source du projet. Pour un classeur BLRB, la feuille `Data` contient les
   mesures et `Time` donne l’horodatage.
2. Sélectionnez les variables à tracer. Le catalogue affiche le nombre de mesures disponibles,
   les dates du premier et du dernier relevé et les unités documentées dans le classeur.
3. Dans **Période affichée**, choisissez le début et la fin avec les calendriers et les champs
   d’heure. **Toute la période** rétablit les bornes du fichier. Les heures avec un décalage
   explicite sont affichées en UTC. Les heures sans fuseau gardent leur valeur dans le fichier.
4. Choisissez des points ou des courbes. Les panneaux séparés partagent la période X et proposent
   chacun des **Bornes Y**. Laissez une borne vide pour utiliser l’échelle automatique. Le mode
   **Superposer les variables (axe Y commun)** affiche les mesures sur la même échelle.
5. Consultez **Distribution et statistiques** pour décrire une variable sur la période choisie.
   Les bornes Y ajustent le graphique et les statistiques utilisent toutes les mesures valides
   de la période X.

Les graphiques utilisent les valeurs et les horodatages disponibles dans le fichier. Les courbes
s’interrompent aux cellules manquantes et les observations de chaque variable sont traitées
indépendamment.

## Groupes d’observations et filtres partagés

1. Sur une série temporelle ou dans **Projection des observations**, cliquez sur un point ou
   utilisez le rectangle ou le lasso de la barre du graphique.
2. Dans **Sélection et groupes**, donnez un nom à la sélection, puis choisissez sa couleur,
   son symbole et sa taille. Enregistrez le groupe. La même observation utilise le style du
   groupe dans les deux vues de la même feuille. L’ajout à un groupe réaffecte les observations
   qui étaient déjà membres d’un autre groupe.
3. Dans **Filtres communs aux graphiques**, masquez les groupes, isolez la sélection ou
   définissez des bornes sur une ou plusieurs variables. Les filtres portent sur l’affichage.
   Le calcul de l’ACP utilise les lignes complètes des variables sélectionnées dans la feuille.
4. Dans l’ACP, ouvrez **Contributions au score moyen** et choisissez un groupe ou la sélection
   active. Les contributions signées d’un axe s’additionnent pour donner son score moyen.

Les groupes sont enregistrés dans le dossier du projet, pour le fichier et la feuille analysés.
Une même observation peut apparaître dans une seule des deux vues si l’autre utilise une période
différente ou une variable manquante sur cette ligne.

## Prétraitement et comparaison des données

1. Dans **Étapes de prétraitement**, choisissez **Rognage de la sélection** après avoir sélectionné
   les observations dans un graphique. Indiquez le motif. L’étape retire les lignes sélectionnées
   de la vue préparée. Le fichier importé est conservé.
2. Ajoutez **Bornes fixes** sur une variable. L’exercice BLRB utilise `AIC_oxygene` entre 0,8 et
   1,2, bornes incluses. Le journal indique combien de lignes chaque étape conserve.
3. Ajoutez **Lissage EWMA** et indiquez la variable et son horodatage. L’exercice utilise une
   fenêtre de 120 observations et un poids de 0,01. PlantMV initialise le lissage à la mesure
   la plus ancienne dans chaque fenêtre et le redémarre après une valeur manquante.
4. Basculez entre **Brutes** et **Préparées** pour examiner l’effet des étapes dans les graphiques
   ou l’ACP. Dans **Synthèse**, enregistrez un commentaire et comparez les matrices de Pearson
   côte à côte. Les infobulles indiquent le nombre de paires valides de chaque corrélation.

## Artefacts à conserver

Le dossier du projet contient `project.json`, la source locale, les trois artefacts de préparation,
les quatre artefacts de variables/filtres, un historique JSONL append-only, et sept artefacts par
candidat. Les projets générés sont ignorés par Git et ne doivent pas être ajoutés au dépôt.
