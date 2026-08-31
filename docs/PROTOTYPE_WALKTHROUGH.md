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

## Artefacts à conserver

Le dossier du projet contient `project.json`, la source locale, les trois artefacts de préparation,
les quatre artefacts de variables/filtres, un historique JSONL append-only, et sept artefacts par
candidat. Les projets générés sont ignorés par Git et ne doivent pas être ajoutés au dépôt.
