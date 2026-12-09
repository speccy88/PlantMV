# ruff: noqa: RUF001
"""Descriptions des feuilles proposées à la création dans PlantMV."""

from dataclasses import dataclass

from plant_energy_modeler.analysis_sheets import SheetKind


@dataclass(frozen=True)
class SheetHelp:
    purpose: str
    contents: str
    image_alt: str


SHEET_HELP: dict[SheetKind, SheetHelp] = {
    "custom": SheetHelp(
        "Quels graphiques et tableaux voulez-vous consulter ensemble ?",
        "Cochez les éléments à afficher, choisissez leur ordre et placez deux éléments "
        "côte à côte. Deux copies d’un graphique peuvent conserver des zooms différents.",
        "Deux projections des mêmes observations, colorées par régime et par débit de vapeur.",
    ),
    "variables": SheetHelp(
        "Quelles variables sont disponibles et lesquelles ont des données manquantes ?",
        "Le catalogue indique le type de chaque variable, le nombre de valeurs disponibles "
        "et si la colonne est complète, partielle ou vide.",
        "Catalogue présentant le type et la disponibilité de chaque variable.",
    ),
    "data": SheetHelp(
        "Quelles valeurs ont été relevées pour une observation donnée ?",
        "Chaque ligne présente les valeurs d’une observation visible à l’étape de préparation "
        "choisie, ainsi que son groupe si elle en a un.",
        "Tableau d’observations avec les mesures en colonnes et le groupe de chaque ligne.",
    ),
    "detail": SheetHelp(
        "À quel moment une mesure atteint-elle un pic ou change-t-elle de niveau ?",
        "Le tracé suit une variable dans le temps, et l’histogramme résume ses valeurs "
        "sur la période choisie.",
        "Série temporelle d’une seule mesure.",
    ),
    "grid": SheetHelp(
        "Quelles mesures changent pendant la même période ?",
        "Comparez des mesures sur la même période. Personnalisez la grille pour choisir les "
        "graphiques visibles, leurs courbes, leurs couleurs et leurs échelles verticales.",
        "Grille de graphiques temporels avec une variable par panneau.",
    ),
    "overlay": SheetHelp(
        "Les pics de plusieurs mesures surviennent-ils au même moment ?",
        "Les séries se superposent sur le même axe du temps, avec une échelle verticale "
        "commune ou une échelle par variable.",
        "Plusieurs séries de mesures superposées sur un même axe du temps.",
    ),
    "scatter": SheetHelp(
        "Comment une mesure varie-t-elle en fonction d’une autre ?",
        "Chaque point réunit les deux valeurs d’une observation, et une droite de régression "
        "facultative résume leur relation linéaire.",
        "Nuage de points avec une variable sur chaque axe.",
    ),
    "quartiles": SheetHelp(
        "Comment la médiane et la dispersion d’une mesure changent-elles d’un groupe à l’autre ?",
        "Chaque boîte montre les deux quartiles qui encadrent la médiane, et les points "
        "au-delà des moustaches permettent de repérer les valeurs atypiques.",
        "Boîtes à moustaches comparant la distribution d’une mesure entre groupes.",
    ),
    "correlations": SheetHelp(
        "Quelles paires de variables présentent les liens linéaires les plus marqués ?",
        "Affichez la matrice de Pearson ou classez les variables selon leur corrélation avec "
        "une référence. Cliquez sur une cellule ou une barre pour examiner le nuage de points.",
        "Matrice de corrélation de Pearson entre plusieurs variables.",
    ),
    "statistics": SheetHelp(
        "Quels sont le niveau moyen et la dispersion de chaque mesure dans l’ensemble retenu ?",
        "Le tableau présente une ligne par variable numérique et permet de choisir les "
        "indicateurs affichés, dont l’effectif, la moyenne, l’écart-type et les quartiles.",
        "Tableau de statistiques descriptives avec une ligne par variable.",
    ),
    "group_statistics": SheetHelp(
        "Dans quel groupe la mesure est-elle plus élevée ou plus dispersée ?",
        "Le tableau calcule les mêmes indicateurs pour chaque groupe choisi, afin de comparer "
        "les effectifs, les moyennes ou les quartiles.",
        "Statistiques d’une même mesure réparties par groupe d’observations.",
    ),
    "pca": SheetHelp(
        "Quels groupes d’observations se distinguent quand on examine plusieurs mesures ensemble ?",
        "Les deux graphiques projettent les observations et les variables sur les deux "
        "premières composantes principales des mesures centrées et réduites. "
        "Dans « Données à afficher », choisissez les données brutes ou l’étape de préparation "
        "à utiliser pour calculer les projections.",
        "Projections des observations et des variables sur les deux premiers axes de l’ACP.",
    ),
    "summary": SheetHelp(
        "Comment le prétraitement modifie-t-il les relations entre les variables ?",
        "Comparez les corrélations d’une étape à celles des données brutes, calculées "
        "avant les filtres d’affichage. Vous pouvez commenter les changements observés.",
        "Deux matrices de corrélation comparant les mesures avant et après préparation.",
    ),
    "diagnostics": SheetHelp(
        "Quelles observations s’écartent du fonctionnement de référence et quelles mesures "
        "contribuent à ces écarts ?",
        "T² indique un déplacement dans les composantes retenues. SPE indique une erreur de "
        "reconstruction. Sélectionnez un point ou une région, puis ouvrez l’inspecteur pour "
        "retrouver les mesures, leurs contributions et leurs groupes.",
        "Indicateurs de diagnostic T² et SPE d’un modèle ACP.",
    ),
    "predictive": SheetHelp(
        "Avec quelle précision peut-on estimer une mesure du procédé ou prévoir son évolution ?",
        "Comparez les prévisions, examinez l’apport des mesures du procédé ou estimez un capteur "
        "pendant des coupures simulées.",
        "Comparaison des valeurs mesurées et prédites pour une sortie du procédé.",
    ),
    "monitoring": SheetHelp(
        "Quand le procédé dépasse-t-il les limites de fonctionnement choisies ?",
        "Suivez les signaux et les alarmes, ou comparez un indicateur à sa valeur attendue "
        "dans les conditions de fonctionnement sain.",
        "Suivi de signaux du procédé avec leurs limites de surveillance.",
    ),
}


PANEL_SECTIONS: dict[str, tuple[str, ...]] = {
    "Données et statistiques": (
        "variables",
        "data",
        "statistics",
        "group_statistics",
        "distribution",
        "quartiles",
        "summary",
    ),
    "Séries temporelles et relations entre variables": (
        "detail",
        "grid",
        "overlay",
        "scatter",
        "correlations",
        "reference_correlations",
    ),
    "Projections et validation ACP": (
        "pca_scores",
        "pca_loadings",
        "pca_biplot",
        "pca_variance",
        "pca_component",
        "pca_validation",
    ),
    "Diagnostics ACP": (
        "pca_t2",
        "pca_spe",
        "pca_indicators",
        "pca_contributions",
        "pca_inspector",
        "pca_reconstruction",
        "pca_regimes",
        "pca_matched",
        "pca_clusters",
        "pca_performance",
        "pca_model_comparison",
        "pca_episodes",
        "pca_contribution_map",
        "pca_drift",
        "pca_report",
    ),
    "Tableaux ACP": (
        "pca_eigenvalues",
        "pca_covariance",
        "pca_eigenvectors",
        "pca_standardized",
        "pca_score_table",
    ),
    "Prédiction et surveillance": (
        "predictive",
        "forecast",
        "monitoring",
        "monitoring_run",
        "maintenance",
    ),
}

PANEL_HELP: dict[str, str] = {
    **{kind: description.contents for kind, description in SHEET_HELP.items()},
    "detail": "Suivez une mesure dans le temps pour dater un pic ou un changement de niveau.",
    "distribution": "Comptez les observations dans chaque classe de valeurs d’une mesure.",
    "correlations": "Comparez les coefficients de Pearson entre toutes les paires de variables.",
    "reference_correlations": "Classez les variables selon leur corrélation avec une référence.",
    "pca_scores": "Situez chaque observation sur deux composantes. Sélectionnez des points "
    "pour retrouver les mêmes observations dans les graphiques des variables.",
    "pca_loadings": "Comparez les coefficients des variables sur deux composantes principales.",
    "pca_biplot": "Affichez les observations et les directions des variables sur un même plan.",
    "pca_variance": (
        "Comparez la variance expliquée (R²) et la capacité de reconstruction en validation "
        "croisée (Q²) pour chaque nombre de composantes retenues."
    ),
    "pca_component": "Repérez les variables qui déterminent une composante et examinez ses scores.",
    "pca_validation": "Vérifiez le rang du modèle et la qualité de la reconstruction.",
    "pca_t2": "Repérez les observations éloignées de la référence dans les composantes retenues.",
    "pca_spe": "Repérez les observations dont les mesures sont mal reconstruites par le modèle.",
    "pca_indicators": "Comparez le T² et le SPE sur les mêmes observations avec leurs seuils.",
    "pca_contributions": "Identifiez les mesures qui contribuent au T² ou au SPE d’une sélection.",
    "pca_inspector": "Examinez les mesures, les scores et les écarts d’une observation.",
    "pca_reconstruction": "Comparez les mesures observées aux valeurs reconstruites par le modèle.",
    "pca_regimes": "Comparez les niveaux et la dispersion des mesures de deux groupes.",
    "pca_matched": "Recherchez des observations historiques proches d’une condition donnée.",
    "pca_clusters": "Identifiez des classes d’observations à partir de leurs scores.",
    "pca_performance": "Comparez les profils aux valeurs hautes et basses d’un indicateur.",
    "pca_model_comparison": "Comparez les modèles sur des données de validation indépendantes.",
    "pca_episodes": "Regroupez les dépassements des seuils T² ou SPE en épisodes dans le temps.",
    "pca_contribution_map": "Suivez les contributions de chaque variable sur une carte temporelle.",
    "pca_drift": "Examinez les changements de niveau et de corrélation sur des fenêtres mobiles.",
    "pca_report": "Rassemblez les figures, tableaux et notes d’une investigation.",
    "pca_eigenvalues": "Lisez la valeur propre et le pourcentage de variance de chaque composante.",
    "pca_covariance": "Consultez les covariances des variables standardisées sur la référence.",
    "pca_eigenvectors": "Lisez les coefficients des variables pour chaque composante retenue.",
    "pca_standardized": "Consultez les mesures après centrage et réduction sur la référence.",
    "pca_score_table": "Retrouvez les coordonnées de chaque observation sur les composantes.",
    "predictive": "Estimez une variable à partir des autres mesures et évaluez les prédictions.",
    "forecast": "Utilisez les mesures passées pour prévoir les valeurs futures d’une série.",
    "monitoring": "Choisissez les signaux, limites et règles d’alarme d’une vue de surveillance.",
    "monitoring_run": "Affichez les signaux et alarmes d’une vue de surveillance enregistrée.",
    "maintenance": "Comparez un indicateur à sa valeur attendue en fonctionnement sain.",
}
