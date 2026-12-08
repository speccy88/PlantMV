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
        "Chaque variable a son propre graphique et sa propre échelle verticale, "
        "et tous les graphiques couvrent la même période.",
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
