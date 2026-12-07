# Tester un modèle énergétique figé dans PlantMV

Ce parcours permet de vérifier, avec un paquet ZIP au format R4, l’énergie de référence calculée pour les conditions de production de chaque jour. Vous comparerez cette énergie à la consommation mesurée, puis aux résultats archivés avec le modèle. L’équation et ses coefficients restent ceux de la version importée.

## 1. Importer le paquet dans un projet

1. Depuis l’accueil de PlantMV, cliquez sur **Nouveau** pour créer un projet de test ou sur **Ouvrir** pour retrouver un projet.
2. Dans la barre latérale, ouvrez **Analyse énergétique**, puis **Modèle énergétique figé**.
3. Sous **Importer un paquet de modèle**, choisissez le ZIP d’origine dans **Paquet du modèle (.zip)**. Gardez l’archive intacte et cliquez sur **Importer le paquet**.
4. Attendez le message « Le paquet validé est enregistré dans ce projet. » Le projet conserve un paquet de données et de définitions. L’importation d’une autre version remplace cette copie après validation. Pour conserver deux versions côte à côte, importez chacune dans un projet distinct. Pour reprendre le test, rouvrez le projet voulu et revenez à **Modèle énergétique figé**.

Dans un paquet R4, `modeles/modeles.json` fournit les termes de chaque modèle, les coefficients et les statistiques de référence. `modeles/filtres.json` décrit les règles de sélection des jours et le tarif applicable. Les tables quotidiennes de référence et de suivi figurent dans `donnees/`. PlantMV lit ces fichiers directement dans l’archive. Vous pouvez conserver le ZIP original pour identifier la version utilisée lors du contrôle.

## 2. Examiner le modèle sur sa période de référence

1. Dans **Modèle à appliquer**, conservez le modèle principal proposé à l’ouverture du paquet. Les autres entrées permettent de tester d’autres équations sur les mêmes données.
2. Dans **Données à évaluer**, choisissez **Référence fournie dans le paquet** et conservez les bornes proposées dans **Début de la référence** et **Fin de la référence**.
3. Ouvrez **Coefficients figés et qualité de référence**. Repérez la constante et les termes employés par le modèle. Les indicateurs de qualité enregistrés dans le paquet décrivent l’ajustement historique.
4. Consultez **Résultats quotidiens**. Pour un jour retenu, comparez la consommation mesurée à la consommation calculée. Consultez aussi un jour écarté s’il y en a. Sur la période de référence, le masque historique du paquet détermine les jours retenus. L’indicateur **Écart de référence (MWh)** cumule les différences signées entre prévisions et mesures de ces jours.

Cette étape permet de vérifier que vous avez choisi la bonne équation et de situer ses écarts sur les données historiques utilisées pour l’établir. Pour examiner son comportement sur la période suivante, passez aux données de suivi.

## 3. Évaluer les données de suivi

1. Gardez le même modèle. Dans **Données à évaluer**, choisissez **Suivi fourni dans le paquet** et conservez les dates du suivi complet.
2. Lisez **Jours retenus**. Le premier nombre compte les journées admissibles, le second toutes les journées disponibles dans la plage. Ouvrez **Qualité des journées** pour voir les motifs d’exclusion, par exemple l’arrêt ou la faible charge et les mesures incomplètes. La couverture énergétique indique la part de l’énergie observée correspondant aux jours retenus.
3. Pour examiner un mois ou un incident, choisissez **Début du suivi** et **Fin du suivi** dans les calendriers. Les deux dates sont incluses. Les indicateurs et le cumul sont recalculés sur la plage choisie. Cliquez sur **Toute la période** pour revenir au suivi complet et comparer le calcul à l’archive.

Sur le graphique, survolez une journée retenue pour lire les deux courbes. La référence ajustée est la consommation prévue pour les conditions de ce jour de suivi. Le calcul multiplie la puissance moyenne prévue par les heures réelles de la journée locale, y compris lors d’un changement d’heure. L’équation applique ses coefficients figés aux termes quotidiens fournis. Les termes dérivés, comme les interactions de catégories, figurent déjà dans la table quotidienne.

## 4. Lire les résultats et les unités

| Résultat | Interprétation |
|---|---|
| Énergie mesurée (MWh) | Consommation observée pour les jours retenus. |
| Référence ajustée (MWh) | Consommation que prévoit le modèle de référence pour les conditions observées et la durée réelle de ces mêmes jours. |
| Économies (MWh) | Référence ajustée moins énergie mesurée. Un résultat positif indique une consommation sous la référence. Un résultat négatif indique un dépassement et réduit le total. |
| Incertitude (MWh) et FSU nominale (%) | La convention de l’archive utilise les statistiques du modèle sur la référence pour estimer l’incertitude du suivi. Pour un total d’économies positif, la FSU exprime cette incertitude en pourcentage des économies. Elle est indéfinie si ce total est nul ou négatif. |
| Équivalent tarifaire estimé (CAD) | Le montant convertit les économies en kWh, puis applique le tarif du paquet. Un MWh correspond à 1 000 kWh. |

Dépliez **Résultats mensuels** pour localiser les périodes qui contribuent au total. Sous **Résultats quotidiens**, réglez **Journées du tableau** sur **Journées exclues** pour examiner les dates écartées. **Exporter les résultats quotidiens (CSV)** reprend la sélection du tableau. Choisissez **Toutes les journées** pour exporter aussi bien les jours retenus que les jours exclus.

## 5. Contrôler la reproduction du résultat archivé

1. Sélectionnez **Suivi fourni dans le paquet**, le modèle à vérifier et toute la période.
2. Ouvrez **Contrôle avec les résultats archivés**. Si le paquet contient un comparatif pour le modèle, chaque ligne présente les valeurs **Archivé** et **Recalculé**. La colonne **Écart** correspond à la différence entre le recalcul et l’archive. La mention **Concordant** tient compte de la tolérance numérique affichée. Commencez par le nombre de jours retenus. Comparez ensuite l’énergie mesurée et la référence ajustée, puis les économies.
3. En cas d’écart, vérifiez la version du ZIP, le modèle sélectionné et les deux bornes de la période. Consultez les codes de qualité et les lignes quotidiennes pour retrouver les jours concernés.
4. Pour comparer une autre équation, changez **Modèle à appliquer**, conservez la même plage de dates et vérifiez de nouveau le nombre de jours retenus.

Un accord avec l’archive établit que le calcul reproduit le résultat du paquet pour le périmètre choisi. L’interprétation d’un écart énergétique dépend aussi des conditions d’exploitation et de la représentativité de la période. Le module calcule les économies sur les jours admissibles et conserve les valeurs négatives. Toute extrapolation à d’autres jours ou tout montant versé relève d’une étude distincte.
