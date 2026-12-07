# Réaliser les exercices de la formation EXPLORE dans PlantMV

Les numéros de page ci-dessous correspondent à la position de la page dans le PDF. Certains numéros imprimés sur les diapositives sont décalés d’une unité. Les noms de fichiers et de colonnes correspondent aux données distribuées avec la formation de CanmetÉNERGIE de Varennes.

## Ouvrir un exercice

1. Cliquez sur **Nouveau**, entrez un **Nom du projet** et cliquez sur **Créer**. Pour reprendre un projet, cliquez sur **Ouvrir**, choisissez son nom et confirmez avec **Ouvrir le projet**. Dans **Espace de travail**, choisissez **Exercices de formation**. Sélectionnez le parcours dans **Exercice ou étude de cas** et cliquez sur **Ouvrir l’exercice**.
2. Pour travailler avec votre propre copie, ouvrez **Analyse multivariée**, importez le classeur et choisissez la feuille indiquée ci-dessous. Dans **Nouvelle analyse**, donnez un nom à votre travail et sélectionnez toutes les variables ou les mesures de l’exercice. Pour une série temporelle, vérifiez aussi la colonne de temps indiquée dans le guide. Plusieurs analyses peuvent utiliser la même feuille. Chacune conserve ses propres groupes, filtres et préparations.
3. Utilisez **Brutes** pour examiner la source. Après une opération de préparation, choisissez **Préparées** pour poursuivre avec les données transformées. **Étape intermédiaire** permet de reprendre l’analyse juste avant une opération précise.
4. Dans les graphiques interactifs, cliquez sur un point ou utilisez le rectangle ou le lasso. Ouvrez **Sélection et groupes** pour nommer le groupe et lui affecter une couleur, un symbole et une taille. Un groupe permet de retrouver les mêmes observations dans les séries temporelles et les scores.

## Prétraitement de la chaudière

*Exercices Prétraitement*, p. 10 à 18. Ouvrez `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`. L’horodatage est `Time`, avec des mesures toutes les dix minutes.

1. Dans **Séries temporelles**, tracez `FIC_LiqueurNoire`. Sélectionnez les chutes à examiner avec le rectangle ou le lasso. Le contour et le zoom restent visibles au relâchement de la souris. Dans **Étapes de prétraitement**, ajoutez un **Rognage de la sélection** avec un motif. Le nombre de lignes retirées dépend du contour tracé.
2. Ajoutez `AI_SO2Chem` aux **Variables à tracer**. Dans **Grille des variables**, cliquez sur **Ouvrir le détail** pour cette mesure. Choisissez **Points** et encadrez le plateau de valeurs élevées en août. Dans **Sélection et groupes**, nommez le groupe « Plateau SO₂ » et cliquez sur **Enregistrer le groupe**. Sur la même **Période affichée**, comparez la distribution et la médiane du groupe à celles des observations sans groupe dans **Distribution** et **Statistiques de groupes**.
3. Sur `AIC_oxygene`, appliquez **Bornes fixes** de 0,8 à 1,2, puis un **Lissage EWMA** avec `Time`, 120 observations et un poids de 0,01 pour la valeur la plus récente.
4. Dans **Synthèse**, enregistrez votre commentaire et comparez les corrélations avant et après préparation. Vérifiez les effectifs indiqués pour interpréter les différences.

Pour examiner les autres mesures pendant le plateau, ouvrez **Séries temporelles**, ajoutez `AIC_oxygene` aux variables à tracer et affichez la grille. Comparez `AI_SO2Chem`, `AIC_oxygene` et `FIC_LiqueurNoire` sur la même période avec une échelle Y propre à chaque mesure. Dans **ACP**, les points du groupe « Plateau SO₂ » gardent leur couleur, ce qui permet de retrouver ces relevés dans la projection des observations.

Le même classeur contient cinq mesures dont le nom commence par `FIC`. Pour les étudier en parallèle, créez une analyse avec ces cinq variables et une feuille de superposition avec des axes Y indépendants. Le parcours indique les noms, les unités et les valeurs d’un relevé de référence. [Superposer cinq débits de la chaudière](PROTOTYPE_WALKTHROUGH.md#superposer-cinq-débits-de-la-chaudière)

## ACP des plaquettes de silicium

*Exercices ACP*, p. 4 à 11. Ouvrez `Plaquettes de scilicium.xlsx`, feuille `Wafer data`. Le classeur contient 184 observations espacées de cinq minutes.

1. Dans **Diagnostics ACP**, avec **Brutes**, sélectionnez `G1` à `G9` dans **Mesures du modèle ACP**, retenez deux composantes et cliquez sur **Ajuster le modèle ACP**. Gardez `DateTime` comme repère temporel.
2. Ouvrez **Projections et validation** et consultez R² et Q² par nombre de composantes. R² mesure la variance reproduite sur l’ajustement. Q² évalue la reconstruction de données tenues à l’écart du calcul concerné. Examinez les scores des observations et les poids des variables sur les mêmes axes.
3. Dans **Indicateurs T² et SPE**, cliquez sur **Sélectionner le maximum de T²** et enregistrez-le dans un groupe. Pour les deux composantes et les neuf mesures du classeur brut, il se situe le 1er janvier 2001 à 03 h 10. Dans **Contributions et mesures**, choisissez le groupe comme **Profil à examiner** et consultez les mesures individuelles. Plusieurs capteurs se déplacent ensemble.
4. Sélectionnez l’extrême de SPE à droite du graphique, vers 12 h 50 le même jour. Consultez les contributions résiduelles, puis la série de `G6`. Pour cet ajustement, `G6` apporte la contribution résiduelle la plus élevée. Le diagnostic oriente l’examen de ce capteur.

Pour conserver l’ajustement, ouvrez **Enregistrer l’analyse ACP dans le projet**, donnez-lui un nom et enregistrez-la. Dans une nouvelle session, rouvrez le projet et cliquez dans **Analyses** sur la carte de l’analyse qui contient cet ajustement. Reprenez la même étape de préparation. Sous **Bibliothèque des analyses ACP**, sélectionnez son nom et cliquez sur **Rouvrir l’analyse ACP**. PlantMV reprend les coefficients, les lignes de référence et les résultats R² et Q² enregistrés.

## ACP et prédiction du SO₂

*Exercices ACP*, p. 14 à 16, et *Exercices Modélisation prédictive*, p. 14 et 15. Utilisez `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`.

1. Repérez les arrêts sur `FIC_LiqueurNoire`. Rognez les périodes confirmées et consignez le motif dans le journal. Dans **Synthèse**, vérifiez les corrélations des mesures retenues.
2. Ajustez l’ACP sur les variables de procédé. Retirez `Equipe` de la sélection. Comparez les contributions des observations du plateau de `AI_SO2Chem` à celles du groupe de référence. Vérifiez les autres capteurs sur la même période avant d’attribuer la hausse à la sonde.
3. Pour la prédiction, reprenez l’analyse nommée qui contient vos groupes de SO₂ et choisissez l’état de préparation qui précède le rognage de l’événement. Sélectionnez `AI_SO2Chem` comme réponse Y et les mesures explicatives comme X. Comparez la régression par moindres carrés partiels (PSL) et le réseau de neurones (RN) sur la même période de validation.
4. Comparez les mesures, les prédictions et les résidus sur la validation. **Enregistrer le modèle dans le projet** conserve le capteur pour une réouverture ultérieure. Tenez compte de la période suspecte lorsque vous interprétez la fiabilité du capteur logiciel.

## Prédire la fraction de distillat

*Exercices Modélisation prédictive*, p. 4 à 13. L’exercice ouvre `Distillation.xlsx`. Pour les noms français de ce guide, choisissez la feuille `Données`. Elle contient 250 relevés horaires, avec `DateHeure`, `xD` et `xDcalc`. La feuille anglaise `Data` se prête à la même analyse avec l’horodatage `DateTime`.

1. Examinez les séries puis les diagnostics ACP. Excluez `xDcalc` du calcul. Le graphique SPE en fonction de T² permet d’examiner ensemble les écarts de reconstruction et les observations éloignées dans le modèle. Justifiez chaque rognage.
2. Dans **Modélisation prédictive**, choisissez `xD` comme Y. PlantMV écarte alors `xDcalc` des X, car cette colonne contient la sortie de l’ancien modèle empirique. Utilisez `DateHeure` pour réaliser une validation chronologique.
3. Comparez les valeurs mesurées et prédites, les résidus et les indicateurs de validation. Consultez les coefficients PSL et l’importance des variables en projection (IVP, également appelée VIP).
4. Dans **Réduire le modèle et comparer**, la capture de la p. 13 illustre une réduction par coefficient normalisé absolu d’au moins 0,1 **et** IVP d’au moins 0,8. Réajustez le modèle réduit et comparez sa précision à celle du modèle complet sur les mêmes observations de validation.

## Bilan de la turbine

*Exercices Modélisation prédictive*, p. 16 à 20. Utilisez le classeur brut `Tubine.xlsx`, feuille `Sheet4`. Ses 43 201 observations sont espacées d’une minute. Les colonnes HP, MP et BP correspondent respectivement à l’alimentation, à l’extraction et à la sortie.

1. Dans **Étapes de prétraitement**, choisissez **Variable calculée**, sélectionnez le préréglage **Écart** et enregistrez-le. Cette nouvelle variable est égale à `Débit HP − Débit MP − Débit BP`. Tracez-la en fonction de `Time` et examinez ses corrélations avec les capteurs.
2. Ajustez un modèle avec `Écart` comme Y. Excluez des X `Mesure de puissance générée` et `Puissance Calculée`. Les trois débits qui définissent la cible peuvent en reproduire exactement la formule. Pour rechercher un défaut de mesure, comparez ce premier modèle à un modèle qui écarte les variables identifiées comme problématiques ou qui reconstruisent directement la cible.
3. Comparez les coefficients, les IVP et les performances sur les mêmes dates. Dans **Réconciliation du bilan vapeur de la turbine**, choisissez le débit à corriger. Si vous attribuez l’écart à l’alimentation, soustrayez-le au débit HP. Si vous l’attribuez à l’extraction ou à la sortie, ajoutez-le au débit MP ou BP.
4. Comparez les valeurs d’origine, les valeurs reconstruites et le nouveau bilan. Cliquez sur **Télécharger les données réconciliées** pour conserver les mesures et les valeurs reconstruites dans une copie CSV. L’attribution de la correction à un capteur demande une justification de procédé.

Pour vérifier le bilan énergétique, affichez ensemble `Mesure de puissance générée` et `Puissance Calculée` dans **Séries temporelles**. Le dictionnaire du classeur exprime les deux en MW. Une variable calculée de type différence permet de tracer la puissance mesurée moins la puissance calculée en fonction du temps.

## Connexion SQLite et surveillance du réseau d’échangeurs

*Exercices 4-Connexion BD et Monitoring*, p. 4 à 9. Utilisez `SimulationDB.db` et choisissez un dossier de projet pour conserver l’analyse et la configuration de surveillance.

1. Dans **Connexion à une base SQLite**, sélectionnez la base, puis **Tester la connexion SQLite**. Dans la table `VAR_Description`, l’identifiant est `ID` et le libellé est `VariableName`. Les champs `Tag` et `Units` décrivent le type de signal et l’unité. Dans `Data`, associez `VariableID`, `DateTimeValue` et `ValueData`. `DataID` est l’identifiant de ligne.
2. Choisissez les variables, une fenêtre de dix jours et un pas d’une minute. Pour retenir une mesure par minute, sélectionnez **Le plus proche**, position **Avant**, puis **Importer les mesures SQLite**. Pour l’exercice sur une archive figée, prenez comme fin une date couverte par cette archive. L’échantillon fourni contient 22 séries. `_Fault-Hx` est un code d’événement qui peut servir à contrôler le diagnostic.
3. Examinez les périodes et les variables de procédé avant de choisir une référence normale pour l’ACP. Pour le modèle PSL, indiquez la mesure à prédire et les mesures d’entrée. Réservez une période ultérieure à la vérification des modèles.
4. Enregistrez d’abord l’ajustement sous **Enregistrer l’analyse ACP dans le projet**, puis conservez le capteur logiciel sous **Enregistrer le modèle dans le projet**. Dans le diagnostic ACP et dans la modélisation prédictive, utilisez **Utiliser pour la surveillance** pour transmettre les modèles. Dans **Surveillance**, sélectionnez **Concevoir une vue**, saisissez un nom, sélectionnez les modèles et la référence de fonctionnement, puis cliquez sur **Préparer la vue de surveillance**. Dans **Graphiques de la vue**, choisissez les mesures et les indicateurs à afficher. Donnez un nom à chaque règle, choisissez son signal, son niveau et sa limite. Cliquez sur **Enregistrer la vue**, passez à **Démarrer une vue** et activez **Démarrer la surveillance**. Examinez T², SPE, les dépassements et les contributions pour l’instant concerné. Comparez la mesure et sa prédiction si vous avez configuré une cible.
5. La relecture de mesures historiques permet de reproduire le parcours avec la base fournie. Une base alimentée en continu doit disposer d’une source externe de nouvelles mesures.

## Études de cas de la partie 7

### Rendement de production de vapeur, p. 4 à 10

Ouvrez `Chaudiere-BLRB.xlsx`, feuille `Data`. Formulez l’objectif dans le commentaire de synthèse. Dans **Étapes de prétraitement → Variable calculée**, sélectionnez et ajoutez **Efficacité**, puis **Ratio air 1**, **Ratio air 2** et **Ratio air 3**. La formule pédagogique de l’efficacité est `60 × FIC_vapeur / FIC_LiqueurNoire`. Les trois ratios d’air sont de la forme `60 × FIC_air1 / FIC_LiqueurNoire`, en remplaçant le numérateur par chacun des trois débits d’air. Un dénominateur nul rend le ratio indéfini.

Rognez les arrêts confirmés, examinez les corrélations avec l’indicateur et ajustez une ACP. Constituez un groupe à rendement élevé et un groupe à rendement faible. Comparez leurs distributions et leurs contributions. Dans la régression du rendement, écartez la production de vapeur et les trois débits d’air bruts comme le demande le cours. Comparez les coefficients, les IVP et la précision des versions complète et réduite.

### Lessiveur et Kappa, p. 12 à 15

Ouvrez `Lessiveur - Digester.xlsx`, feuille `kamyr-digester`. La mesure cible est `Kappa` et l’horodatage est `Time (1h)`. Examinez la disponibilité des variables avant de choisir une méthode explicite de remplacement. Dans **Étapes de prétraitement**, sélectionnez **Remplacement de valeurs manquantes**, la variable, la méthode et l’écart maximal accepté. Choisissez la dernière valeur observée pour utiliser uniquement l’information disponible au moment du relevé. Par exemple, les deux colonnes `Alcali Actif -LiqBlanche` et `Sulfidité Liq Blanche` ont chacune 141 valeurs absentes parmi les 301 relevés.

Cochez **Analyser les corrélations par décalage temporel**, choisissez `Kappa` comme référence et une entrée comme variable à décaler. Comparez les corrélations et le nombre de paires disponibles. **Décalage temporel** crée la colonne correspondant au retard retenu. À pas horaire, deux relevés correspondent au temps de résidence maximal de deux heures cité dans le cours. Pour une prédiction à l’heure t, utilisez uniquement des entrées disponibles à t. Comparez les valeurs hautes et basses de Kappa, puis les deux régimes visibles dans les scores. Ajustez un modèle global. Pour l’exercice facultatif, ajustez un modèle par groupe et comparez les performances dans chaque régime sur des observations ultérieures.

### Instabilité de la cellule de flottation, p. 17

Ouvrez `Flottation - Détection.xlsx`, feuille `Jeu de données`. Utilisez `Dates` pour l’ordre des 1 780 relevés et les cinq mesures numériques pour le diagnostic. Sélectionnez le maximum de T², consultez ses contributions puis la série du capteur qui contribue le plus. Avec les cinq mesures brutes et deux composantes ajustées sur la série complète, le maximum de T² se situe le 14 février 2018 à 03 h et le débit d’air est sa première contribution. Sélectionnez ensuite les observations qui suivent. Comparez débit d’alimentation, pH amont, ajout de sulfate de cuivre, niveau de pulpe et débit d’air pour formuler l’hypothèse d’une action compensatrice. Gardez l’événement dans la période analysée.

### Qualité du polymère, p. 19 à 21

Ouvrez `PROC1A dataset.xlsx`, feuille `Sheet1`. Les noms de cibles dans ce classeur sont `y6` et `y8`, et `date` repère les 68 observations. L’objectif de qualité est un `y8` élevé et un `y6` faible.

1. Examinez les séries et les poids des variables. Retenez au moins trois composantes pour comparer `CP1–CP2` à d’autres plans. Dans **Projections et validation**, changez la composante horizontale ou verticale. Choisissez le plan qui sépare les directions de `y6` et `y8`.
2. Dans les scores, sélectionnez les relevés de bonne qualité et enregistrez le groupe. Retrouvez leurs dates sous **Contributions et mesures → Horodatages et mesures du profil examiné**. Vérifiez les valeurs de `y6` et `y8` dans les données. Comparez les statistiques du groupe à celles des autres observations.
3. Choisissez le groupe dans **Observations d’apprentissage**, puis **Ajuster le modèle ACP**. Pour la prédiction, sélectionnez ce groupe dans **Observations pour l’ajustement**, mettez `y6` et `y8` dans les réponses et les autres mesures dans les X. Comparez le nombre de composantes et les IVP du modèle PSL, puis entraînez le réseau de neurones.
4. Conservez le modèle ACP et les capteurs logiciels de chacune des deux sorties. Ajoutez ces modèles à une vue de surveillance et sélectionnez la série d’origine pour la relecture. Examinez séparément les deux qualités prédites et les écarts de fonctionnement par rapport au groupe de référence.

## Exemple numérique de la partie 4

Pour reprendre le calcul de la p. 13 de *Partie 4 – Analyse en composantes principales*, ouvrez `Exercise_eigenvalues.xlsx`, feuille `Data`. Sélectionnez `V1`, `V2` et `V3`. La colonne `Name` identifie les observations. Comparez la variance expliquée, les scores et les poids des variables pour les axes retenus. Les signes des scores et des poids d’un axe peuvent tous être inversés simultanément selon la convention de calcul.
