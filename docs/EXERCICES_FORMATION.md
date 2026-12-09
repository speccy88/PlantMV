# Réaliser les exercices de la formation EXPLORE dans PlantMV

Les numéros de page ci-dessous correspondent à la position de la page dans le PDF. Certains numéros imprimés sur les diapositives sont décalés d’une unité. Les noms de fichiers et de colonnes correspondent aux données distribuées avec la formation de CanmetÉNERGIE de Varennes.

## Ouvrir un exercice

1. Dans la barre latérale, cliquez sur **Exercices de formation ↗**. Dans la fenêtre **Tutoriel**, choisissez le parcours **Formation EXPLORE dans PlantMV**. Dans **Exercice ou étude de cas**, sélectionnez un exercice pour consulter ses consignes et la référence du PDF. Cliquez sur **Ouvrir dans l’atelier de formation** pour travailler dans l’atelier du tutoriel. Si PlantMV demande un classeur, sélectionnez votre copie du fichier indiqué. Pour l’exercice SQLite, le bouton ouvre la configuration de la connexion. Cliquez sur **Retour au tutoriel** pour retrouver vos consignes. **Reprendre l’atelier** rouvre votre travail pratique.
2. Pour effectuer l’exercice dans votre propre projet, ouvrez **Analyse multivariée**, choisissez le classeur dans **Source du projet**, puis la feuille indiquée. Si le classeur manque dans la liste, ajoutez-le dans **Bibliothèque de données → Valider et importer dans data**. Dans **Analyses du projet → Nouvelle analyse**, choisissez de garder le nom proposé ou de le modifier, puis sélectionnez toutes les variables ou les mesures de l’exercice. Vérifiez la colonne d’horodatage pour une série temporelle. Chaque analyse conserve ses groupes, filtres et préparations. Sous **Espace de l’analyse → Feuilles**, ouvrez votre présentation dans **Feuille active**. **Composer la feuille** permet de choisir plusieurs graphiques et tableaux, par exemple une grille de variables et les statistiques par groupe. Cliquez sur un titre sous **Dans cette feuille**, dans la barre latérale, pour atteindre le résultat voulu. **Prétraitement** permet de modifier la préparation partagée par ces feuilles. Utilisez ensuite **Revenir à la feuille**.
3. Utilisez **Brutes** pour examiner la source. Choisissez **Préparées** pour rejouer, dans l’ordre enregistré, toutes les transformations et uniquement les rognages actifs. Les graphiques et l’ACP sont recalculés sur ces données. **Étape intermédiaire** reprend toutes les opérations actives jusqu’à l’étape choisie incluse. Pour examiner les données avant une opération, sélectionnez l’étape précédente ou **Brutes** si cette opération vient en premier.
4. Dans les graphiques interactifs, cliquez sur un point ou utilisez le rectangle ou le lasso. Ouvrez **Sélection et groupes** pour conserver ou modifier le nom proposé et affecter au groupe une couleur, un symbole et une taille. Si **Observations déjà dans un groupe** apparaît, vous pouvez déplacer les points sélectionnés vers ce groupe ou les ajouter en conservant leurs groupes actuels. Cliquez sur **Enregistrer le groupe**. Vous pouvez retrouver ces observations dans les séries temporelles et les scores.

## Prétraitement de la chaudière

*Exercices Prétraitement*, p. 10 à 18. Ouvrez `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`. L’horodatage est `Time`, avec des mesures toutes les dix minutes.

1. Dans **Séries temporelles**, tracez `FIC_LiqueurNoire`. Choisissez le rectangle ou le lasso dans la barre du graphique et entourez les chutes d’alimentation à examiner. Sous **Espace de l’analyse**, passez à **Prétraitement**. Choisissez **Rognage** dans **Rubrique de prétraitement**. Dans **Opération**, choisissez **Rognage de la sélection**. Sous **Traitement des observations**, choisissez **Retirer les lignes entières** pour exclure les relevés de la période retenue. Si seule une mesure est en cause, choisissez **Masquer les cellules de certaines variables** et sélectionnez son nom sous **Variables à masquer**. Vérifiez le nombre de lignes ciblées, saisissez votre justification dans **Motif du rognage** et cliquez sur **Ajouter le rognage**. Cliquez sur **Revenir à la feuille** et choisissez **Données à afficher → Préparées**. Les graphiques et l’ACP sont recalculés en appliquant toutes les transformations et uniquement les rognages actifs, dans l’ordre enregistré.

![Sélection graphique, portée du rognage, motif et commande Ajouter le rognage sur les 17 relevés du jeu synthétique.](images/rognage-selection.png)

2. Ajoutez `AI_SO2Chem` aux **Variables à tracer**. Dans **Grille des variables**, cliquez sur **Ouvrir le détail** pour cette mesure. Choisissez **Points** et encadrez le plateau de valeurs élevées en août. Dans **Sélection et groupes**, nommez le groupe « Plateau SO₂ » et cliquez sur **Enregistrer le groupe**. Sur la même **Période affichée**, comparez la distribution et la médiane du groupe à celles des observations sans groupe dans **Distribution** et **Statistiques de groupes**.
3. Dans **Prétraitement → Rognage**, appliquez les **Bornes fixes** de 0,8 à 1,2 sur `AIC_oxygene`, en masquant uniquement les valeurs de cette variable. Passez à la rubrique **Lissage**. Choisissez `AIC_oxygene` dans **Variable à lisser**, `Time` dans **Horodatage du lissage** et **EWMA** dans **Méthode de lissage**. Saisissez 120 dans **Fenêtre exacte** et réglez le **Poids de la dernière valeur** sur 0,01. Dans **Aperçu du lissage**, déplacez les poignées d’**Observations affichées**, puis le curseur **Observation repère** pour comparer **Entrée** et **Après lissage** à une date précise. Cliquez sur **Enregistrer le lissage**, puis **Revenir à la feuille**.

![Exemple de lecture de l’aperçu sur un débit de vapeur simulé avec une fenêtre de 18 observations et un poids de 0,20. Pour l’oxygène de l’exercice, utilisez 120 et 0,01.](images/lissage-ewma.png)

4. Dans **Synthèse**, choisissez **Préparées** pour comparer la matrice de la source à celle obtenue après les transformations. Vérifiez les effectifs de chaque paire de variables et consignez vos observations dans le commentaire.

Pour comparer les méthodes sur la même hausse d’oxygène du classeur, ouvrez **Tutoriel → Fonctions de PlantMV → Lisser une mesure et comparer l’aperçu**. Cet essai sur trois observations donne les valeurs attendues pour l’EWMA, la moyenne mobile et la médiane mobile.

Pour examiner les autres mesures pendant le plateau, ouvrez **Séries temporelles**, ajoutez `AIC_oxygene` aux variables à tracer et affichez la grille. Comparez `AI_SO2Chem`, `AIC_oxygene` et `FIC_LiqueurNoire` sur la même période avec une échelle Y propre à chaque mesure. Dans **ACP**, choisissez **Couleur des observations → Par groupe** pour retrouver « Plateau SO₂ » dans la projection des observations. Pour essayer dans l’autre sens, entourez des scores au lasso, créez un groupe avec un symbole distinct puis retrouvez-le sur la série de `FIC_air3`. Le parcours **Tutoriel → Fonctions de PlantMV → Analyse en composantes principales** donne un relevé de contrôle avec sa date et son débit.

Le même classeur contient cinq mesures dont le nom commence par `FIC`. Pour les étudier en parallèle, créez une analyse avec ces cinq variables et une feuille de superposition avec des axes Y indépendants. Dans **Tutoriel → Fonctions de PlantMV**, choisissez **Superposer cinq débits de la chaudière** pour retrouver les noms, les unités et les valeurs d’un relevé de référence.

#### Vérifier les trois premiers rognages sur la chaudière

Cette variante chiffrée reprend le classeur de l’exercice dans une **nouvelle analyse** de la feuille `Data`, avec toutes ses variables. Les seuils ci-dessous servent à reproduire le calcul. Les captures PlantMV illustrent les commandes sur un jeu synthétique distinct, où les effectifs sont plus petits.

1. Choisissez **Brutes**. Dans **Filtres d’affichage de l’analyse**, sélectionnez `FIC_vapeur` sous **Variables à filtrer par valeur** et donnez-lui un maximum de 1. Cliquez sur **Sélectionner les observations visibles**. Dans **Sélection et groupes**, enregistrez ces 14 observations sous « Vapeur au plus à 1 ». Retirez ensuite `FIC_vapeur` des variables à filtrer pour réafficher l’ensemble de la source.
2. Ouvrez **Prétraitement → Rognage**, puis **Rognage par groupe**, sélectionnez « Vapeur au plus à 1 », puis **Retirer les lignes entières**. Vérifiez dans **Aperçu du rognage** le nombre de lignes à retirer et leurs valeurs sous **Données concernées**. Pour le **Motif du rognage**, saisissez « Débit de vapeur inférieur ou égal à 1 t/h ». Confirmez avec **Ajouter le rognage**. Vous venez de créer le premier rognage de l’analyse.

![Exemple visuel de la règle par groupe sur un jeu synthétique, avec retrait des lignes entières.](images/rognage-groupe.png)

3. Dans **Prétraitement → Autres transformations**, ajoutez une **Variable calculée** en utilisant le préréglage **Ratio air 1**. Cette transformation occupe l’étape 2. Cliquez sur **Revenir à la feuille**, affichez **Préparées** et filtrez maintenant `AI_SO2Chem` avec un minimum de 500. Sélectionnez les observations visibles. Dans **Prétraitement → Rognage**, ouvrez **Rognage de la sélection** et choisissez **Masquer les cellules de certaines variables** puis `AI_SO2Chem` comme seule variable. Donnez le motif « Plateau de SO₂ à vérifier ». Cliquez sur **Ajouter le rognage**, puis sur **Revenir à la feuille** et retirez le filtre d’affichage. Ce deuxième rognage masque 1 292 valeurs de SO₂.
4. Dans **Prétraitement → Rognage**, ajoutez des **Bornes fixes** sur `AIC_oxygene` de 0,8 à 1,2 inclus. Cochez **Masquer uniquement les valeurs de cette variable**, indiquez « Plage d’oxygène retenue pour l’exercice » et cliquez sur **Ajouter les bornes fixes**. Ce troisième rognage masque 2 278 valeurs. Passez à la rubrique **Lissage** et ajoutez l’étape **EWMA** sur `AIC_oxygene` avec `Time`, une fenêtre de 120 observations et un poids de 0,01. Cliquez sur **Enregistrer le lissage**.
5. Dans la rubrique **Rognage**, vérifiez que les trois règles sont actives sous **Rognages enregistrés**. Depuis une feuille de cette analyse, **Filtres d’affichage de l’analyse → Réinitialiser les filtres** rétablit l’affichage de toutes les observations retenues à son étape. Vous pouvez **Désactiver le rognage**, observer le résultat puis **Réactiver le rognage**. Pour retirer définitivement une seule règle de cette analyse, sélectionnez-la dans **Rognage à modifier** et cliquez sur **Supprimer ce rognage**.

![Choix d’un rognage enregistré et commandes de modification de son état dans l’atelier synthétique.](images/rognage-regles.png)

6. Dans **Espace de l’analyse → Feuilles**, ouvrez ou créez une feuille **ACP** de cette analyse. Sélectionnez exactement `FIC_vapeur`, `AI_SO2Chem` et `AIC_oxygene`. Sous **Données à afficher**, comparez les états du tableau. Les effectifs supposent le classeur brut de 12 139 lignes et les seuils ci-dessus.

| État examiné | Lignes présentes | Observations complètes pour l’ACP |
| --- | ---: | ---: |
| **Brutes** | 12 139 | 12 139 |
| Étape 1, retrait des lignes du premier rognage | 12 125 | 12 125 |
| Étape 2, ajout de `Ratio air 1` | 12 125 | 12 125 |
| Étape 3, masquage de `AI_SO2Chem` | 12 125 | 10 833 |
| Étape 4, bornes sur `AIC_oxygene` | 12 125 | 8 824 |
| **Préparées**, toutes les transformations et les trois rognages actifs dans l’ordre, jusqu’au lissage de l’étape 5 | 12 125 | 8 824 |

![Choix de l’étape et effectifs de l’ACP sur les données synthétiques, avec 97 observations complètes après les trois rognages.](images/rognage-etape-acp.png)

**Étape intermédiaire → Étape 4** s’arrête après les trois premiers rognages. **Après le dernier rognage actif** donne ici le même résultat. L’option **Préparées** inclut aussi le lissage. L’effectif reste à 8 824, mais la variance expliquée par CP2 passe d’environ **33,2 % à 34,7 %** car le lissage change les valeurs d’oxygène. Pour retrouver l’état initial sur une autre feuille de l’analyse, choisissez **Brutes** sur cette feuille.

## ACP des plaquettes de silicium

*Exercices ACP*, p. 4 à 11. Ouvrez `Plaquettes de scilicium.xlsx`, feuille `Wafer data`. Le classeur contient 184 observations espacées de cinq minutes.

1. Dans **Diagnostics ACP**, avec **Brutes**, sélectionnez `G1` à `G9` dans **Mesures du modèle ACP**, retenez deux composantes et cliquez sur **Ajuster le modèle ACP**. Gardez `DateTime` comme repère temporel.
2. Ouvrez **Projections et validation** et consultez le **Résumé du modèle ACP (R² et Q²)**. Comparez les deux barres de CP1 à celles de CP2. Pour examiner CP3, passez **Nombre de composantes retenues** à 3 et cliquez de nouveau sur **Ajuster le modèle ACP**. Revenez à deux composantes pour poursuivre cet exercice. R² mesure la variance reproduite sur l’ajustement. Q² évalue la reconstruction de données tenues à l’écart du calcul concerné. Dans **Projection des variables (loadings)**, ouvrez **Bornes des axes** et resserrez CP1 à l’aide de **CP1 minimum** et **CP1 maximum** pour distinguer les poids proches. Les champs de CP2 règlent le zoom vertical indépendamment.
3. Dans **Indicateurs T² et SPE**, cliquez sur **Sélectionner le maximum de T²** et enregistrez-le dans un groupe. Pour les deux composantes et les neuf mesures du classeur brut, il se situe le 1er janvier 2001 à 03 h 10. Dans **Contributions et mesures**, choisissez le groupe comme **Profil à examiner** et consultez les mesures individuelles. Plusieurs capteurs se déplacent ensemble.
4. Sélectionnez l’extrême de SPE à droite du graphique, vers 12 h 50 le même jour. Consultez les contributions résiduelles, puis la série de `G6`. Pour cet ajustement, `G6` apporte la contribution résiduelle la plus élevée. Le diagnostic oriente l’examen de ce capteur.

5. Dans **Indicateurs T² et SPE**, sélectionnez le maximum de SPE puis cliquez sur **Examiner la sélection dans l’inspecteur**. Avec les 184 observations brutes, les neuf mesures et deux composantes, le SPE de ce relevé vaut environ **7,895**. **G6** en représente **35,33 %**. Relevez sa mesure originale, sa reconstruction et son résidu signé, puis examinez sa série. Ce résultat quantifie un écart au modèle de référence. La vérification de l’état du capteur requiert des éléments indépendants.
6. Ouvrez **Rapport d’investigation**, conservez **Sélection visible** et enregistrez le résultat avec vos observations. Le rapport fige le modèle, les limites et le numéro de ligne exact qui a servi au diagnostic.

Pour conserver l’ajustement, ouvrez **Enregistrer l’analyse ACP dans le projet**, donnez-lui un nom et enregistrez-la. Dans une nouvelle session, rouvrez le projet et cliquez dans **Analyses du projet** sur la carte de l’analyse qui contient cet ajustement. Reprenez la même étape de préparation. Sous **Bibliothèque des analyses ACP**, sélectionnez son nom et cliquez sur **Rouvrir l’analyse ACP**. PlantMV reprend les coefficients, les lignes de référence et les résultats R² et Q² enregistrés.

## ACP et prédiction du SO₂

### Diagnostic de la mesure de SO₂

*Exercices ACP*, p. 14 à 16. Utilisez `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`, et l’horodatage `Time`.

1. Dans **Séries temporelles**, repérez les arrêts sur `FIC_LiqueurNoire`. Rognez les arrêts confirmés et consignez le motif dans **Prétraitement → Rognage**. Dans **Synthèse**, vérifiez les corrélations des mesures retenues.
2. Sur le tracé de `AI_SO2Chem`, sélectionnez le plateau de valeurs hautes du mois d’août et enregistrez le groupe « Plateau SO₂ ». Sur le même tracé, sélectionnez une période de fonctionnement qui précède le plateau et créez le groupe « Avant le plateau ».
3. Dans **Diagnostics ACP**, ajustez l’ACP sur les variables de procédé et retirez `Equipe` de la sélection. Dans **Contributions et mesures**, choisissez « Plateau SO₂ » comme **Profil à examiner** et comparez-le à la référence. Pour comparer deux groupes, choisissez « Avant le plateau » comme **Profil de comparaison**. Dans **Question à examiner**, choisissez **T² signé**, puis **Classement des barres → Valeur ascendante**. Repérez la variable la plus négative à gauche, puis passez à **Valeur descendante** pour examiner la plus positive. Examinez les autres capteurs sur la même période avant d’attribuer la hausse à la sonde.

### Prédiction du SO₂ par PLS et réseau de neurones

*Exercices Modélisation prédictive*, p. 14 et 15. Utilisez `Chaudiere-BLRB-Detection.xlsx`, feuille `Data`, et l’horodatage `Time`.

1. Reprenez l’analyse qui contient le groupe « Plateau SO₂ ». Choisissez les données brutes ou l’étape de préparation qui précède le rognage de cet événement.
2. Dans **Modélisation prédictive → Estimation tabulaire**, gardez **Ajuster un capteur logiciel** dans **Objectif**. Sélectionnez `AI_SO2Chem` comme réponse Y et les autres capteurs du procédé comme variables explicatives X. Réservez une période de validation en fin de série.
3. Ajustez la **Projection sur les structures latentes (PSL)**, puis le **Réseau neuronal** avec les mêmes variables, observations et dates de validation. Comparez les mesures, les prédictions et les résidus sur cette période.
4. Utilisez **Enregistrer le modèle dans le projet** pour conserver le capteur choisi. Examinez les écarts durant le plateau pour juger dans quelles conditions la prédiction est fiable.

## Prédire la fraction de distillat

*Exercices Modélisation prédictive*, p. 4 à 13. L’exercice ouvre `Distillation.xlsx`. Pour les noms français de ce guide, choisissez la feuille `Données`. Elle contient 250 relevés horaires, avec `DateHeure`, `xD` et `xDcalc`. La feuille anglaise `Data` se prête à la même analyse avec l’horodatage `DateTime`.

1. Examinez les séries puis les diagnostics ACP. Excluez `xDcalc` du calcul. Le graphique SPE en fonction de T² permet d’examiner ensemble les écarts de reconstruction et les observations éloignées dans le modèle. Justifiez chaque rognage.
2. Dans **Modélisation prédictive → Estimation tabulaire**, choisissez **Objectif → Ajuster un capteur logiciel**, puis `xD` comme Y. PlantMV écarte alors `xDcalc` des X, car cette colonne contient la sortie de l’ancien modèle empirique. Utilisez `DateHeure` pour réaliser une validation chronologique.
3. Comparez les valeurs mesurées et prédites, les résidus et les indicateurs de validation. Consultez les coefficients PSL et l’importance des variables en projection (IVP, également appelée VIP). Avec au moins deux composantes, ouvrez **Coefficients physiques et loadings PSL**. Repérez le losange violet de `xD` et relevez les prédicteurs bleus situés dans le même quadrant. Le signe de chaque coordonnée se lit par rapport aux axes qui passent par zéro.
4. Dans **Réduire le modèle et comparer**, la capture de la p. 13 illustre une réduction par coefficient normalisé absolu d’au moins 0,1 **et** IVP d’au moins 0,8. Lisez la colonne **Motif** pour repérer le seuil qui motive chaque proposition.
5. Dans **Variables conservées après révision**, testez le retrait d’un capteur. Notez le nombre d’observations où toutes les entrées sont disponibles. Cliquez sur **Reconstruire le modèle réduit** et comparez la RMSE et le biais de validation pour `xD` sur les mêmes observations. Conservez le capteur si son retrait dégrade la précision au-delà de la tolérance du procédé.

Pour tester la tenue du capteur logiciel pendant une indisponibilité de `xD`, consultez **Fonctions de PlantMV → Reconstituer un capteur pendant une panne simulée**. Utilisez des mesures indépendantes de `xD` restées disponibles pendant la coupure.

Pour prolonger cet exercice avec PlantMV, le tutoriel **Fonctions de PlantMV → Régression tabulaire et prévision de séries temporelles** reprend le même classeur. Vous y comparerez OLS, Ridge et XGBoost sur deux capteurs. Avec l’option Kumo, reprenez les mêmes capteurs pour estimer `xD` à partir des observations étiquetées antérieures et évaluer la médiane sur les dates de validation. Le même tutoriel explique comment calculer dans Edge les prédictions d’un capteur linéaire déjà ajusté. Vous y comparerez aussi des prévisions de `xD` à plusieurs horizons à partir de son historique. Vous pourrez aussi ajuster Chronos sur les premières observations et comparer ses erreurs à celles des poids préentraînés sur les mêmes dates de test.

## Bilan de la turbine

*Exercices Modélisation prédictive*, p. 16 à 20. Utilisez le classeur brut `Tubine.xlsx`, feuille `Sheet4`. Ses 43 201 observations sont espacées d’une minute. Les colonnes HP, MP et BP correspondent respectivement à l’alimentation, à l’extraction et à la sortie.

1. Dans **Prétraitement → Autres transformations**, choisissez **Variable calculée**, sélectionnez le préréglage **Écart** et enregistrez-le. Cette nouvelle variable est égale à `Débit HP − Débit MP − Débit BP`. Tracez-la en fonction de `Time` et examinez ses corrélations avec les capteurs.
2. Ajustez un modèle avec `Écart` comme Y. Excluez des X `Mesure de puissance générée` et `Puissance Calculée`. Les trois débits qui définissent la cible peuvent en reproduire exactement la formule. Pour rechercher un défaut de mesure, comparez ce premier modèle à un modèle qui écarte les variables identifiées comme problématiques ou qui reconstruisent directement la cible.
3. Comparez les coefficients, les IVP et les performances sur les mêmes dates. Dans **Réconciliation du bilan vapeur de la turbine**, choisissez le débit à corriger. Si vous attribuez l’écart à l’alimentation, soustrayez-le au débit HP. Si vous l’attribuez à l’extraction ou à la sortie, ajoutez-le au débit MP ou BP.
4. Comparez les valeurs d’origine, les valeurs reconstruites et le nouveau bilan. Cliquez sur **Télécharger les données réconciliées** pour conserver les mesures et les valeurs reconstruites dans une copie CSV. L’attribution de la correction à un capteur demande une justification de procédé.

Pour vérifier le bilan énergétique, affichez ensemble `Mesure de puissance générée` et `Puissance Calculée` dans **Séries temporelles**. Le dictionnaire du classeur exprime les deux en MW. Une variable calculée de type différence permet de tracer la puissance mesurée moins la puissance calculée en fonction du temps.

## Connexion SQLite et surveillance du réseau d’échangeurs

*Exercices 4-Connexion BD et Monitoring*, p. 4 à 9. Utilisez `SimulationDB.db`. L’atelier de formation ou le projet choisi conserve l’extraction et les modèles enregistrés.

1. Dans **Source du projet**, choisissez `SimulationDB.db`. Sous **Connexion à une base SQLite**, choisissez **Extraction temporelle**. Dans la table `VAR_Description`, l’identifiant est `ID` et le libellé est `VariableName`. Les champs `Tag` et `Units` décrivent le type de signal et l’unité. Dans `Data`, associez `VariableID`, `DateTimeValue` et `ValueData`. `DataID` est l’identifiant de ligne.
2. Choisissez les variables, une fenêtre de dix jours et un pas d’une minute. Pour retenir une mesure par minute, sélectionnez **Le plus proche**, position **Avant**, puis **Importer les mesures SQLite**. Pour l’exercice sur une archive figée, prenez comme fin une date couverte par cette archive. L’échantillon fourni contient 22 séries. `_Fault-Hx` est un code d’événement qui peut servir à contrôler le diagnostic.
3. Examinez les périodes et les variables de procédé avant de choisir une référence normale pour l’ACP. Pour le modèle PSL, indiquez la mesure à prédire et les mesures d’entrée. Réservez une période ultérieure à la vérification des modèles.
4. Dans les diagnostics ACP, dépliez **Transférer le modèle à la surveillance**. Cliquez sur **Utiliser pour la surveillance**, puis sur **Ouvrir Surveillance**. Choisissez **SPE** pour examiner l’erreur de reconstruction ou **T²** pour un fonctionnement extrême dans le plan du modèle. Sous **Modèle ACP de l’analyse**, choisissez **ACP transférée**, relevez le seuil et cliquez sur **Télécharger la formule Python**. Appliquez la fonction à un relevé de la période de validation. Comparez la valeur calculée à celle de ce même relevé dans **Indicateurs T² et SPE**.
5. Le tutoriel **Fonctions de PlantMV → Surveiller les écarts à une référence de fonctionnement sain** présente un autre suivi, dans lequel les conditions d’exploitation permettent d’estimer la valeur habituelle de chaque indicateur.
6. Pour adapter cette règle à votre acquisition, fournissez à la fonction les mesures d’une même observation avec les noms, les unités et le prétraitement du modèle.

## Études de cas de la partie 7

### Rendement de production de vapeur, p. 4 à 10

*Partie 7 – Études de cas*, p. 4 à 10. Ouvrez `Chaudiere-BLRB.xlsx`, feuille `Data`. Formulez l’objectif dans le commentaire de synthèse. Dans **Prétraitement → Autres transformations → Variable calculée**, sélectionnez et ajoutez **Efficacité**, puis **Ratio air 1**, **Ratio air 2** et **Ratio air 3**. La formule pédagogique de l’efficacité est `60 × FIC_vapeur / FIC_LiqueurNoire`. Les trois ratios d’air sont de la forme `60 × FIC_air1 / FIC_LiqueurNoire`, en remplaçant le numérateur par chacun des trois débits d’air. Un dénominateur nul rend le ratio indéfini.

Rognez les arrêts confirmés, examinez les corrélations avec l’indicateur et ajustez une ACP. Constituez un groupe à rendement élevé et un groupe à rendement faible. Comparez leurs distributions et leurs contributions. Dans la régression du rendement, écartez la production de vapeur et les trois débits d’air bruts comme le demande le cours. Comparez les coefficients, les IVP et la précision des versions complète et réduite.

### Lessiveur et Kappa, p. 12 à 15

*Partie 7 – Études de cas*, p. 12 à 15. Ouvrez `Lessiveur - Digester.xlsx`, feuille `kamyr-digester`. La mesure cible est `Kappa` et l’horodatage est `Time (1h)`. Examinez la disponibilité des variables avant de choisir une méthode explicite de remplacement. Dans **Prétraitement → Autres transformations**, sélectionnez **Remplacement de valeurs manquantes**, la variable, la méthode et l’écart maximal accepté. Choisissez la dernière valeur observée pour utiliser uniquement l’information disponible au moment du relevé. Par exemple, les deux colonnes `Alcali Actif -LiqBlanche` et `Sulfidité Liq Blanche` ont chacune 141 valeurs absentes parmi les 301 relevés.

Cochez **Analyser les corrélations par décalage temporel**, choisissez `Kappa` comme référence et une entrée comme variable à décaler. Comparez les corrélations et le nombre de paires disponibles. **Décalage temporel** crée la colonne correspondant au retard retenu. À pas horaire, deux relevés correspondent au temps de résidence maximal de deux heures cité dans le cours. Pour une prédiction à l’heure t, utilisez uniquement des entrées disponibles à t. Comparez les valeurs hautes et basses de Kappa, puis les deux régimes visibles dans les scores. Ajustez un modèle global. Pour l’exercice facultatif, ajustez un modèle par groupe et comparez les performances dans chaque régime sur des observations ultérieures.

### Instabilité de la cellule de flottation, p. 17

*Partie 7 – Études de cas*, p. 17. Ouvrez `Flottation - Détection.xlsx`, feuille `Jeu de données`. Utilisez `Dates` pour l’ordre des 1 780 relevés et les cinq mesures numériques pour le diagnostic. Sélectionnez le maximum de T², consultez ses contributions puis la série du capteur qui contribue le plus. Avec les cinq mesures brutes et deux composantes ajustées sur la série complète, le maximum de T² se situe le 14 février 2018 à 03 h et le débit d’air est sa première contribution. Sélectionnez ensuite les observations qui suivent. Comparez débit d’alimentation, pH amont, ajout de sulfate de cuivre, niveau de pulpe et débit d’air pour formuler l’hypothèse d’une action compensatrice. Gardez l’événement dans la période analysée.

### Qualité du polymère, p. 19 à 21

*Partie 7 – Études de cas*, p. 19 à 21. Ouvrez `PROC1A dataset.xlsx`, feuille `Sheet1`. Les noms de cibles dans ce classeur sont `y6` et `y8`, et `date` repère les 68 observations. L’objectif de qualité est un `y8` élevé et un `y6` faible.

1. Examinez les séries et les poids des variables. Retenez au moins trois composantes pour comparer `CP1–CP2` à d’autres plans. Dans **Projections et validation**, changez la composante horizontale ou verticale. Choisissez le plan qui sépare les directions de `y6` et `y8`.
2. Dans les scores, sélectionnez les relevés de bonne qualité et enregistrez le groupe. Retrouvez leurs dates sous **Contributions et mesures → Horodatages et mesures du profil examiné**. Vérifiez les valeurs de `y6` et `y8` dans les données. Comparez les statistiques du groupe à celles des autres observations.
3. Choisissez le groupe dans **Observations d’apprentissage**, puis **Ajuster le modèle ACP**. Pour la prédiction, ouvrez **Estimation tabulaire → Ajuster un capteur logiciel**, puis sélectionnez ce groupe dans **Observations pour l’ajustement**, mettez `y6` et `y8` dans les réponses et les autres mesures dans les X. Comparez le nombre de composantes et les IVP du modèle PSL, puis entraînez le réseau de neurones.
4. Conservez le modèle ACP et les capteurs logiciels de chacune des deux sorties. Dans **Surveillance**, consultez les formules **T²** et **SPE** de l’ACP. Transférez les sorties du capteur depuis **Modélisation prédictive**, puis consultez **Résidu de prédiction**. Examinez séparément les deux qualités prédites et les écarts de fonctionnement par rapport au groupe de référence.

## Exemple numérique de la partie 4

*Partie 4 – Analyse en composantes principales*, p. 13. Ouvrez `Exercise_eigenvalues.xlsx`, feuille `Data`. La colonne `Name` identifie les observations.

1. Dans **Diagnostics ACP**, sélectionnez `V1`, `V2` et `V3` comme mesures du modèle et retenez deux composantes. Cliquez sur **Ajuster le modèle ACP**.
2. Dans **Projections et validation**, relevez la variance expliquée et comparez les scores et les poids des variables sur CP1 et CP2.
3. Cochez **Afficher les tableaux du calcul ACP** pour consulter la matrice de covariance des données centrées-réduites, les valeurs propres et les vecteurs propres. En comparant au calcul du cours, tenez compte de la convention de signe de chaque axe. Tous les scores et les poids d’un axe peuvent changer de signe simultanément.
