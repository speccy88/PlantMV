# Reproduire les calculs

## Deux niveaux de reproduction

Sans données : vérifier l'intégrité des 13 fichiers de l'instantané et exécuter
les huit tests du lanceur. Ces tests utilisent uniquement des données synthétiques.

Avec le ZIP privé : vérifier les sources, reconstruire les tables, reproduire
les anciens modèles, recalculer les 27 essais, les finalistes, les diagnostics,
l'hebdomadaire et les 19 QA scientifiques; rejouer aussi l'audit d'identité.
Le lanceur compare 25 CSV et deux résumés d'identité au paquet de référence.

Le ZIP privé n'est pas téléchargé automatiquement. Le demander à son détenteur
ou le récupérer depuis le stockage privé autorisé. Ne pas l'ajouter à Git,
aux issues ou aux pièces jointes publiques. Aucun accès PI, compte d'usine,
mot de passe, WebID ou catalogue d'accès complet n'est nécessaire.

## Paquet attendu

| Propriété | Valeur |
|---|---|
| Nom historique | `Site_Entier_Resultats_2026-10-05.zip` |
| Taille | 11 814 868 octets |
| Fichiers ZIP | 207 |
| SHA-256 ZIP | `f5f84428387fd0efc3a2d6418992ff82b0a11ae4a7c09288d1ff1cca307c9bdf` |
| Contenu du manifeste intérieur | 205 fichiers, chacun avec taille et SHA-256 |
| Fichiers ajoutés après le manifeste | `MANIFEST_PAQUET.json` et `START_HERE.md` racine |

Le lanceur vérifie séparément les empreintes fixes de ces deux fichiers racines,
les 205 entrées et l'absence de fichiers supplémentaires. Il refuse un ZIP
d'une autre empreinte, les chemins ambigus/dangereux, les doublons de noms
y compris différences de casse, les liens symboliques et une destination
préexistante. En cas d'échec après extraction partielle, le dossier reste
disponible pour diagnostic; il n'est ni effacé ni accepté silencieusement.

L'ancien inventaire complet compte 883 fichiers métier. Ce paquet de 207
fichiers est un sous-ensemble portable contenant les sources nécessaires et
les résultats de l'étude, pas une sauvegarde de tous les fichiers métier.
Le catalogue d'accès PI complet est remplacé pour le rejeu par un dictionnaire
local limité aux noms, descriptions et unités.

## Installation Windows / PowerShell

Exécuter depuis la **racine de PlantMV**. `python` doit désigner Python 3.12.
La version effectivement utilisée lors de l'étude et du transfert est 3.12.14.
Le lanceur exige Python 3.12 et les 27 versions scientifiques exactes du fichier
`requirements.txt`. Les paquets sont séparés de ceux de PlantMV, notamment
pandas 3.0.6 contre pandas < 3 dans le prototype.

```powershell
python --version
python -m venv research/site_entier_2026-10-05/.venv
$pythonRecherche = (Resolve-Path research/site_entier_2026-10-05/.venv/Scripts/python.exe).Path
& $pythonRecherche -m pip install -r research/site_entier_2026-10-05/requirements.txt

& $pythonRecherche -X utf8 research/site_entier_2026-10-05/reproduce.py check
& $pythonRecherche -X utf8 -m unittest discover -s research/site_entier_2026-10-05 -p test_reproduce.py -v

# Adapter seulement le chemin du ZIP privé.
& $pythonRecherche -X utf8 research/site_entier_2026-10-05/reproduce.py import ../Site_Entier_Resultats_2026-10-05.zip
& $pythonRecherche -X utf8 research/site_entier_2026-10-05/reproduce.py check
& $pythonRecherche -X utf8 research/site_entier_2026-10-05/reproduce.py replay
```

L'installation des paquets peut nécessiter Internet. Le calcul lui-même ne
demande aucun réseau. Dans un environnement géré, installer les mêmes versions
depuis un dépôt interne autorisé ou un jeu de wheels conservé séparément.
Ne pas remplacer automatiquement les versions pour faire disparaître un échec
d'installation : un environnement différent est une nouvelle condition de rejeu.

Le transfert du 5 octobre a utilisé les paquets épinglés déjà installés dans
le runtime local de l'étude, exposés par `PYTHONPATH`. Il n'a pas testé une
nouvelle installation complète par téléchargement dans un venv vide. Les
versions réellement chargées sont écrites dans le reçu. La recette venv permet
d'éviter de dépendre de ce chemin local; sa disponibilité sur une autre plateforme
ou un futur index de paquets reste à vérifier.

Pour Linux/macOS, créer le venv avec `python3.12`, puis utiliser
`research/site_entier_2026-10-05/.venv/bin/python` pour les mêmes commandes.
Le rejeu a été vérifié sur Windows seulement; ne pas annoncer une parité
multiplateforme avant de l'avoir exécuté.

## Arborescence créée, entièrement ignorée par Git

```text
private/
  bundle/                         # ZIP extrait et vérifié, référence immuable
    MANIFEST_PAQUET.json
    START_HERE.md
    model/MV_Model/                # Sous-ensemble des entrées originales
    Site_Entier_Mandat_2026-10-05/  # Mandat, sources documentaires et guide
    essais_site_entier_2026-10-05/  # Résultats historiques de référence
  runs/<date_UTC_unique>/          # Nouvelle copie pour chaque rejeu
    ...
    replay_1.log                  # Six étapes du moteur
    replay_2.log                  # Audit d'identité
    verification.json            # Reçu sans observations ni chemin personnel
```

Ne jamais exécuter les scripts directement dans `snapshot/` : ils écrivent
leurs sorties à côté d'eux. Le lanceur copie d'abord le paquet dans `private/runs`,
puis y superpose le code versionné. Les 25 CSV comparés et les rapports QA ne
sont pas copiés : ils doivent être recréés par l'exécution. Ainsi, un ancien
fichier présent dans le ZIP ne peut pas masquer leur absence de régénération.

Les autres fichiers du paquet, notamment `historique_taxonomie/`, sont conservés
pour permettre les contrôles avant/après. Le manifeste du paquet protège les
sources `model/`; le manifeste de code protège les scripts superposés. Les
fichiers scientifiques historiques ne sont pas reformattés : leurs fins de
ligne sont préservées par `.gitattributes`.

## Étapes calculées et résultats de réussite

`REJOUER.py` exécute successivement :

1. `table_horaire/construire_table_2025.py`;
2. `audit_historique/reproduire_historique.py`;
3. `modeliser.py`;
4. `diagnostics_finalistes.py`;
5. `table_horaire/weekly/comparer_hebdomadaire.py`;
6. `audit_historique/qa_moteur.py`.

Le lanceur du dépôt ajoute `identite_sources/inspect_sources.py`. Il vérifie
ensuite l'ordre, les colonnes et toutes les cellules des 25 CSV. Les cellules
textuelles doivent concorder; les nombres doivent respecter les tolérances
absolue 1e-9 et relative 1e-10 de `math.isclose`. Les NaN numériques correspondent
uniquement à d'autres NaN; les champs vides ne sont pas changés en zéro.
Les deux résumés d'identité sont comparés octet pour octet par SHA-256.

Un succès affiche :

```text
PASS : 25 CSV, 2 audits d'identité, 19 contrôles QA.
.../private/runs/<date>/verification.json
```

Le lanceur exige les 19 statuts PASS, même si le harnais historique se termine
avec un code de processus nul après avoir écrit un échec de test. Les sources
brutes sont revérifiées après calcul. Un échec de sous-processus, de QA ou de
parité produit une exception et aucun reçu PASS.

Les graphiques, chemins locaux, durées d'exécution et HTML ne sont pas comparés
pixel par pixel ou octet par octet. Le rapport HTML présent dans le paquet est
un instantané de l'étude initiale; il n'est pas régénéré par ce lanceur. Son
générateur et ses métadonnées sont dans `private/bundle/.../rapport/` et dépendent
du constructeur de rapports Data Analytics utilisé à l'origine. Une modification
du modèle impose de refaire le rapport et sa QA, pas de réutiliser ce HTML.

## Contrôles du code ajouté au dépôt

Les tests `unittest` n'ont aucune dépendance scientifique. Le code nouveau peut
être contrôlé avec Ruff, installé séparément, par exemple :

```powershell
& $pythonRecherche -m pip install ruff==0.16.10
& $pythonRecherche -m ruff format --check research/site_entier_2026-10-05
& $pythonRecherche -m ruff check research/site_entier_2026-10-05
```

Le `ruff.toml` local hérite des règles racines et exclut uniquement les archives
`snapshot/` et les données `private/`. Cela ne diminue pas les contrôles sur
l'application. Les scripts historiques sont vérifiés par empreintes et par
exécution, pas modifiés pour satisfaire rétroactivement le style du prototype.

## En cas de problème

- **ZIP absent :** les huit tests synthétiques restent possibles. Ne pas inventer
  les entrées ni annoncer les 19 QA comme recalculés.
- **Empreinte différente :** vérifier la provenance; ne pas changer la constante
  attendue sans établir une nouvelle version du paquet et sa traçabilité.
- **Destination existante :** faire `check`. Si elle est valide, ne pas réimporter;
  `replay` crée toujours un nouveau dossier. Pour une extraction invalide,
  conserver le diagnostic et déplacer explicitement cette copie privée avant
  une nouvelle importation. Ne jamais écraser les originaux.
- **Package absent ou version différente :** installer le fichier épinglé dans
  l'environnement séparé; ne pas modifier le `uv.lock` de l'application.
- **Erreur Unicode Windows :** lancer Python avec `-X utf8`; les enfants reçoivent
  aussi `PYTHONUTF8=1`.
- **Échec numérique :** lire les journaux privés. L'erreur de comparaison indique
  fichier, ligne et colonne sans imprimer l'observation. Comparer environnement,
  empreintes, dates et masques avant de changer la tolérance ou les modèles.
- **Avertissement de rang déficient en QA :** attendu sur le cas synthétique;
  vérifier les statuts finaux au lieu de masquer tous les avertissements.

Avant tout push, `git status --short --ignored research/site_entier_2026-10-05`
doit montrer `private/` ignoré et aucun fichier d'observations suivi. Le reçu
`verification.json` est conçu sans observations; sa copie dans `evidence/`
reste une action explicite après examen.
