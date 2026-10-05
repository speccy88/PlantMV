# Carte des scripts et preuves

Les chemins de scripts partent de
`snapshot/essais_site_entier_2026-10-05/`. Les chemins de preuves partent de
`private/bundle/essais_site_entier_2026-10-05/` pour le résultat livré et de
`private/runs/<date>/essais_site_entier_2026-10-05/` pour les sorties recalculées.
Les preuves privées contiennent des observations et ne doivent pas entrer dans Git.

| Question | Script versionné | Preuve privée à lire |
|---|---|---|
| Quelle cible? Les caches concordent-ils? | `identite_sources/inspect_sources.py` | `identite_sources/NOTE_IDENTITE_SOURCES.md`, `target_source_summary.json`, `cache_overlap.json`, `workbook_metadata.json` |
| Pourquoi les anciens scores? | `audit_historique/reproduire_historique.py` | `audit_historique/AUDIT_HISTORIQUE.md`, `audit_reproduction.json`, CSV `daily_*` et `weekly_*` |
| Quels jours/heures manquent? | `table_horaire/construire_table_2025.py` | `table_horaire/resume_construction.json`, table quotidienne, couvertures, qualité et anomalies |
| D'où vient chaque source? | Même script | `table_horaire/manifest_sources_lues.json`, dictionnaire et `metadata_pi_sans_acces.csv` |
| Quelles fenêtres étaient définies? | `protocole_fige.json` | Même fichier, puis masques d'apprentissage/validation |
| Quels candidats et composites? | `configuration_modeles.py` | `resultats/specifications_avant_scores.json` |
| Quels scores avant le test? | `modeliser.py` | `resultats/classement_essais.csv`, `predictions_validation_tous_essais.csv` |
| Quels finalistes, équations et rangs? | `modeliser.py` | `resultats/selection_avant_test.json`, `modeles_finalistes.json`, `coefficients_finalistes.csv` |
| Pourquoi les couvertures diffèrent? | `modeliser.py` | `resultats/masques_finalistes.csv`, `exclusions_finalistes.csv`, `finalistes_comparaison_commune.csv`, `finalistes_metrics.csv` |
| Quelles prédictions au test? | `modeliser.py` | `resultats/predictions_finalistes.csv`, étape `test_oct_dec`; équation `ajustement_jan_sept` |
| Quels résidus ou points influents? | `diagnostics_finalistes.py` | `resultats/diagnostics_points_apprentissage.csv`, `periodes_erreurs_apprentissage.csv` |
| Quelle incertitude a été calculée? | Même script | `resultats/coefficients_intervalles_HAC.csv`, `incertitude_biais_predictif.csv`, `LIMITES_INCERTITUDE.txt` |
| Que représente le CUSUM? | Même script | `resultats/cusum_residus_diagnostic.csv`; diagnostic uniquement |
| Hebdomadaire comparable? | `table_horaire/weekly/comparer_hebdomadaire.py` et son protocole | `table_horaire/weekly/validation_concatenee.csv`, `metriques_hebdomadaires.csv`, `masques_quotidiens_vers_semaines.csv`, `LIRE_RESULTATS.txt` |
| La taxonomie a-t-elle changé les chiffres? | `historique_taxonomie/configuration_modeles.py` et QA | `historique_taxonomie/CORRECTION_CLASSEMENT.md`, ancien classement et anciennes prédictions |
| Qu'est-ce qui est testé? | `audit_historique/qa_moteur.py` | `audit_historique/QA_MOTEUR.md`, `qa_checks.csv`, `qa_report.json` |
| Que contenait le mandat? | Aucun script requis | `private/bundle/Site_Entier_Mandat_2026-10-05/START_HERE.md`, `PROMPT_CODEX_OU_WORK.md`, `PROTOCOLE_ET_CRITERES.md` |
| Quel guide a été consulté? | Aucun script requis | Guide PDF du mandat et `audit_historique/validation_guide.md` |
| Où lire le rapport complet? | Générateur fourni dans le ZIP | `rapport/rapport_site_entier.html`, `artifact.json`, `generer_rapport.py`, `generer_html.ps1` |

Les fichiers `inventaire.py`, `emballer.py` et `verifier_portabilite.py` du
paquet documentent les opérations initiales. Ils dépendent davantage de
l'implantation locale d'origine. Le nouveau `reproduce.py` les remplace pour
le transfert/rejeu courant; il ne modifie aucun calcul scientifique.

`MANIFEST_PAQUET.json` à la racine du paquet porte sur ses fichiers livrés.
`snapshot_manifest.json` dans Git porte sur les 13 fichiers de code/configuration
copiés. Le reçu de rejeu porte sur ce manifeste de code, les versions effectivement
chargées, la parité des sorties et les contrôles QA. Ne pas confondre empreinte
d'intégrité, preuve de reproduction et validation physique de la méthode.
