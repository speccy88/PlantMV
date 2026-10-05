# Traces vérifiables sans observations

- `archive_verification.json` : nom, taille, nombre de fichiers et SHA-256 du
  ZIP livré; son CRC et ses empreintes internes ont été vérifiés.
- `original_portable_replay.json` : reçu du premier rejeu dans un nouveau
  dossier hors dépôt; cinq comparaisons, sources intactes, 19 PASS.
- `source_integrity.json` : inventaire des 883 fichiers métier originaux,
  tous inchangés après l'étude. Il ne prétend pas que ces 883 fichiers sont
  tous présents dans le paquet portable.
- `repository_replay.json` : reçu du rejeu depuis le présent dossier Git;
  versions, empreinte du manifeste de code, 25 comparaisons CSV, deux audits
  d'identité, sources brutes intactes et 19 PASS.
- `code_checks.json` : huit tests du lanceur, contrôles Ruff, empreintes du code
  et import officiel neuf. La suite de l'application n'a pas été relancée :
  aucun code applicatif ni aucune dépendance du prototype n'a été modifié.

Ces reçus ne contiennent ni observations, ni coefficients calibrés, ni adresse
serveur, ni chemin utilisateur. Les journaux détaillés restent sous `private/`.
Ils ne constituent pas une attestation de conformité externe.

Pendant la mise au point du lanceur, sa première vérification de contenu exact
a refusé le paquet parce que `START_HERE.md` racine avait été ajouté après le
manifeste historique. Le code final reconnaît les deux fichiers racines par
leurs empreintes fixes, tout en exigeant toutes les autres entrées et en rejetant
les ajouts inconnus. Les sources et les calculs scientifiques n'ont pas changé.

La génération initiale du moteur comportait aussi deux échecs de harnais QA,
conservés dans le ZIP (`qa_report_initial_harness.json` et
`qa_report_taxonomy_text_difference.json`). Le reçu final ne les efface pas;
il décrit les 19 vérifications après réparation du harnais.

Le HTML historique a subi une vérification structurelle; la QA visuelle et
de navigation dans un navigateur n'a pas été réalisée. Le reçu du dépôt
conserve explicitement `html_browser_visual_qa: NOT_PERFORMED`.
