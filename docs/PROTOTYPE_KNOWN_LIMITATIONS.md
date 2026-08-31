# PlantMV 0.1.0 — Limites connues

Ces limites sont également visibles dans l’application et les rapports.

- Le statut d’acceptation formelle de PLS par Hydro-Québec reste à confirmer. VIP ne remplace pas
  les statistiques t/p d’OLS.
- Le décompte des sources brutes derrière un ratio ou une interaction demeure une décision ouverte;
  le prototype affiche termes et sources au lieu de cacher la complexité.
- P0 offre une seule séparation chronologique. Il n’offre pas la validation glissante, Q², le
  bootstrap ou l’optimisation automatique des composantes.
- Les filtres sont statiques et choisis par l’ingénieur. Le prototype ne les optimise jamais pour
  améliorer une métrique.
- L’interface crée les drapeaux IQR/écart-type actifs avec la population de référence P0 par
  défaut. Les variantes de population et un état inactif restent disponibles dans le contrat
  structuré, mais ne sont pas encore configurables dans le formulaire.
- Les bandes VIF sont des heuristiques de l’application. Le guide examiné n’impose pas un seuil VIF
  universel. Durbin-Watson reste une valeur à revoir selon n, k et le niveau de signification.
- Les unités sont enregistrées comme étiquettes; aucune preuve dimensionnelle complète n’est faite.
- L’historique est append-only et chaque candidat gèle ses entrées de rapport dans son propre
  dossier, mais P0 ne fournit pas encore les hachages immuables, les migrations ou la transaction
  multi-fichiers de Feature 005.
- Les chemins des artefacts Feature 002/003 sont destinés à une réouverture au même endroit. Déplacer
  manuellement un projet peut exiger la correction de chemins; la portabilité durcie est différée.
- Le HTML et le XLSX conservent les tables complètes du candidat; un très grand jeu de lignes peut
  donc produire des fichiers lourds à ouvrir.
- Le prototype est local et mono-utilisateur. Il n’a ni PI Web API, authentification, base de
  données, installateur, télémétrie, PCA interactif, CUSUM, FSU ou calcul d’économies vérifiées.
- Un candidat OLS dont les vérifications P0 passent n’est pas automatiquement une base officielle.
  La revue de la signification physique, du contexte M&V et des approbations demeure nécessaire.
