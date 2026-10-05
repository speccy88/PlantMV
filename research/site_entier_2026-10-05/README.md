# Étude du site entier — reprise au 5 octobre 2026

Ce dossier conserve le code, la méthode, les conclusions et les vérifications
de l'étude demandée dans `Site_Entier_Mandat_2026-10-05/START_HERE.md`.
Fred a confirmé que **2025 est l'année de référence avant les interventions**.
Il a autorisé l'archivage, le commit et le push dans PlantMV pour une reprise
par un autre agent ou une session future.

**Résultat principal :** parmi les essais étudiés, l'OLS avec interaction
production de pâte × proportion de sapin est le meilleur candidat simple sur
la validation de sélection. Sur les **89 mêmes jours** d'octobre–décembre que
les deux autres finalistes, R² = **0,6830** et CV(RMSE) prédictif = **5,4758 %**.
Le seuil R² > 0,75 n'est donc pas atteint sur cette comparaison. Les essais
enrichis et robustes n'améliorent pas le meilleur simple. Rien ici ne constitue
une qualification officielle Hydro-Québec ou une mesure d'économies.

| Lire | Contenu |
|---|---|
| [HANDOFF_AGENT.md](HANDOFF_AGENT.md) | État exact, décisions du client, actions suivantes et pièges |
| [METHODOLOGIE_ET_RESULTATS.md](METHODOLOGIE_ET_RESULTATS.md) | Sources, formules, fenêtres, scores, diagnostic et limites |
| [REPRODUCTION.md](REPRODUCTION.md) | Installation séparée, import privé, commandes de rejeu et dépannage |
| [CARTE_DES_FICHIERS.md](CARTE_DES_FICHIERS.md) | Correspondance entre conclusions, scripts et preuves privées |
| [evidence/](evidence/) | Reçus de vérification expurgés des observations |
| [snapshot/](snapshot/) | 13 scripts/configurations historiques conservés octet pour octet |

Le code et les conclusions statistiques sont versionnés. Les données d'usine,
prédictions individuelles, équations calibrées et rapports complets restent
dans un **ZIP privé distinct**, conformément à `AGENTS.md` à la racine du dépôt.
Un clone seul permet les tests du lanceur; il ne suffit pas à recalculer les
modèles. Le paquet nécessaire est `Site_Entier_Resultats_2026-10-05.zip`,
11 814 868 octets, 207 fichiers. Son SHA-256 est :

```text
f5f84428387fd0efc3a2d6418992ff82b0a11ae4a7c09288d1ff1cca307c9bdf
```

Ce dossier est une archive scientifique autonome, pas une fonctionnalité du
prototype PlantMV. Il ne change ni l'application, ni son schéma de projet, ni
ses dépendances. Ne pas utiliser le `uv.lock` racine pour cette étude : les
versions scientifiques de l'étude sont épinglées séparément.

Pour démarrer depuis la racine du dépôt avec Python 3.12 :

```powershell
python research/site_entier_2026-10-05/reproduce.py check
python -m unittest discover -s research/site_entier_2026-10-05 -p test_reproduce.py -v
```

Poursuivre avec [REPRODUCTION.md](REPRODUCTION.md) pour le calcul complet.
