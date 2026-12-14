# GENESIS — pilote adaptatif du 14 décembre 2026

Base publique conservée : 1d91269a72eb01cc98e08c2cdaecb6c5e6d115db. Branche expérimentale : 795debc31f3be1faa3eb4940b4a591781e9d1bfe.
La préversion est séparée du site stable ; ses clés localStorage sont préfixées pour ne pas modifier la mémoire stable. Le chargement du LLM est volontaire.

## Résultats effectivement observés
- 11/11 assertions d'intégration dans chacun des deux scénarios de consolidation, avec DOM simulé en V8, sans navigateur réel. Refaire sur la branche expérimentale avec `node tests/adaptive-integration.cjs` puis `GENESIS_ACCEPTED=1 node tests/adaptive-integration.cjs`.
- Candidat refusé : « Pourquoi une étoile brille ? », révision 0. Candidat accepté : « Comment une batterie stocke-t-elle l'énergie ? », révision 1, MAE du rejeu 0,109375 → 0,1036458333. Il s'agit du rejeu de la trace, pas d'une mémoire sémantique ou d'un test de connaissances.
- Réglage initial : 0/15 traces améliorées. Réglage de stimulation 220 + 220 × activité précédente choisi après exploration. Sur 15 nouvelles traces (candidats indépendants) : 1 amélioration, 7 inchangées, 7 dégradations ; un candidat passe les garde-fous. Pas de preuve de généralisation ou de réduction de l'oubli catastrophique.
- Banc déterministe sur 2400 pas, stimulation par groupes identique pour 20/80/320 : activité moyenne 6,4604 % → 7,6979 %, pic 40 % inchangé, 96 franchissements de seuil et 96 stimulations motivées programmées dans chaque configuration. Les répliques identiques ne sont pas trois preuves indépendantes. Gain borné à 1,25 ; m1 final -0,11049. Pas de criticité démontrée.
- WebLLM : syntaxe du worker validée, repli sans GPU testé. Version 0.2.89 et ID Qwen2.5-0.5B-Instruct-q4f16_1-MLC présents dans les sources amont consultées. Téléchargement et génération non exécutés. Contexte 512, 64 tokens max ; disponibilité CDN et compatibilité des paramètres restent à tester.

## Limites et suite
- Le moteur reste un SNN discret au pas de 41,67 ms ; les bursts biologiques rapides ne sont pas reproduits. Homeostasie bornée ≠ criticité auto-organisée. REM alterne des traces acceptées ; aucune preuve de créativité. Le réveil réduit les entrées, sans banc autonome de rappel complet.
- La consolidation synaptique est limitée à 20 neurones Q10, rayon d'origine. Le cycle ne fonctionne pas lorsque Safari suspend la page. La file persistante n'est pas une transaction atomique avec les poids.
- Le rendu est encore Canvas 2D projeté. Le tap de face est testé via l'inspecteur simulé, pas sur appareil. Vérifier disposition, mémoire, stabilité, confidentialité réseau, TTFT et débit sur Safari iPhone et WebGPU de bureau.
- Approches à comparer : wllama (https://github.com/ngxson/wllama), WebLLM (https://github.com/mlc-ai/web-llm), Transformers.js (https://github.com/huggingface/transformers.js). Sources conceptuelles à recroiser : https://doi.org/10.1093/cercor/bhl152 ; https://doi.org/10.1038/s41467-020-17236-y ; https://arxiv.org/abs/1608.07035 ; https://doi.org/10.1371/journal.pcbi.1010628.
- Verdict : À RÉVISER. Aucune mesure Safari physique ni inférence réelle. Ne pas fusionner automatiquement la branche expérimentale.
