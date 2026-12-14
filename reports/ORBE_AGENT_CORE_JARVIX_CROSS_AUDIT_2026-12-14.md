# Intégration AgentCore / Orbe / JARVIX — audit du 14 décembre 2026

Statut : **PARTIEL — prototype isolé, sans activation sur `main`**.

## Sources et versions

- Orbe : https://github.com/Tagman45/Orbe (branche main étudiée le 2026-12-14).
- Héritage JARVIX v15 : https://github.com/Tagman45/Orbe/tree/main/archive/heritage-genesis-jarvix-sosc-20261214/sources/02-jarvix/v15
- Audit de référence : `archive/heritage-genesis-jarvix-sosc-20261214/audits/02-jarvix/report.md`.
- Cahier : `archive/heritage-genesis-jarvix-sosc-20261214/CAHIER_ORIGINEL.md`.
- World model : `docs/WORLD_MODEL_ORBE.md`.
- Agent SNN : `docs/AGENT_SNN.md`.
- AgentCore original : fichier utilisateur `agent_core.py` (non présent dans le dépôt Orbe à la date de revue ; SHA-256 b765c105f8b41eaa9b792970462f66ba7725fd98e93fcec9c35d0e0666ab5cd7).
- AgentCore corrigé : artefact local séparé `agent_core_corrige.py` (SHA-256 ae0a6bca0150a1329243f20e70d63faf4b103b95139e7bded22b217c289923cb). Non intégré au runtime tant que ses importations Nexus ne sont pas disponibles.

## Règles d'intégration et de non-régression

1. **Ne pas remplacer** les sources archivées JARVIX v15, GENESIS et SOSC. L'archive conserve les claims historiques, y compris les claims non prouvés.
2. **Ne pas changer** les onze faces F0-F10, les 20 capacités et leurs taux de spikes. Les mesures de mars et décembre ont des nomenclatures différentes.
3. **Séparer** la télémétrie AgentCore des spikes SNN : un événement ReAct, un vote d'agent ou une sortie LLM ne prouvent pas un potentiel, une plasticité ou une conscience.
4. **Fail closed** pour les réussites AgentCore : vérification réelle des tests, nombre de tâches complet, refus de faux DONE.
5. Les patches et les commits exigent une autorisation explicite. Aucun `git add` global sur un répertoire utilisateur.
6. La mémoire Orbe est distincte de MemLLM. Aucun import de souvenirs ou de mesures sans provenance, validité et horodatage.
7. Le world model actuel est un **prédicteur action-conditionné du simulateur**, non un modèle du monde extérieur. Conserver ses tests sur graines réservées.
8. Le contrôle adaptatif existant vote des ressources sur des règles documentées, pas sur un apprentissage prouvé.

## Résultats du code et points de portage

- `backend_manager.py` de JARVIX v15 expose NumPy, Torch CPU, Torch CUDA et CuPy ; aucun moteur Hexagon Snapdragon natif.
- `ofa_hardware.py` annonce NVDEC/OFA NVIDIA, et prévoit OpenCV CPU. Un téléphone Qualcomm exige des adaptateurs vidéo distincts et des benchmarks sur appareil.
- `toposnn_hybrid_pro_final.py` appelle `BackendManager(use_torch=...)`, alors que la signature présente est `BackendManager(config=None)`. **Incompatibilité directe**.
- `toposnn_hybrid_pro_final.py` initialise des tenseurs puis remplace deux fois `self.v` à partir de `new_v` dans le même step : vérifier la branche de secours avant tout port.
- `jarvix_server.py` expose Flask avec CORS global `*` et Socket.IO à origine universelle. Ne pas exposer ce serveur sur Internet ni le réutiliser sans authentification et restriction réseau.
- `docs/WORLD_MODEL_ORBE.md` donne des erreurs séparées par jeux d'entraînement et de test ; cela ne prouve aucun gain cognitif.
- L'audit `audits/02-jarvix/report.md` confirme des erreurs de réfractaire, STDP/Dale, bus non causal, et approximations IIT. Ne pas reprendre les métriques comme preuves validées.

## Livraison sur cette branche

- `research/agent-observer-v1.js` : adaptateur **lecture seule** qui accepte des événements AgentCore sous contrôle de cohérence. Aucune injection dans le SNN.
- `tests/agent-observer-v1.test.cjs` : tests de refus des faux succès, limites d'historique, événements invalides.
- L'adaptateur reste expérimental et **n'est pas importé dans les deux HTML**.

## Tests et blocages

- AgentCore corrigé local : compilation Python et 6 tests ciblés avec dépendances simulées, réussis. Pas de test d'intégration Nexus.
- Adaptateur JS : 12 assertions Node réussies localement.
- **Non mesuré :** performance Snapdragon/Hexagon, navigateur iPhone, compatibilité du runtime Nexus, gains SNN-LLM.
- **Non réalisé :** publication du fichier Python corrigé dans un dépôt Nexus, mise en production, sauvegarde MemLLM (accès au dépôt privé non confirmé via le connecteur).

VERDICT : **À RÉVISER** pour l'intégration complète ; la séparation et les contrôles isolés sont vérifiables.
