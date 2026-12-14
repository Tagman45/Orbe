# Orbe : modèle prédictif local des 11 faces

## Compatibilité du nouveau rendu

Le laboratoire propose v1 historique et v2 (F0–F10 dont C20). Le changement de contrat invalide l'ajustement. Les deux utilisent les mêmes séquences et le même estimateur. Les états du SNN concordent sur 48 transitions contrôlées.

| Neurones | Contrat | MAE modèle (pp) | Sans action (pp) | Persistance (pp) |
|---:|---|---:|---:|---:|
|20|v1|0,3042|4,3083|4,8564|
|20|v2|0,1263|3,4744|3,8604|
|80|v1|0,5822|5,3559|5,7368|
|80|v2|0,1358|3,5775|3,9551|

Résultats V8, 216 transitions d'entraînement et 108 réservées par cas. Les quatre passent le seuil de 5 % d'amélioration sur leurs propres références. Les erreurs v1/v2 ne sont pas directement comparables : la cible F10 diffère. Pas de preuve de gain cognitif. Reproduction : `node tests/world-v2-and-io.cjs`.

## Contrat historique

Modèle du **simulateur Orbe**, pas du monde extérieur. État observé : activité de F0–F10 durant la dernière fenêtre et dernier mode. Action : choix d’un des huit modes. Cible : activité moyenne de chaque face durant les 12 prochains pas, soit 0,5 s de simulation. Le moteur ALIF existant fournit les observations, sans serveur distant.

Le prédicteur linéaire régularisé apprend sur des transitions simulées. La prédiction est calculée avant que l’action soit exécutée. « Observer » joue ensuite l’action dans le SNN et affiche la mesure. La tête texte formate les écarts et les faces les plus actives à partir de ces valeurs ; ce n’est ni un LLM, ni un mode vocal. Le labo ne modifie pas les poids du SNN ni ses souvenirs. Une nouvelle configuration de poids invalide le prédicteur en session.

## Évaluation

24 séquences d’entraînement (216 transitions) et 12 séquences de test distinctes (108 transitions), générées avec des graines disjointes. Deux références : rester sur l’état actuel, ou ajuster le même type de modèle sans l’action future. Pour activer la prédiction, son erreur moyenne doit être au moins 5 % inférieure à celle des deux références. Le seuil et le banc sont locaux à cette expérience. Cela ne valide pas des actions du monde réel, un horizon plus long ni une généralisation à des questions.

| Neurones | Rayon cible | Modèle avec action (pp) | Modèle sans action (pp) | État inchangé (pp) |
| ---: | --- | ---: | ---: | ---: |
| 20 | origine | 0.30 | 4.31 | 4.86 |
| 80 | origine | 0.58 | 5.36 | 5.74 |
| 80 | 1.04 | 0.85 | 6.50 | 6.76 |

Contrôles Node : séparation des jeux, comparaison aux deux références, changement de prédiction selon l’action, aucune mutation avant « Observer », invalidation après changement du rayon, forme de la sortie et énoncé textuel. Ces tests ne mesurent pas la vitesse sur iPhone.

## Référence

[Hafner et al., 2025/04] Danijar Hafner et al. « Mastering diverse control tasks through world models. » Nature. https://www.nature.com/articles/s41586-025-08744-2

Le papier utilise un modèle appris pour prévoir les conséquences d’actions et soutenir le choix de l’agent. Orbe reprend seulement la condition sur l’action et l’évaluation de la conséquence. Il ne reproduit ni Dreamer, ni son acteur/critique.
