# Orbe : modèle prédictif local des 11 faces

## Compatibilité du nouveau rendu

Le prédicteur décrit ici le contrat historique v1 : F0–F9 et la coactivité des hubs (ancien F10). Il ne prédit pas encore le nouveau groupe F10=C20. Les résultats d'évaluation ci-dessous restent associés à ce contrat ; aucune performance v2 n'est revendiquée.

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
