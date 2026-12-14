# GENESIS : onze faces et lectures du SNN

## Contrat actuel — 14 décembre 2026

Le noyau actif possède onze vraies faces planes (intersection de demi-espaces). F0–F9 sont inchangés ; F10 lit C20 (indice 19). Les onze groupes forment une partition des 20 capacités. Chaque taux est calculé par la même formule, sur les spikes réellement produits. La coactivité des hubs reste disponible séparément et conserve son usage historique. Le rôle de hub, les poids et la topologie SNN ne changent pas. Voir [le rapport](../reports/ORBE_11_FACES_INTEGRATION_2026-12-14.md).

## Statistiques et contrats

`readOrbeFaceStatistics()` expose les comptes exacts, les possibilités, les taux bruts, la coactivité séparée et la variance empirique sur au plus 100 fenêtres directes. Cette variance n'est pas un intervalle de confiance : les fenêtres peuvent être dépendantes. `readOrbeReadoutContract(1|2)` décrit les noms des emplacements. Les enveloppes des widgets existants restent inchangées. L'aire projetée ne mesure pas un taux.

## Historique — ancienne lecture (v1 uniquement, non normative)

## Littérature

Bellec et al. décrivent un neurone dont le seuil monte après un spike puis revient progressivement vers sa valeur de base. Leurs résultats portent sur des réseaux entraînés et des tâches définies. [Bellec et al. (2018/12), §2, pp. 2–3](https://proceedings.neurips.cc/paper/2018/file/c203d8a151612acf12457e4d67635a95-Paper.pdf#page=2)

Maass, Natschläger et Markram distinguent le réseau récurrent qui produit une dynamique transitoire et la lecture qui en extrait une sortie. Leur modèle étudie des circuits et des lectures entraînables. [Maass et al. (2002/11), résumé](https://pubmed.ncbi.nlm.nih.gov/12433288/)

## Adaptation au projet

- Entrée : jusqu’à 48 groupes ordonnés de trois caractères, encodés en deux stimulations chacun. Seuil adaptatif et réseau récurrent existants : 20 neurones, 49 liens dirigés. La lecture visuelle utilise les décomptes de spikes, pas des classes de questions.
- F0–F9 : regroupement des couleurs du projet. Le signal historique coact_hubs (ancien emplacement numérique 10, v1 seulement) compte les pas où un hub émet près d’une impulsion d’un autre hub (quatre pas au maximum). C20 garde son rôle de hub, sans nouvelle capacité prétendue.
- Le contour comporte 11 secteurs. Les particules rejouent les états enregistrés pendant le passage de la question dans le SNN. Le calcul de ce passage utilise le même pas JavaScript que le mode de secours. La mémoire locale est indépendante du contour.
- Ni entraînement, ni lecture de pensées, ni validation biologique, ni compréhension du langage établis. Le fait que la forme change avec les connexions ne démontre pas qu’elle encode le sens des phrases.

## Contrôle discriminant

Même texte et même stimulation, récurrence normale puis matrice synaptique mise à zéro. Le test vérifie les formes, le déterminisme, les 11 secteurs, la reprise des contrôles, la mémoire et le rendu Canvas simulé.

| Question synthétique | Pas | Spikes, réseau intact | Spikes, sans récurrence | Faces dont l’activité change |
| --- | ---: | ---: | ---: | ---: |
| Pourquoi une étoile brille ? | 139 | 58 | 53 | 5 |
| Comparer une étoile et une planète | 179 | 77 | 68 | 7 |
| Pourquoi la batterie chauffe ? | 149 | 62 | 57 | 3 |

`node tests/snn.test.cjs` exécuté sur Node 24.24.0. Pas de test Safari/iPhone ni de benchmark de performance.

## Sources

[Bellec et al., 2018/12] Guillaume Bellec et al. « Long short-term memory and learning-to-learn in networks of spiking neurons. » NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html

[Maass et al., 2002/11] Wolfgang Maass, Thomas Natschläger, Henry Markram. « Real-time computing without stable states: a new framework for neural computation based on perturbations. » Neural Computation. https://pubmed.ncbi.nlm.nih.gov/12433288/
