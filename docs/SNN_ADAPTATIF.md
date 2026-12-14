# GENESIS : SNN à seuil adaptatif

## Périmètre

Orbe statique : 20 nœuds, mêmes liens, couleurs, contrôles et rendu Canvas. Pas d'entraînement, de service distant ni de dépendance ajoutée. Pas de changement aux interfaces publiques de télémétrie.

## Simulation

Un pas fixe de 1/24 s intègre la fuite du potentiel, les entrées du mode courant et les spikes du pas précédent. Le déclenchement compare le potentiel au seuil **base + adaptation décroissante**. Il remet le potentiel à zéro, augmente l'adaptation et alimente une trace visuelle. Les calculs JavaScript et WGSL utilisent des entiers avec une échelle de 1024. Le WGSL est utilisé seulement après huit pas concordants avec JavaScript sur une entrée synthétique, sinon la simulation reste en JavaScript. Un échec pendant l'exécution reprend à partir du dernier état calculé. Le calcul est local ; les modes de démonstration ne sont pas un LLM.

## Vérification

`node tests/snn.test.cjs` : scénario nominal, seuil qui bloque effectivement un spike, propagation, 30 pas fixes, adaptateur absent, panne GPU simulée et reprise, 80 images avec Canvas simulé, modes et télémétrie. Les mêmes assertions sont passées dans un moteur V8 avec interfaces simulées. La validation du shader et de la parité est incluse à l'exécution du navigateur, mais aucune exécution sur le GPU d'un iPhone ni mesure de vitesse n'est attestée ici.

Base : [HTML déployé avant intégration](https://github.com/Tagman45/Orbe/commit/072785c3b2ea4f43f4343406d62363d86dc07450).
