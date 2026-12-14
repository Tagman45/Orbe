# Question et mémoire d’expérience

> Cette note décrit la première version à géométrie lexicale. Le [noyau à 11 faces calculé par le SNN](GENESIS_11_FACES_SNN.md) la remplace ; la mémoire locale est conservée.

## Ce qui manquait

Le centre réagissait aux modes et aux spikes, mais l’interface ne recevait aucune question. Il n’existait ni contour propre à une question, ni retour d’expérience conservé.

## Comportement ajouté

- La silhouette dépend exclusivement de la question : type reconnu par des indices lexicaux, puis variations déterministes liées aux mots. La lumière dépend encore du réseau. Les souvenirs ne modifient jamais le contour.
- La mémoire n’écrit qu’après une action explicite. Elle associe la question, un retour utile/à revoir et une note facultative. Limite de 40 entrées, déduplication et suppression avec confirmation. Données locales uniquement, avec repli en session si le stockage est indisponible.
- Le rappel montre jusqu’à trois expériences, par similarité des termes. Une correspondance non exacte exige deux termes communs et un score de Jaccard d’au moins 0,30. Ni interprétation sémantique complète, ni apprentissage du SNN.

## Contrôles

`node tests/snn.test.cjs` : formes distinctes (avec changement de mots au sein d’un type), déterminisme, absence d’écriture sans clic, sauvegarde et relecture, questions non liées, édition, effacement et refus du stockage simulé. Le test vérifie les contrôles de la page, le dessin simulé, le repli GPU et la télémétrie existante. Pas d’essai Safari ou d’exécution GPU attesté ici.
