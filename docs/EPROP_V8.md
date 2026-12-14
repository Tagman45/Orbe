# V8 Python : traces locales e-prop

## Pourquoi

Sur la [base `be52a19d6651050e13b89ff6ab50608ebdf5218a`](https://github.com/Tagman45/Orbe/commit/be52a19d6651050e13b89ff6ab50608ebdf5218a), `learn_eprop()` appelait `Tensor.backward()` et ignorait les traces et le signal de récompense. Un contrôle interceptant `backward()` a reproduit ce chemin.

## Ce qui change

- Activation explicite par `use_eprop=True` pour ALIF float32 + classification linéaire non compilée. Le chemin supervisé standard reste distinct. L’orbe web n’a pas changé.
- À chaque pas, une trace de membrane et une trace d’adaptation sont calculées par synapse. La dérivée locale du surrogate multiplie la marge dérivée `εv - a × εb`. Les traces sont accumulées sur la séquence sans mémoriser de graphe temporel.
- Le retour d’erreur symétrique utilise le poids de la tête de classification. Une mise à jour SGD bornée à la fin de la séquence entraîne `W_in`, le biais ALIF, `W_rec` hors diagonale s’il existe, et les paramètres linéaires de classification. La température et les constantes ALIF ne sont pas mises à jour par ce chemin.
- `reward_signal` dans [-1, 1] multiplie le pas d’apprentissage par `1 + reward_signal` ; -1 annule la mise à jour. C’est une modulation supervisée, pas un algorithme d’apprentissage par renforcement.

## Rapport à la littérature

[Bellec et al. (2020/08), équations 1, 2 et 27](https://www.nature.com/articles/s41467-020-17236-y) factorisent la mise à jour entre un signal de retour et une trace d’éligibilité locale à chaque synapse. Ici, la lecture est la moyenne des spikes et la perte est calculée à la fin de la séquence. La dérivation locale coupe le gradient des entrées récurrentes et de la porte binaire du reset, et conserve la contribution de l’amplitude adaptative au reset. Il ne s’agit pas d’une reproduction des benchmarks du papier, ni du traceur à cascades historique.

## Vérification

Sur Python 3.12.16 et PyTorch 2.15.0+cpu : **14 tests unitaires** et **suite v8 intégrée** réussis. Les contrôles comparent le passage avant ALIF, trois gradients de substitution sur un seul pas et une mise à jour avec `Tensor.backward` interdit. Contrôles négatifs : traces nulles ⇒ poids cachés inchangés ; récompense -1 ⇒ aucun poids modifié.

Les traces ne croissent pas avec le nombre de pas, mais leur nombre dépend des synapses et du lot. L’encodage d’entrée demeure conservé sur la séquence. Aucun gain de convergence, de vitesse, de mémoire mesurée sur GPU, ni validation Safari n’est établi.

[Bellec et al., 2020/08] Guillaume Bellec et al. « A solution to the learning dilemma for recurrent networks of spiking neurons. » Nature Communications. https://www.nature.com/articles/s41467-020-17236-y
