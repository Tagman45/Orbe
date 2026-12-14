# V8 Python : le seuil adaptatif déclenche réellement le spike

**Base :** [8bb1248e3b610f3081ecd7bed455a62fb217922b](https://github.com/Tagman45/Orbe/commit/8bb1248e3b610f3081ecd7bed455a62fb217922b).

Le seuil effectif était calculé mais ne servait qu’à la remise à zéro. Le déclenchement entraînement/inférence compare maintenant la marge `V - seuil_effectif` à zéro. Le centrage se fait avant la fonction de gradient de substitution : l’amplitude et la décroissance de l’adaptation reçoivent un gradient. Le calcul du seuil et la remise à zéro restent inchangés.

## Contrôles effectués

- Python 3.12.16, PyTorch 2.15.0+cpu. `python tests/test_alif_v8.py -v` : 3 tests réussis après correction. Avant la correction, le spike excédentaire apparaît avec les trois substituts testés et le contrôle de gradient échoue.
- Cas couverts : adaptation active en entraînement et inférence, adaptation nulle et égalité exacte au seuil, gradients d’amplitude et de décroissance.
- `python snn_brain_v8.py test` : le test d’intégration global reste bloqué avant et après par `NetworkConfig.__init__() got an unexpected keyword argument 'n_input'`. Observation historique : ce blocage est corrigé et retesté dans [l’audit v8](../assci.md).
- `node tests/snn.test.cjs` : test de l’orbe web réussi ; `index.html` inchangé. Pas de test CUDA, MPS ou GPU Safari.
