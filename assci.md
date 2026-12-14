# Audit de GENESIS/Orbe : v8 Python et littérature SNN

Base auditée : [`007720872b130e21eb340dce48f7b9ec018285d4`](https://github.com/Tagman45/Orbe/commit/007720872b130e21eb340dce48f7b9ec018285d4). Le moteur Python et l’orbe web sont deux exécutions distinctes.

| Point | État vérifié |
| --- | --- |
| P1, P3 : seuil et gradient ALIF | Correction précédente conservée. Le seuil adaptatif décide du spike ; le surrogate voit la marge par rapport à ce seuil. |
| P2, P7 : ABN et LIF récurrent | Corrigés. Les deux utilisent le seuil effectif pour le déclenchement et leur remise à zéro soustractive existante. Contrôle avant/après sur la même entrée. |
| P4 : ALIF et PLIF | L’ALIF du dépôt ajoute un seuil adaptatif et apprend des constantes temporelles. L’apprentissage de la constante de membrane relève de PLIF ; la variation du seuil relève de l’adaptation ALIF. |
| P5 : gradient asymétrique | Le code est inspiré d’A²SG, sans reproduction vérifiée. Le préprint indiqué est de 2026 ; pas d’attribution ICLR 2025 ni de gain repris comme mesure du dépôt. |
| P6 : `n_input` | Champ de configuration validé, utilisé par l’encodeur scalaire et conservé au chargement du checkpoint. La fusion conserve sa largeur si une modalité est absente. |
| P8 : particules | Les 420 points sont des éléments de rendu, pas des neurones. L’orbe web reste intact. |
| P9 : expériences | Le rappel en navigateur compare des mots. Il ne modifie aucun poids ni le contour. |
| P10 : WebGPU | L’autotest compare huit pas du calcul navigateur et prévoit un repli. Aucun GPU mobile testé ici. |
| P11 : e-prop | L’ancien chemin réutilisait le backprop standard. Le chemin actuel apprend les poids ALIF et le readout via des traces locales, dans un périmètre supervisé. Voir [rapport e-prop](docs/EPROP_V8.md). Le traceur historique reste testé séparément. |
| P12 : énergie | Les chiffres ABN sont ceux de l’article, pas des mesures de ce dépôt ; commentaire ambigu retiré. |

## Deux autres défauts reproduits en déroulant la suite

- Une entrée multimodale incomplète pouvait contourner la projection TAAF. La projection est maintenant appliquée même à une modalité. En concaténation, les canaux des modalités absentes restent à zéro à leur position réservée.
- Après une inférence, PyTorch refusait certaines mutations des tampons en mode entraînement. Puis un deuxième entraînement réutilisait un graphe déjà libéré. ALIF et ABN repartent avec un état par séquence, et l’encodeur scalaire sépare ses tampons d’inférence et d’entraînement.

## Vérification

Python 3.12.16, PyTorch 2.15.0+cpu. Avant correction, la suite v8 échouait sur `n_input` ; le contrôle de seuil détectait un spike en trop. Après correction :

- `python -m unittest discover -s tests -v` : 8/8. Inclut les variantes ABN/LIF, le cycle inférence → deux entraînements pour les trois types de neurones, la conservation de `n_input`, les modalités absentes et le traceur isolé.
- `python snn_brain_v8.py test` : sortie 0, suite intégrée complète sur CPU.
- Pas de démonstration complète, mesure d’énergie, validation CUDA ou Safari. Pas de reproduction des papiers.

## Références et limites

- [Bellec et al. (2018), modèle LSNN](https://arxiv.org/abs/1803.09574) : seuil dynamique et constantes d’adaptation dans un réseau à impulsions.
- [Fang et al. (2021), PLIF](https://arxiv.org/abs/2007.05785) : apprentissage de la constante temporelle de membrane.
- [Kachole et al., ABN, §III-B, équation 4](https://arxiv.org/html/2311.11853v3#S3.SS2) : les termes MG, TRG et SE ajustent le seuil de tir. Le dépôt ne reproduit pas l’équation : son TRG accumule les spikes à décroissance, au lieu de prendre l’historique des variations du seuil.
- [A²SG (2026), préprint](https://arxiv.org/abs/2606.11236) : gradient adaptatif et asymétrique. [AdaptSG (2025), préprint](https://arxiv.org/abs/2510.24461) : l’effet de la pente dépend de la tâche ; pas de gain présumé ici.
