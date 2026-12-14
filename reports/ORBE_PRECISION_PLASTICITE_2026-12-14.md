# Orbe · Faut-il échanger des bits contre des neurones ?

Revue ciblée du 14 décembre 2026 · Huit publications primaires et deux essais de calcul sur le code local.
Périmètre — réseaux à impulsions (SNN), précision des synapses, apprentissage temporel (STDP), croissance, mémoire et prédiction.

## Sommaire

1. [Ce que les publications démontrent](#ce-que-les-publications-démontrent)
2. [Ce qui peut bloquer la plasticité](#ce-qui-peut-bloquer-la-plasticité)
3. [Coût et apprentissage dans Orbe](#coût-et-apprentissage-dans-orbe)
4. [Décision proposée et limites](#décision-proposée-et-limites)
5. [Sources et vérifications](#sources-et-vérifications)

## Ce que les publications démontrent

**Un réseau plus grand peut compenser une partie de la perte liée à des poids peu précis.** Sur MNIST, Matsuzaki et ses collègues rapportent 81,4 % de bonnes réponses avec 6 400 neurones excitateurs et des poids binaires, et 90,9 % avec le même effectif en 8 bits. Les auteurs calculent les changements synaptiques à haute précision. Ils comparent des configurations distinctes. [Journal of Signal Processing (2026/07), § 2 et fig. 2](https://www.jstage.jst.go.jp/article/jsp/30/4/30_105/_pdf#page=2)

```
weight updates are calculated at a high precision

les mises à jour des poids sont calculées à haute précision
```
[Journal of Signal Processing (2026/07), § 2.2](https://www.jstage.jst.go.jp/article/jsp/30/4/30_105/_pdf#page=1)

**La comparaison la plus spectaculaire ne maintient pas la mémoire constante.** Les auteurs comparent aussi 6 400 neurones binaires à 100 neurones en 6 bits. En reprenant leurs 784 entrées entièrement connectées, les poids d’entrée seuls représentent 784 × 6 400 × 1 contre 784 × 100 × 6 bits. Le grand réseau dépense donc **10,67 fois plus** sur ce poste. Calcul de cette revue à partir de [Journal of Signal Processing (2026/07), § 2.1 et 2.3](https://www.jstage.jst.go.jp/article/jsp/30/4/30_105/_pdf).

**Une allocation de bits peut s’apprendre.** Yao et ses collègues apprennent par gradient la durée temporelle et la précision des poids et des impulsions par couche. Ils traitent aussi l’erreur qui survient lorsque l’échelle de quantification est mal adaptée à la nouvelle précision. [Neural Networks (2026/04), résumé](https://pubmed.ncbi.nlm.nih.gov/41325706/)

```
we parametrize the temporal lengths and the bit widths of weights and spikes

nous paramétrons les durées temporelles et les nombres de bits des poids et des impulsions
```
[Neural Networks (2026/04), résumé](https://pubmed.ncbi.nlm.nih.gov/41325706/)

**LitE-SNN combine déjà architecture, élagage, précision et durée de simulation.** La variante intermédiaire atteint 94,52 % sur CIFAR-10 pour 1,23 Mo selon les auteurs. La recherche d’architecture est suivie d’un réentraînement. Cette expérience ne mesure donc pas le coût d’une reconfiguration en plein apprentissage STDP. [IJCAI (2024/08), protocole et résultats](https://arxiv.org/pdf/2401.14652#page=6)

```
the bit-width candidate space is set as {1, 2, 4}.

les précisions candidates sont fixées à 1, 2 ou 4 bits.
```
[IJCAI (2024/08), p. 5 du manuscrit](https://arxiv.org/pdf/2401.14652#page=5)

**Une erreur de classification peut déclencher une création de neurone.** O-NSNN ajoute une unité en sortie après une erreur et peut suspendre temporairement des unités cachées peu actives. Les auteurs disposent de la bonne réponse pour juger l’erreur. Une mise en sommeil n’implique pas que la mémoire physique a été libérée. [Scientific Reports (2023/09), méthodes](https://www.nature.com/articles/s41598-023-34517-w.pdf#page=12)

```
a new neuron is evolved in the following training phase.

un nouveau neurone est créé pendant la phase d’apprentissage suivante.
```
[Scientific Reports (2023/09), plasticité structurelle](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495416/)

**Une réserve réutilisable permet de protéger les anciens apprentissages.** DSD-SNN attribue des neurones libres à une nouvelle tâche, conserve les entrées des anciens et élague les nouveaux qui sont redondants. La part de paramètres utilisée atteint 37,48 % sur le scénario CIFAR-100 à dix étapes. Ce pourcentage décrit l’utilisation du modèle dans cette expérience. [IJCAI (2023/08), § 3 et fig. 5](https://arxiv.org/pdf/2308.04749#page=6)

```
The pruned neurons are re-initialized as empty neurons

Les neurones élagués sont réinitialisés comme neurones disponibles.
```
[IJCAI (2023/08), § 3](https://arxiv.org/pdf/2308.04749#page=3)

## Ce qui peut bloquer la plasticité

**Une synapse peut recevoir une correction et rester immobile.** Sur le banc FACETS étudié par Pfeil et ses collègues, 4 bits permettent de discriminer des entrées synchrones sous certaines conditions. Quand trop peu de contributions sont accumulées, l’arrondi peut rendre le changement nul. [Frontiers in Neuroscience (2012/07), § 3.1 et 4.2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2012.00090/full)

```
some discrete weights may project to themselves

certains poids discrets peuvent être ramenés à leur propre valeur
```
[Frontiers in Neuroscience (2012/07), § 3.1](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2012.00090/full)

**L’arrondi aléatoire permet de conserver de petites corrections en moyenne.** Urbizagastegui et ses collègues l’évaluent pour des nombres flottants de 8 bits. Il faut distinguer la moyenne et la dispersion des trajectoires individuelles. L’étude ne valide pas directement des entiers sur 2 bits. [Neuromorphic Computing and Engineering (2025/09), discussion](https://iopscience.iop.org/article/10.1088/2634-4386/ae01d2)

```
Over many iterations, the average result approximates the expected value.

Sur de nombreuses itérations, le résultat moyen se rapproche de la valeur attendue.
```
[Neuromorphic Computing and Engineering (2025/09), § 5](https://iopscience.iop.org/article/10.1088/2634-4386/ae01d2)

**Une forte erreur de prédiction peut venir d’un signal aléatoire.** Dans un environnement virtuel 3D, Kim et ses collègues utilisent le progrès de l’apprentissage pour orienter l’exploration vers les phénomènes dont la prédiction s’améliore. Le travail porte sur la sélection d’expériences par un modèle du monde. Il ne teste pas le nombre de neurones d’un SNN. [ICML (2020/07), résumé et méthode](https://proceedings.mlr.press/v119/kim20e.html)

```
directs attention to complex but learnable dynamics

oriente l’attention vers des dynamiques complexes mais que l’on peut apprendre
```
[ICML (2020/07), résumé](https://proceedings.mlr.press/v119/kim20e/kim20e.pdf)

## Coût et apprentissage dans Orbe

**Les valeurs de cette section viennent du code local.** Reproduire les deux calculs depuis le dossier Orbe avec `node research/precision-stdp.cjs`. Le [script de diagnostic](../research/precision-stdp.cjs) lit les constantes du [shader](../research/cube.html) et vérifie les hypothèses d’allocation dans le [moteur WebGPU](../research/cube.js). Il ne lit aucune expérience de l’utilisateur.

### Quel espace peut-on récupérer ?

Le mode expérimental intégré à Orbe demande **14 418 168 octets** de tampons WebGPU, soit environ 13,75 Mio. C’est la somme des tailles demandées par le programme, sans la mémoire du pilote, les copies JavaScript ni les allocations transitoires. [Allocations et copie de lecture (2026/12)](../research/cube.js)

| Tampon | Taille | Contenu |
|---|---:|---|
| Graphe des connexions fortes | 8 192 Kio | Une matrice de 8 192 × 8 192 bits utilisée pour les simplexes |
| Copie de lecture vers l’interface | 2 688 Kio | Neurones et synapses |
| 155 648 connexions | 2 432 Kio | Source, délai, poids, trace présynaptique |
| Historique des décharges | 512 Kio | Seize pas |
| États des cellules | 256 Kio | Huit champs par neurone |
| Rapports et paramètres | 248 octets | Deux rapports et une structure de paramètres |

Les poids représentent 608 Kio parmi les 2 432 Kio de connexions. Si on les extrait de la structure actuelle et qu’on les compacte sans surcoût, les économies théoriques sont les suivantes. [Calcul local (2026/12)](../research/precision-stdp.cjs)

| Stockage | Poids seuls | Gain sur tous les tampons, copie inchangée | Gain si la copie est compactée aussi |
|---|---:|---:|---:|
| FP32 actuel | 608 Kio | 0 % | 0 % |
| INT8 | 152 Kio | 3,24 % | 6,48 % |
| INT4 | 76 Kio | 3,78 % | 7,56 % |
| INT2 | 38 Kio | 4,05 % | 8,10 % |

**Conséquence de conception.** Le graphe dense croît comme N². À 16 384 neurones, sa seule matrice prendrait 32 Mio. Je testerais d’abord une représentation des connexions fortes limitée aux 19 entrées de chaque cellule et une réduction des copies vers le navigateur. Avant de remplacer la matrice, il faudra vérifier les mêmes simplexes avec les [cas WebGPU existants](../tests/cube-gpu.cjs) et mesurer la latence. Ces gains restent à tester.

### Que devient une petite correction ?

Le [test isolé (2026/12)](../research/precision-stdp.cjs) reprend la règle excitatrice de [learn()](../research/cube.html) en arithmétique JavaScript. Le poids commence à 2/3, valeur commune aux trois grilles uniformes sur [0, 2]. Huit paires d’impulsions sont espacées de 125 ms, avec un décalage de 5 ms dans chaque paire. Les ordres pré → post puis post → pré sont testés séparément. Le test exclut volontairement la régulation des poids, le recâblage et la rétroaction du réseau.

| Méthode | Poids final pré → post | Poids final post → pré |
|---|---:|---:|
| Référence continue | 0,9155 | 0,3865 |
| INT8, arrondi au plus proche | 0,9176 | 0,4157 |
| INT4, arrondi au plus proche | 0,6667 | 0,6667 |
| INT4, reste conservé | 0,9333 | 0,4000 |
| INT2, reste conservé | 0,6667 | 0,6667 |

Sur cette séquence, le reste conservé permet au poids INT4 de changer dans les deux sens. En INT2, huit paires ne suffisent pas à franchir le palier. L’arrondi aléatoire INT4 donne, dans le sens pré → post, une moyenne de 0,9165 sur 1 024 graines mais une erreur absolue moyenne de 0,1285. Une bonne moyenne peut donc masquer des synapses individuelles très différentes. [Résultats reproductibles (2026/12)](../research/precision-stdp.cjs)

Le résidu exact du test est un témoin de calcul. Garder un résidu FP32 pour chaque synapse coûterait 608 Kio de plus, soit davantage que les 532 Kio économisés en passant les seuls poids de FP32 à INT4. Tester une réserve limitée de résidus, avec son coût compté explicitement. [Dimensions des tampons (2026/12)](../research/cube.js)

## Décision proposée et limites

**Proposition pour une expérience future.** Sur les mêmes signaux et avec un plafond identique de mémoire totale, comparer le réseau courant, le même réseau avec une précision accrue sur les groupes sensibles et une variante dotée de neurones supplémentaires.

1. Enregistrer les prédictions avant d’observer le résultat. Évaluer les trois variantes sur des séquences réservées, avec les mêmes entrées, y compris du bruit imprévisible.
2. Mesurer l’effet réel d’une réduction de précision sur les décharges, les corrections STDP et les souvenirs rejoués. Une faible activité isolée ne donne aucune garantie sur la valeur d’un souvenir.
3. Recruter seulement si les neurones supplémentaires améliorent durablement la prédiction par rapport au réseau courant et aux références simples, sans perte inacceptable sur les anciennes séquences. Si une meilleure précision fait aussi bien à moindre coût, la préférer. Si aucune option ne gagne, conserver la configuration.
4. Mesurer le pic de mémoire pendant le transfert, le temps par pas et les changements répétés de taille. Conserver un retour arrière. Déclencher le pulse au moment où la nouvelle population devient effective.

**État du projet.** Le [SNN principal (2026/12)](../src/snn/recruitment.js.in) ajuste sa taille en fonction des impulsions et de sondes de fidélité. Le [World Model (2026/12)](../src/prediction/live.js.in) compare déjà des prédictions. Il ne pilote pas encore directement cet ajustement. Le moteur expérimental de [8 192 neurones (2026/12)](../research/cube.html) garde ses poids en FP32. Le [test de l’onde (2026/12)](../tests/orbe-eleven-faces.cjs) vérifie que la relecture n’ajoute aucun neurone. [Vidéo du passage réel de 20 à 200](../evidence/pulse-orbe.mp4).

**Limites de la revue.** Aucun des huit articles retenus ne démontre à lui seul un SNN en apprentissage STDP qui change simultanément de taille et de précision INT2/4/8 en direct sous plafond de mémoire totale constant. Cette sélection ciblée ne permet pas de conclure à l’inédit. Les tâches, matériels, précisions et métriques des équipes diffèrent. Aucune mesure énergétique ou de débit sur la carte physique de l’utilisateur n’a été effectuée.

## Sources et vérifications

Les compteurs sont ceux des notices indiquées, consultées le 14 décembre 2026. Ils varient selon l’index et sa date de mise à jour. Ils ne servent pas à classer les résultats.

[Journal of Signal Processing, 2026/07] A. Matsuzaki, R. Kusunose, S. Adachi, K. Ando, T. Asai et T. Marukame. [Performance and Energy Efficiency of Weight-Quantized Spiking Neural Networks with Resistive Memory Synapses](https://doi.org/10.2299/jsp.30.105). Vol. 30, p. 105–108. Hokkaido University. [OpenAlex, 0 citation](https://openalex.org/W7166701598).

[Neural Networks, 2026/04] X. Yao, Q. Hu, F. Zhou, T. Liu, G. Li, P. Wang et J. Cheng. [Towards efficient and accurate spiking neural networks via adaptive bit allocation](https://pubmed.ncbi.nlm.nih.gov/41325706/). Vol. 196, 108350, en ligne en novembre 2025. Institute of Automation, Chinese Academy of Sciences, University of Chinese Academy of Sciences et China Electric Power Research Institute. [Crossref, 1 citation](https://api.crossref.org/works/10.1016/j.neunet.2025.108350).

[IJCAI, 2024/08] Q. Liu, J. Yan, M. Zhang, G. Pan et H. Li. [LitE-SNN — Designing Lightweight and Efficient Spiking Neural Network through Spatial-Temporal Compressive Network Search and Joint Optimization](https://ijcai.org/proceedings/2024/343). P. 3097–3105. National University of Singapore, Zhejiang University, University of Electronic Science and Technology of China, Chinese University of Hong Kong Shenzhen et Shenzhen Research Institute of Big Data. [Crossref, 8 citations](https://api.crossref.org/works/10.24963/ijcai.2024/343).

[Scientific Reports, 2023/09] M. M. Alwis Weerasinghe, G. Wang, J. Whalley et M. Crook-Rumsey. [Mental stress recognition on the fly using neuroplasticity spiking neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495416/). Vol. 13, 14962. Auckland University of Technology, Sri Lanka Technological Campus, University of Southern Queensland, King’s College London et Imperial College London. [Crossref, 3 citations](https://api.crossref.org/works/10.1038/s41598-023-34517-w).

[IJCAI, 2023/08] B. Han, F. Zhao, Y. Zeng, W. Pan et G. Shen. [Enhancing Efficient Continual Learning with Dynamic Structure Development of Spiking Neural Networks](https://ijcai.org/proceedings/2023/334). P. 2993–3001. Chinese Academy of Sciences et University of Chinese Academy of Sciences. [Crossref, 22 citations](https://api.crossref.org/works/10.24963/ijcai.2023/334).

[Frontiers in Neuroscience, 2012/07] T. Pfeil, T. C. Potjans, S. Schrader, W. Potjans, J. Schemmel, M. Diesmann et K. Meier. [Is a 4-Bit Synaptic Weight Resolution Enough? – Constraints on Enabling Spike-Timing Dependent Plasticity in Neuromorphic Hardware](https://doi.org/10.3389/fnins.2012.00090). Vol. 6, 90. Université de Heidelberg, Forschungszentrum Jülich, RIKEN et RWTH Aachen. [OpenAlex, 117 citations](https://openalex.org/W2105533736).

[Neuromorphic Computing and Engineering, 2025/09] P. Urbizagastegui, A. van Schaik et R. Wang. [Stochastic rounding for memory-efficient digital simulation of synaptic plasticity using 8-bit floating-point](https://doi.org/10.1088/2634-4386/ae01d2). Vol. 5, 034014. Western Sydney University et University of Manchester. [OpenAlex, 2 citations](https://openalex.org/W4413922215).

[ICML, 2020/07] K. Kim, M. Sano, J. De Freitas, N. Haber et D. Yamins. [Active World Model Learning with Progress Curiosity](https://proceedings.mlr.press/v119/kim20e.html). PMLR 119, p. 5306–5315. Stanford University et Harvard University. [OpenAlex, 91 citations](https://openalex.org/W3042772609).

**Vérifications.** Recherche thématique par mécanisme, rapprochement des prépublications avec les actes et revues, contrôle des extraits, distinctions entre précision de stockage et de calcul, tâches d’apprentissage et budget mémoire. Le résumé indexé de Neural Networks suffit pour la méthode décrite ici. Aucun résultat chiffré de cet article n’est repris. Les liens vers les manuscrits facilitent la localisation des passages.

`product: Codex` · `execution_location: Local` · `audit_mode: parallel-subagents` · `capabilities_used: web, Crossref, OpenAlex, Node.js, Chrome`.
