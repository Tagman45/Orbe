# Expérience de topologie dirigée

Ouvrir cube.html dans Chrome avec WebGPU, puis lancer la simulation. Les trois modes permettent de comparer une onde, un bruit de même probabilité marginale et le retrait du stimulus. Réinitialiser avant de comparer des essais indépendants. La graine initiale vaut 42.

La grille périodique de 32 × 16 × 16 cellules attribue 19 entrées distinctes parmi les 124 voisines locales de chaque cible. Le stockage utilise des lignes entrantes de longueur fixe. Le moteur lit les impulsions retardées dans un anneau de 16 pas. Les délais initiaux vont de 1 à 15 ms. Après recâblage la distance est calculée en coordonnées directes sur la grille entière.

La STDP excitatrice utilise les arrivées et les décharges passées, sans couplage instantané. Toutes les 500 ms simulées, la somme des magnitudes avant arrondi est ramenée au nombre d’entrées éveillées. En cas de déficit, le complément est réparti selon la marge avant saturation. Les liens faibles peu sensibles des cibles récemment actives peuvent recevoir une nouvelle source excitatrice active depuis moins de 20 ms. Le nouveau lien ignore les impulsions qui précèdent sa création pendant son délai de transmission.

## Précision et mémoire

Dans l’Orbe, ouvrir **Fonctions → Réseau → Topologie WebGPU**. Le profil mixte affecte 96 bits par ligne de 19 entrées. Après classement, sept liens reçoivent huit bits, huit en reçoivent quatre et quatre en reçoivent deux. Le classement change avec l’activité, le risque de franchir le seuil en arrondissant le poids et l’erreur de quantification. La répartition globale des formats reste fixe pour ce budget. Les poids sont réellement empaquetés. Le calcul du potentiel reste en FP32.

Une correction STDP insuffisante pour atteindre le niveau entier suivant est reportée dans un résidu FP16. Ce résidu partage un mot avec la trace présynaptique. Un score sur neuf bits atténue les mises à jour des liens sensibles et empêche leur recâblage au-dessus du seuil choisi. Il s’agit d’une protection locale expérimentale. Le profil FP32 permet la comparaison.

Les masques du graphe utilisent 32 Kio. Pour les 8 192 places, le profil mixte réserve 96 Kio de codes et 2 169 856 octets de tampons au total, lecture comprise. Un essai en parallèle porte le total à 4 336 144 octets. Ces chiffres excluent les données JavaScript, les ressources graphiques, les pipelines et le pilote.

## Population

**Adapter la population avec le World Model** compare deux copies sous le même stimulus, après six fenêtres de 100 ms. Le candidat augmente ou réduit la population de 1 024 neurones, entre 4 096 et 8 192. Après quatre fenêtres d’initialisation et douze prévisions, [les critères de décision](../docs/PLAN_GENESIS.md#comment-le-réseau-décide) autorisent ou refusent la bascule. Les places en veille gardent leurs poids en mémoire. Réduire la population active ne libère donc pas les tampons réservés. Le réseau STDP reste distinct du SNN principal et perd ses poids en quittant la session.

Tous les 100 ms simulés, le GPU extrait le graphe fort et explore les prédécesseurs communs jusqu’à douze sommets. Le simplexe strict interdit les liens inverses forts. Le premier témoin est affiché avec ses arêtes. Les compteurs sont des entiers non signés sur 32 bits. Les relevés décrivent la connectivité aux instants échantillonnés. Ils ne démontrent ni une cascade temporelle ni une homologie persistante.

Pour tester, installer playwright-core et Chrome puis lancer `node tests/cube-gpu.cjs` et `node tests/gpu-plasticity.cjs` à la racine. Ces tests utilisent SwiftShader. Le premier vérifie le comptage et la normalisation FP32, le second vérifie l’apprentissage et les formats sur une synapse isolée. `node research/precision-stdp.cjs` compare les tailles des tampons et simule séparément les arrondis. Le script simplex.cjs est une expérience CPU exploratoire distincte avec d’autres paramètres.
