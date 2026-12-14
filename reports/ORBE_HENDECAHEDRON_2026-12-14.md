# GENESIS — Hendécaèdre adaptatif à onze faces véritables
Date : 2026-12-14. Base SNN : e3626c760fa8ca565a71038cf88ea26af2d66a16. Prototype de recherche non intégré à l'interface.

## Défaut initial confirmé par le code
selfMesh construit 24 sommets et 44 triangles, regroupés en 11 zones. Ces zones ne sont pas onze faces planes. Le polyèdre visible peut masquer des faces arrière. Un objet fermé convexe ne peut pas montrer toutes ses faces simultanément depuis une seule vue extérieure.

## Alternatives
- Prisme à base nonagonale : 11 faces planes, mais neuf côtés et deux bases très différents.
- Pyramide décagonale : 11 faces planes, mais une base et dix côtés ; une déformation libre des sommets peut perdre la convexité.
- Intersection de onze demi-espaces : retenue. Dix normales en cinq paires antipodales, plus une normale de coactivité F10. Directions entières proches de celles d'un icosaèdre à un sommet retiré. Ce n'est pas un hendécaèdre régulier. L'affectation spatiale est une convention de visualisation, non une anatomie démontrée.

## Construction et preuve
P(r) = { x : a_i · x <= H_i / 10000, i=0..10 }, avec a_i entiers fixes.
H_i = arrondi(10000 ||a_i|| [1+0,6 sqrt(r_i)]), pour les taux bruts mesurés r_i dans [0,1].
Pas de normalisation sur le maximum courant, pas d'activité fictive au silence, pas d'animation injectée dans les taux.
Distance normalisée h_i = H_i/(10000 ||a_i||). Quantification explicitée, erreur absolue <= 1/(20000 min ||a_i||), environ 5e-7.
Le plus grand produit scalaire entre deux normales unitaires distinctes vaut environ 0,4509198182. Les distances restent proches de [1,1,6]. Donc, au point x_i=h_i n_i, toute autre inégalité est strictement satisfaite (marge conservative >0,278). Une petite région plane ouverte existe autour de x_i : chaque plan définit une vraie face non redondante.
Trois des cinq paires antipodales sont indépendantes : leur intersection borne le volume ; l'origine est strictement intérieure. L'ensemble est convexe, fermé, borné et de dimension trois. Il a exactement onze facettes pour toute entrée valide, indépendamment du nombre de tests.
Les intersections des triplets sont rationnelles. Les décisions d'appartenance, de coplanarité, de déduplication et d'ordre angulaire utilisent BigInt ; la conversion flottante ne sert qu'au rendu et à certains diagnostics. Le contour ne dessine que les onze polygones, pas les diagonales d'une triangulation.

## Contrôles
Premier prototype flottant : 4109 configurations passaient ; 5 échecs sur 330 cas proches de la symétrie. Abandonné pour les décisions topologiques.
Version exacte : 4439 configurations synthétiques (dont 330 proches de la symétrie, 2048 coins et 2048 pseudo-aléatoires à graine fixée) ; toutes passent. Certains cas se répètent. 4 entrées invalides rejetées. V=17..18, F=11, Euler=2, chaque arête appartient à deux faces avec orientations opposées, marge minimale observée 0,27852856, aire minimale 0,36088997, résidu flottant max 4,44e-16.
SNN : 45 passages (15 questions x 20,80,320 neurones), 200 fenêtres de 12 pas du direct. Toutes passent. 15 signatures distinctes à 20 neurones, 40 sur 45 passages. Une même question reproduit ses supports. Volumes des questions 6,919867..7,947122 ; silence 6,115543. Ces valeurs sont des unités géométriques arbitraires. Pas de preuve de compréhension textuelle ni de criticité.

## Intégration proposée, non effectuée
Utiliser shape.rates en rejeu et les taux bruts de recordSpike en direct. Source indisponible : conserver le dernier état valide en l'indiquant, ou afficher explicitement la géométrie de référence, sans prétendre mesurer un silence. La F10 représente la coactivité des hubs, pas une population indépendante. Un taux déplace son propre plan ; la surface et les arêtes changent aussi avec les voisins. Les aires ne sont pas une mesure indépendante de l'activité.
Calculer uniquement quand les supports changent (12 pas = 0,5 s en direct), pas à chaque frame. Interpoler les supports si souhaité, avec état intermédiaire signalé ; conserver les mesures brutes. Remplacer le rendu de triangles par polygones avec contours, conserver les couleurs F0..F10. Pour un polyèdre convexe, sélectionner les faces visibles avec les normales, puis permettre une rotation ou un dépliage exact des onze faces. Ne pas dessiner des faces arrière par-dessus les faces avant.
À tester avant activation : latence réelle iPhone, rendu, toucher, occlusion, coexistence avec halo, zoom, mémoire, prédiction et WebLLM. Aucun test Safari physique. Pas de changement des HTML actifs.

## Sources
- CGAL, intersection de demi-espaces : https://doc.cgal.org/latest/Convex_hull_3/group__PkgConvexHull3Functions.html
- Icosaèdre et géométrie duale : https://mathworld.wolfram.com/Icosahedron.html
- Invariant d'Euler : https://mathworld.wolfram.com/PolyhedralFormula.html
- Code du prototype : research/hendecahedron.js ; test : node tests/hendecahedron.cjs.
Verdict : construction géométrique démontrée et testée ; intégration à réviser.
