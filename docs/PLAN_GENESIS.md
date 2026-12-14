# Reconstruction de GENESIS

## 1. Rendu et mesures disponibles

L’Orbe entoure un hendécaèdre transparent à onze plans distincts. La vue dynamique place les vingt groupes par ACP sur les 48 dernières traces disponibles. Le rayon maximal du nuage est borné par la sphère inscrite de référence. La vue fixe conserve la disposition conventionnelle.

Dans Fonctions → Réseau → Topologie WebGPU, les 8 192 neurones sont agrégés en vingt tranches contiguës de la grille. Les taux des onze faces utilisent les effectifs exacts de chaque tranche sur 100 ms. La luminosité relative et l’ACP utilisent les taux rapportés au maximum de la fenêtre. Les liens additionnent les magnitudes des poids. Ces groupes spatiaux ne démontrent aucune spécialisation fonctionnelle. Le World Model en direct prédit la fenêtre suivante. Le moteur expérimental utilise son propre prédicteur. Au retour, le SNN reprend son prédicteur sans comparer les observations des deux moteurs.

Les onze normales sont réparties sur une sphère par répulsion puis équilibrées. La coque fixe possède 18 sommets et 27 arêtes. Les trois faces de chaque sommet évitent les anciennes pointes à cinq faces. Les onze aires sont égales en 3D. La projection à l’écran dépend de l’orientation.

En vue déformable, chaque plan avance selon la racine du taux de son groupe. Le gain initial de 0,16 est divisé par deux jusqu’à conserver 18 sommets, un rapport maximal de 1,35 entre aires et de 1,24 entre rayons. Ces bornes sont des choix visuels. Le test `node tests/balanced-shell.cjs` explore les 2 048 combinaisons extrêmes.

Un clic ou un toucher oriente et souligne la face visible. Sa fiche précise le groupe, son rôle historique, l’effectif, les impulsions, leur part dans le réseau et le taux par occasion de décharge. En direct, la prévision et la dernière erreur absolue concernent la seule face sélectionnée. Pendant une relecture, la fiche se limite aux mesures du passage. Les boutons F0 à F10 permettent de voir aussi les faces arrière. [Aperçu ordinateur](../evidence/orbe-face-details-1280.png) · [Aperçu mobile](../evidence/orbe-face-details-390.png)

Utiliser readOrbeVisualShell() pour les sommets affichés. readOrbeGeometrySnapshot() conserve le modèle géométrique historique pour la reproductibilité.

L’inspecteur indique les intitulés transmis par l’utilisateur. C8 donne le taux du groupe associé, C10 l’erreur moyenne sur les onze prédictions en direct, C16 l’entropie de la distribution des événements entre groupes et C19 le rayon spectral estimé des poids configurés. Pour C18, le coefficient de variation des intervalles est calculé par neurone de C18 sur les 240 derniers pas au plus, puis moyenné pour ceux ayant émis au moins trois impulsions. La définition historique exacte de R2 reste à confirmer. Les taux bruts continuent de piloter le rendu.

## 2. Nombre de neurones et précision des poids

Dans **Fonctions → Réseau → Agent piloté par le SNN**, choisir le budget des poids et la précision minimale. Demander une décision ponctuelle ou cocher **Adapter en direct après comparaison par le World Model**. Les deux modes automatiques sont facultatifs. Dans la préversion, désactiver le cycle de sommeil pour ce réglage.

Le vote mesure les impulsions des vingt groupes. En direct, deux fenêtres successives de 48 pas doivent donner le même budget arrondi à 64 octets près. Si les activités moyennes sont aᵢ, la fraction mobilisable est √((Σaᵢ)² / (20 Σaᵢ²)). Au silence, le réseau conserve sa configuration. Cette règle et les seuils de contrôle sont des choix d’ingénierie. Le réseau fournit les observations utilisées pour décider.

L’agent essaie les tailles disponibles de 5 120 à 20 neurones. Il explore trois tolérances de quantification par groupe, plus strictes pour les groupes actifs. Il compacte les poids en INT2, INT4 ou INT8 et peut employer FP16 sur CPU si nécessaire. Les potentiels et les calculs restent en virgule fixe Q10. Le budget inclut les octets de poids, y compris les arrondis par groupe. Les index CSR, les échelles, les états, les copies GPU et les allocations temporaires s’y ajoutent.

Pour chaque taille, la comparaison porte sur la version Q10 de même taille. Sur les sondes, l’écart entre événements doit rester au plus à 10 %, l’écart de taux à 0,04 et celui du rayon spectral à 0,03. Les cinq blocs chronométrés sur CPU doivent rester sous 4 ms par pas en moyenne par bloc. Ces contrôles ne prouvent ni un gain de précision sur toutes les entrées ni une augmentation des connaissances. Les nouveaux neurones sont des répliques reliées selon la topologie GENESIS.

Les neurones communs aux deux tailles gardent leur état lors d’un vote. **Ajuster N** demande une seule évaluation depuis la scène. Si le nombre augmente, deux ondes parcourent l’Orbe pendant 2,4 secondes. Elles attendent la fermeture du panneau et la visibilité du centre du canevas. **Revoir le pulse** rejoue uniquement l’effet de la dernière hausse. Le réglage système de réduction des animations conserve le bilan chiffré sans les ondes. Une baisse annule la relecture. Voir [la vidéo](../evidence/pulse-orbe.mp4) et [la capture](../evidence/pulse-visible.png). La console expose `readOrbeCapacity()` et `readOrbeLiveWorld()`.

Le [bilan des publications et des essais](../reports/ORBE_PRECISION_PLASTICITE_2026-12-14.md) distingue le budget des poids de celui des tampons WebGPU. Pour reproduire le diagnostic indépendant des sessions utilisateur, lancer `node research/precision-stdp.cjs`.

Le test `node tests/recruitment.cjs` donne 320 neurones en précision mixte et 200 avec un plancher INT8 pour la même activité et 1 400 octets, sans contrainte de temps dans ce test. Les tailles réelles dépendent du signal et de la machine. Le calcul WebGPU lit les poids entiers compactés. Il vérifie la parité avec JavaScript avant activation et revient au CPU en cas d’échec. La vérification locale a utilisé Chrome avec WebGPU logiciel. Le [moteur STDP distinct](../research/WEBGPU.md) propose des poids mixtes, INT2, INT4, INT8 ou FP32.

Sur les sondes du SNN principal, chaque arrondi est testé isolément sur le potentiel juste avant le seuil. Le nombre de franchissements modifiés par lien détermine les groupes prioritaires pour dépenser les octets disponibles en précision supplémentaire. Un profil affiné doit repasser les contrôles de fidélité.

## 3. Prédiction et mémoire

Le prédicteur direct choisit pour chaque face et chaque mode la méthode dont l’erreur absolue cumulée est la plus faible sur les observations passées. Il compare le dernier état, un filtre linéaire NLMS et la médiane des 48 dernières fenêtres disponibles. Il enregistre la prévision avant de recevoir l’observation suivante. Un changement de poids ou de taille redémarre la comparaison.

Sur le scénario `node tests/live-world.cjs`, les erreurs moyennes sont exprimées en points de pourcentage sur 472 prévisions par taille.

| Neurones | Sélection par face | Dernier état | NLMS | Médiane |
|---|---:|---:|---:|---:|
| 20 | 0,322 | 0,516 | 0,624 | 0,307 |
| 100 | 0,108 | 0,157 | 0,190 | 0,103 |

La médiane seule reste meilleure sur ces séquences. Le sélecteur apprend aussi l’alternance sur le test synthétique où la médiane échoue. Le laboratoire v2 est distinct. Sur ses 108 transitions réservées à 20 neurones, la moyenne par action apprise sur les données d’entraînement fait mieux que le modèle linéaire, avec 0,107 contre 0,126 point. Le gain de l’état neuronal reste à démontrer sur cette tâche.

Les expériences et les gains appris sont enregistrés séparément dans le navigateur lorsque le stockage est disponible. La préversion a son propre espace. Le mode sommeil attend la réactivation de l’apprentissage avant de traiter les retours en attente. Le prédicteur direct et l’état du réseau WebGPU expérimental restent en mémoire de session.

### Comment le réseau décide

L’automatisme compare deux copies sous le même stimulus, en simulation locale ou en parallèle sur WebGPU. Les deux prévisions ciblent les onze prochains taux du réseau de départ. Quatre fenêtres servent à l’initialisation, puis douze prévisions sont évaluées. Pour une question, le banc utilise les blocs complets de douze pas du passage après deux blocs d’initialisation.

Une hausse exige une erreur moyenne inférieure au réseau actuel, à la persistance et à la médiane, sans régression sur chacune des deux moitiés. Une économie peut tolérer 2 % d’erreur relative supplémentaire. Le silence du réseau de départ et une dérive moyenne relative de plus de 35 % bloquent la décision. Ces seuils sont expérimentaux. La commande ponctuelle **Ajuster N** affiche la comparaison mais peut appliquer un changement sans gain prédictif.

Sur le SNN principal, avant une adaptation ou un apprentissage par retour, les expériences marquées utiles sont rejouées. Une dérive supérieure à deux points sur une face ou la disparition complète d’une activité mémorisée bloque la proposition. Les entrées anciennes sans mesure enregistrée prennent le réseau courant pour référence. Ce contrôle protège une réponse mesurable sur ces exemples, sans garantie de rétention générale. Les réglages manuels d’architecture restent indépendants.

## 4. Mesures à définir et vérifier

Retrouver les équations originales et préciser unités, fenêtres et cas indéfinis pour chaque capacité. Comparer les estimations de criticité à plusieurs régimes de stimulation. Ne calculer un score global qu’après validation des composantes et des coefficients.

## 5. Autoportrait et autonomie

Comparer la reconstruction des traces sur des séquences réservées avec celle du barycentre actuel. Vérifier la stabilité de la représentation après changement de taille du réseau. Comparer prédiction et persistance, puis apprentissage activé et désactivé sur les mêmes entrées.

## 6. Charm

Commencer avec 100 neurones et mesurer latence, mémoire et énergie avec écran et audio actifs avant toute augmentation.
