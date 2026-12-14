# Orbe : de 20 à 5 120 neurones

Les 20 capacités et les 11 faces restent. De 160 à 5 120 neurones, les populations sont répliquées avec un routage réparti sur deux liens par réplique. Le noyau et les particules montrent les agrégats des populations. Le pas CPU utilise les lignes creuses (CSR) : à 5 120 neurones, 25 088 liens actifs au lieu de 26 214 400 cases dans une matrice pleine. Les modes 20 et 80 restent compatibles avec les anciens reçus.

**Max mesuré** essaie 20, 80, 160, 320, 640, 1 280, 2 560, 5 120. Il échauffe chaque taille puis chronomètre neuf blocs de douze pas CPU et leur projection vers les 20 zones. La plus grande taille dont le 90e percentile des moyennes de bloc est ≤4 ms est retenue. Le rendu, le taux d’images et la température ne sont pas inclus ; la taille est donc un choix de départ, pas une garantie. Les stimuli d’essai sont fixes et le mode de précision choisi reste distinct.

Pour les grandes matrices, le code vérifie que chaque neurone d’une population reçoit la même somme de poids depuis chaque population source. Cette propriété permet de calculer le rayon de la matrice non négative via son quotient effectif à 20×20 : une multiplication par W préserve les vecteurs constants par population, donc les sommes de lignes de W^k sont celles du quotient. En cas d’échec de la vérification, pas de rayon affirmé. On ne présente pas la SVD du quotient comme celle de la matrice entière.

Le reçu CSR conserve les poids Q10, les spikes et le rejeu hors ligne. La capture passe à 120 pas au plafond de 5 120 entrées pour limiter le fichier. Les questions reposent toujours sur le vrai calcul du réseau ; au-delà de 80, elles conservent seulement les agrégats visuels des trajectoires pour éviter d’accumuler les états complets.

**Tests Node/NumPy** : état identique pendant 36 pas entre CSR et matrice pleine à 160, même rayon, rejet d’estimation α_w non calculée, pas de simulation à 5 120, export CSR et rejeu bit à bit des spikes à 160. Pas de mesure de performance sur un iPhone.
