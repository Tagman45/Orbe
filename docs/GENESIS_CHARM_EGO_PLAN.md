# GENESIS Charm — plan EGO, 2026-12-14

Base web préservée : 20243d74de3298369475a533b6a4531a4ab727e2.
Backup : backup/orbe-20261214-20243d74 (référence distante vérifiée).
Développement isolé : genesis-charm-esp32.

## Périmètre et critères
EGO est ici le nom de travail du contrôleur d'adaptation cerveau-corps, pas une capacité cognitive démontrée.
Cible initiale : ESP32-S3, deux LX7, jusqu'à 240 MHz, 8 Mio PSRAM sur la carte envisagée. Détecter le matériel réellement présent au démarrage.
100 neurones, 20 populations logiques de 5 (conserver la correspondance Orbe), 11 zones visuelles. Topologie de référence Orbe creuse : 49 liens de base, environ 490 liens dirigés si expansion identique à 5 répliques ; compter réellement au chargement. Ne pas imposer 800 synapses arbitraires. Pas fixe 24 Hz, Q10, référence JS.
Pas de modification du site ni de déploiement matériel dans cette étape.

## Architecture
- Acquisition : ESP-IDF/Muse, événements audio, tactile, IMU, batterie, état réseau ; seulement signaux effectivement disponibles. Ne pas simuler une télémétrie LLM réelle.
- Moteur : états ALIF Q10 double tampon, CSR, arithmétique bornée, horloge monotone. Préserver exactement les règles de référence avant optimisation.
- EGO : inventaire CPU, fréquence, RAM interne libre et plus grand bloc, PSRAM, latence p90/p99, échéances audio, température si mesurable, batterie si disponible. Mesurer séparément calcul et dessin.
- Ordonnancement : laisser les tâches audio/radio du SDK prioritaires ; tester moteur sur cœur 1 et libre affinité. Rendu indépendant, file bornée dernière image. Pas d'accès concurrent non protégé aux états. Coprocesseur ULP seulement pour veille compatible, hors chemin critique.
- Mémoire : état actif en RAM interne, réserve en PSRAM si disponible ; buffers DMA conformes aux contraintes du pilote. Journal NVS versionné, CRC, sauvegarde limitée en fréquence, retour à la dernière version valide.
- Expression : 11 zones, 24 sommets, 44 triangles ; particules décoratives liées à l'activité. Adapter le débit d'images et les halos avant de modifier le SNN. Pas de WebGPU.
- Apprentissage : d'abord parité sans plasticité ; ensuite règle STDP bornée avec signe Dale, normalisation et retour arrière. SOSC/OSI seulement après récupération de leurs définitions et tests ; rayon spectral seul ne prouve pas la stabilité. Contrôle léger des taux de spikes et saturation distinct des métriques scientifiques.
- UltraLIF et Multi-SNN : comparer à la référence, pas annoncer de gain sans mesure. Les populations temporaires s'activent par blocs ; conserver les poids et états selon politique de veille documentée.

## Boucle EGO proposée
Démarrer à 100. Observer sur fenêtres de 10 s. Budget initial proposé : p99 du SNN <= 4 ms par pas de 41,67 ms, aucun retard audio attribuable au moteur, marge mémoire définie après profilage SDK. Trois fenêtres saines avant essai d'augmentation ; une violation critique entraîne réduction immédiate du rendu ou retour au dernier profil stable. Hystérésis et délai minimal de 30 s entre augmentations. Valeurs à calibrer, non mesurées.
Profils candidats : 100, 200, 300, 640, 1280, 2560, 5120 ; aucune garantie du maximum. Tester les paliers, conserver 100 comme repli et pouvoir suspendre le moteur si nécessaire. Ne pas modifier le pas biologique sans recalibrer les constantes temporelles. Si matériel sans PSRAM, désactiver les profils incompatibles.
Ne pas confondre nombre de cœurs avec nombre de neurones.

## Exécution et preuves attendues
S1 backup : vérifié par référence distante, SHA identique.
S2 plan : présent ici, à relire après publication.
S3 port C : vecteurs JS/C identiques sur 20 et 100 neurones, 240 pas, cas silence, saturation, entrée invalide ; sanitizers sur hôte.
S4 ESP-IDF : compilation cible, mesure cycle/heap, test audio+Wi-Fi+écran, rapport JSON avec versions, carte, fréquence, température et courant mesuré si instrument disponible.
S5 adaptation : injections de charge et mémoire faible ; vérifier absence d'oscillation et retour au profil stable, conservation des acquis.
S6 plasticité et SOSC : ablation sans/après, plusieurs graines, maintien des signes et comparaison des performances. Ne pas importer une constante universelle réfutée.
S7 rendu : comparaison des 11 zones et test physique, p95/p99 image, consommation et autonomie.
S8 publication : diff limité à branche dédiée, tests et preuves, relecture distante ; archive MemLLM privée séparée si accès confirmé.

## État
Plan uniquement. Aucun port compilé ni test matériel, aucune nouveauté scientifique démontrée. La branche main et le backup ne doivent pas être modifiés. Les seuils, l'affinité et les profils proposés sont des décisions provisoires.
