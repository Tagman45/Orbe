# GENESIS — contrôle Safari iOS sur appareil (fiche à remplir)
Statut : NON EXÉCUTÉ. Aucune mesure appareil dans cette session.
URL stable : https://tagman45.github.io/Orbe/
Préversion : https://tagman45.github.io/Orbe/versions/genesis-adaptive-20261214/
Renseigner date, SHA déployé, modèle d'appareil, version iOS/Safari, batterie, état thermique mesuré si accessible, réseau et orientation. Ne pas extrapoler depuis WebKit Linux.

| Test | Critère | Résultat |
|---|---|---|
| Chargement stable et préversion | aucune erreur console, vue portrait sans débordement | non testé |
| Orbe seul | scène dominante, sortie visible, sélection tactile des faces | non testé |
| F0–F10 | 11 orientations, taux et dénominateurs corrects | non testé |
| Rejeu et zoom | mêmes taux et contour après zoom, pas de modification des spikes | non testé |
| Tiroir | quatre espaces, focus et retour, import lecture seule | non testé |
| Sommeil | acceptation/refus, sauvegarde, suspension signalée | non testé |
| WebGPU | parité et fallback ; pas de crash au chargement/déchargement | non testé |
| LLM | consentement, modèle exact, 3 froids/3 chauds, premier texte et tokens mesurés | non testé |
| Concurrence | SNN seul vs SNN + LLM : FPS p95, ticks, erreurs et reprise | non testé |
| Mémoire/thermique | instrumentation appareil ou mention indisponible | non testé |

Un test non exécuté ne vaut pas PASS. Joindre journaux et mesures brutes. Vérifier à nouveau les clés de mémoire sans effacer les données utilisateur.
