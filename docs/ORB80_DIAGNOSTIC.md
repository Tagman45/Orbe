# Orbe web : 80 neurones, précision adaptative et reçu de spikes

Base : [premier diagnostic D2](https://github.com/Tagman45/Orbe/commit/6f8e5f6f6ea3ebd9097dd5e0f215c764eaeae3b0). Le rendu et le chemin Python de la v8 sont distincts.

- **Réseau.** 20 neurones par défaut ou 80 (quatre par capacité). Les 49 liens de base donnent 392 liens micro : chaque lien incident se répartit sur deux chemins par neurone. L’affichage regroupe les populations sur les 11 faces. Le mode 80 exécute le même pas fixe en JavaScript ; WebGPU reste optionnel pour le réseau d’origine à 20.
- **Quantification.** Poids non négatifs sur 2, 4 ou 8 bits, puis reconstruction en Q10. Le potentiel, le seuil et les accumulateurs ne sont pas quantifiés à ces précisions. Auto accepte une précision si le désaccord sur l’union des spikes est ≤10 %, si le taux d’une capacité change de ≤4 points et si le rayon varie de ≤0,03, sur trois sondes déterministes. Ce ne sont pas des garanties sur toute question. Pas de compression mémoire ou de gain de vitesse annoncé.
- **Rayon.** Mesuré sur la matrice effective, après arrondi, quantification et éventuel apprentissage. La cible 1,04 n’est pas assimilée à la criticité.
- **Reçu.** « Silencieux » veut dire zéro spike pendant les 240 pas. Un spike sans effet individuel à +1 est un spike dont on peut retrancher seul la contribution synaptique sans supprimer un déclenchement au pas suivant. Il peut être redondant, participer à l’intégration ou influer plus tard. Le reçu sépare les spikes sans destinataire. Il embarque l’état initial et la stimulation entière Q10, pas les questions ni les notes.
- **Apprentissage.** Coche « Apprendre de mes retours », puis donne un retour sur une question. Une trace de spikes présynaptiques récente, multipliée par les spikes postsynaptiques, attribue du crédit aux connexions existantes. Un retour utile renforce, un retour à revoir réduit. Les facteurs sont bornés et modifiés une seule fois par passage. Les paramètres et la mémoire d’expérience sont conservés séparément dans le navigateur. C’est une règle locale modulée, pas de l’e-prop ni un apprentissage de la signification du texte.
- **Mobile.** En mode normal, un glissement vertical sur le canvas fait défiler la page. La barre d’accès aux réglages reste avant le canvas, qui est moins haut sur petit écran. Le mode « Orbe seul » garde sa manipulation et son bouton de retour.

## Tests

Sur la configuration 80 originale, Auto rejette INT2 (21,05 % des événements de l’union différents), retient INT4 (1,41 %). À cible 1,04, Auto retient INT8 dans le banc contrôlé ; rayon réel 1,04074684. Cela ne valide pas toutes les questions ni tous les appareils.

En rejeu JavaScript–NumPy d’un reçu synthétique de 240 pas × 80 : 1 209 spikes de départ, 431 décisifs à +1, 778 sans effet individuel à +1 et 7 neurones silencieux. Le script détecte le changement d’un seul spike injecté au premier pas. Tests Node : seuil, modes, formes, entraînement borné, remise à zéro, capture et repli. Tests numériques sur CPU ; pas d’essai sur iPhone.
