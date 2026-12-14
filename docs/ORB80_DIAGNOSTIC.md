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

## Vérification de l’interface et du moteur web

Sur le [HTML publié](https://github.com/Tagman45/Orbe/blob/1267af08bbb47b923b6d73500a3fed4108e7a6c3/index.html), Chrome a affiché les 80 neurones, sélectionné INT4 en Auto à poids d’origine, appliqué la cible de rayon et rendu les 11 faces d’une question de test. L’ancre des réglages fonctionne ; le canvas annonce `touch-action: pan-y` et le document défile. Ceci n’est pas un essai Safari sur iPhone.

Le retour utile a modifié 46 liens de base et 388 poids effectifs sur une question synthétique, avec une révision enregistrée localement. Une capture a ensuite été exportée depuis Chrome et rejouée avec NumPy : sur 240 pas, 64 neurones silencieux, 624 événements de départ et aucun événement individuellement décisif à +1 ; ρ(W)=1,03976 et m₁=−0,214. Ce constat est limité à ce mode, ces poids et cette fenêtre. Un stimulus synthétique contrôlé du test déclenche bien des effets causaux dans le même moteur : 431 événements décisifs sur 1 209. Il faut donc distinguer un parcours peu recrutant d’une panne du calcul.

## Ce qui manque avant un world model

- **Mesure reproductible par mode.** Ajouter une sonde qui stimule successivement chacune des 20 capacités à entrée égale, puis coupe l’entrée. Comparer couverture, propagation et extinction sur des captures indépendantes. Ne pas supprimer un neurone sur un seul relevé.
- **Prédiction vérifiable.** Le web n’a pas de backend de calcul distant : le SNN tourne en JavaScript/WebGPU. Le script Python rejoue les traces ; il n’infère rien pour le navigateur. Les expériences gardent un retour, pas encore des transitions dotées d’une cible.
- **Premier modèle prédictif utile.** Enregistrer localement `état des 11 faces → action → état suivant` dans le banc de stimulation. Prédire les activités par face à 1 et 4 pas, sur des séquences entières tenues à l’écart. Comparer à « conserver le dernier état » et à « action ignorée ». Montrer un écart prédit/observé uniquement si la prédiction bat ces références. Cela modéliserait les conséquences des commandes dans le simulateur, pas le monde réel ni le sens des questions.

Dans Dreamer, le modèle prédit les conséquences d’actions possibles et sert à la décision. Ce rapport en reprend le critère minimal de prédiction conditionnée par l’action, pas l’architecture complète. [Hafner et al. (2025/04), figure 1 et section World model learning](https://www.nature.com/articles/s41586-025-08744-2).
