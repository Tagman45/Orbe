# GENESIS — Réagencement mobile du 14 décembre 2026

Demande : donner la priorité à l’Orbe, car les contrôles occupent plus de place que le rendu sur iPhone.
Base : 14b7bbf2a2a28c60fb9b5574695ad39f681a6339. Préserve les HTML d'origine, tous les identifiants existants, les scripts SNN initiaux octet pour octet, les trois modules adaptatifs et les clés de stockage.

## Changements
- Stable et préversion : hauteur mobile calculée par clamp(280px, 100svh moins 196px et les zones de sécurité, 740px), rayon projeté mobile 0,42 fois la plus petite dimension à zoom 100 %. Valeurs CSS, pas mesures Safari.
- En-tête compact, champ de conversation et signal condensé. Trois boutons rapides. Zoom et réglages dans un tiroir inférieur fermé au départ. Un panneau actif. Fermeture, plein écran et retour.
- Toucher du noyau ou des grands nœuds : inspecteur ; glissement : rotation. Inspecteur rafraîchi seulement lorsqu'il est affiché.
- Préversion : accès au cycle et LLM conservé ; le badge de cycle ouvre le panneau dédié.
- Archives : versions/orbe-20261214-before-compact.html et versions/genesis-adaptive-20261214/before-compact.html. Le second réutilise les modules et le stockage de la préversion.

## Preuves
Fichiers candidats relus depuis Git : stable 13b686ade80ed9a02cd7b66232877b20372b52bb, préversion 6481d87cc862214c3961c243aa238ebcb7a1aeaa.
10/10 assertions dans le DOM simulé pour stable, 11/11 pour préversion : fermeture initiale, activité SNN, zoom, panneau unique, navigation complète, fermeture, activité, toucher simulé, plein écran, question/rejeu, et badge cycle pour préversion.
Scripts JS analysés sans erreur, aucun identifiant supprimé ni dupliqué. Script du moteur SNN inchangé dans chaque HTML.
Test Chromium adapté aux nouveaux accès. Non exécuté ici. Safari physique et rendu visuel réel restent à contrôler. La CI antérieure a échoué avant l'exécution du test métier, pendant l'installation de Chromium et de ses dépendances.
Verdict : à réviser pour l'acceptation visuelle iPhone ; intégration simulée fonctionnelle.
