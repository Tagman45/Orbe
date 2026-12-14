# GENESIS — Intégration des onze faces exactes et de F10
Date : 2026-12-14. Base : 5d387256692655206af0d324bb8463fb894b5df0.
Sauvegarde préalable : https://github.com/Tagman45/Orbe/commit/3161bb971a556485ebc81bf7652447e91cbfb9da.

## Exigences et décisions
- Rapport utilisateur du 14/12 : F10=0 % en direct et 0,72 % après la question étoile ; sélection bloquée en clean. Chiffres rapportés, non mesurés dans cette exécution.
- Option B retenue pour le rendu : groupes F0–F9 inchangés, F10=[19] (C20, déjà hub). Coactivité historique séparée. Les 11 groupes partitionnent les 20 capacités, ne sont pas 11 réseaux dynamiquement indépendants.
- Polyèdre exact à 11 facettes planes, calcul rationnel BigInt du prototype précédemment validé. Formule h=1+0,6 sqrt(taux brut), avec quantification explicite. Calcul mis en cache par fenêtre ; une face n'est jamais supprimée au silence. Géométrie de référence distincte d'une observation nulle. Pas de triangles visuels ni de taux artificiels.
- Faces arrière occultées. Les 11 boutons orientent chacun une face. Toucher et glissement restent distincts. En clean, le tiroir d'inspection reste accessible et se ferme sans sortir du plein écran.
- Stable : moteur historique conservé octet pour octet comme préfixe du premier script, sans dépendance JS externe. Préversion : modules adaptatif et LLM inchangés ; nouvelle variante adaptive-ui-faces.js, ancien module gardé. Clés de mémoire inchangées.
- Compatibilité : widget v1 et prédicteur historique gardent 10 groupes + coactivité. Nouveau widget v2 et API de géométrie donnent les groupes disjoints et la coactivité séparée. Le prédicteur n'est pas réentraîné sur C20. Le LLM facultatif reçoit les nouveaux taux et la coactivité explicitée.

## Contrôles effectués
- 46 assertions groupées en DOM simulé V8 : 14 stable, 16 préversion (refus), 16 préversion (acceptation). Les tests orientent et sélectionnent chacune des 11 faces dans les trois scénarios. Vérifient F10 seul, coactivité seule, silence mesuré, référence sans mesure, répliques brutes/projetées, cache, menus, zoom, question, plein écran, rotation, télémétrie externe, redimensionnement, consolidation et repli LLM sans GPU.
- Syntaxe des scripts validée, anciens identifiants présents, aucune duplication. Ancien moteur exact en préfixe, poids et mémoire non modifiés par l'intégration.
- Recherche géométrique précédente : 4684 essais valides au commit 5d387256..., avec anciens taux historiques et cas synthétiques. Ne pas les présenter comme un banc des nouvelles données F10.
- Test navigateur mis à jour mais pas exécuté ici. CI précédente bloquée à l'installation Chromium. Safari physique et inférence WebGPU réelle toujours à vérifier.
- L'ancien test orbe-ui-smoke.cjs contient des assertions historiques (44 triangles, ancien placement du zoom) déjà obsolètes avant cette intégration. Conservé comme historique ; nouveau test tests/orbe-eleven-faces.cjs couvre le contrat actif.

## Reproduction
`node tests/orbe-eleven-faces.cjs` (DOM simulé, deux versions et deux résultats de consolidation).
`node tests/hendecahedron.cjs` (recherche géométrique, ancien contrat de taux).

## Limites
Les 11 taux ne démontrent ni criticité, ni intelligence ni compréhension. Les aires dépendent aussi des voisins ; les distances de plans codent les taux. Le halo reste décoratif en partie. La visibilité CSS, le toucher physique et les performances Safari sont ouverts. Ne pas confondre preuve géométrique et validation sur appareil.
