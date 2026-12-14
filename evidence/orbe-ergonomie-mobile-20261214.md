# Ajustement de la vue mobile Orbe

Base conservée avant modification : `20243d74de3298369475a533b6a4531a4ab727e2`, branche distante `backup/orbe-avant-ergonomie-iphone-20261214`.

Scène centrée pleine largeur sur petit écran, compteur compact superposé, noyau plus visible grâce à des halos moins forts. Zoom sur une ligne, avec une seule valeur courante et un bouton ↺ de remise à zéro. La question précède l'activité ou le résultat mesuré. Les quatre menus restent accessibles.

Contrôles Node passés : orbe-ui-smoke.cjs (ordre des contrôles, une valeur de zoom, retour au direct, zoom, prédiction et mesure), orbe-self-expression.mjs (réaction et profil compact) et orbe-drive.mjs (20 à 5 120 neurones). Aucun changement du calcul du réseau, des poids ou de la politique de l'agent. Le test structurel mobile ne vaut pas validation sur iPhone physique.
