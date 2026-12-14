# Correction du rendu GENESIS Orbe — 2026-12-14

Base : c4509ee1922b64624024ac9d1038832d4fe6c14e. Sauvegarde de référence lue sans modification : backup/before-transparent-equal-shell-20261214 (3eb94c81bac885facfbc3e8df937a42be42fca7c).

## Exigences
- Restaurer le halo, les gros points dynamiques et les scintillements de la vue historique.
- Rendre le noyau déformable transparent, sans le remplacer par une coque fixe.
- Conserver la coque fixe à onze aires égales et son graphe mesuré en vue facultative.
- Ne modifier aucun historique, sauvegarde, stockage de mémoire, poids, SNN, contrat de lecture, ni laboratoire.
- Synchroniser les deux HTML actifs avec leurs sources ; vérifier les deux modes.

## Cause et correction
La branche equal termine draw avant le halo historique. Elle était devenue le choix par défaut.
Le choix initial est maintenant deform. Le bloc du halo historique et le bloc de la vue fixe restent identiques octet pour octet aux sources de la base. Le remplissage opaque du noyau déformable est remplacé par un remplissage réglable (0–30 %, 10 % par défaut) ; les contours restent visibles. Les faces arrière sont discrètes. Le sélecteur de priorité aux capacités fonctionne dans les deux vues. Les couleurs, les signaux et la géométrie mesurée ne changent pas.

Les modifications de sources ont été répercutées par substitution exacte dans les deux HTML générés. Les tests DOM contrôlent désormais les appels Canvas (nombre de points, alpha des polygones, zéro opacité) et la déformation par C20. Le test navigateur vérifie la vue initiale et conserve les contrôles de la coque fixe. Le CI peut tourner sur pull request.

## Limites / validation
Contrôle de substitution et invariance des deux blocs effectué avant publication. Le conteneur ne résout pas github.com ; compilation complète et tests runtime locaux non exécutés. CI et examen visuel Safari physique restent nécessaires. Le rapport scientifique antérieur reste historique et inchangé. Aucun déploiement sur main ni écrasement de mémoire n'est inclus dans ce candidat.
