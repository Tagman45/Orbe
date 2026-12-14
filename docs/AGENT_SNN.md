# Agent sous le contrôle du SNN

## Contrat observable

1. **Observation.** Le décodeur reçoit les spikes de la question rejouée ou une fenêtre des 48 derniers pas réels en simulation directe. Les 20 capacités reçoivent chacune l’activité mesurée de leur population, sans analyse textuelle.
2. **Vote.** De 1 à 6 capacités actives : concentrer, 100 neurones. De 7 à 12 : équilibrer, 200. À partir de 13 : étendre, 300. Sans aucun spike : aucune décision. Les seuils de vote sont une politique explicite de la démo, pas appris ni déduits d’un article.
3. **Précision.** Les capacités sont ordonnées par activité. Le tiers supérieur des capacités actives reçoit FP16, le tiers suivant FP8 ; le reste reçoit INT4. Il s’agit du format numérique émulé pour les poids entrants. Le calcul du potentiel reste Q10 et les poids effectivement utilisés déterminent le rayon affiché.
4. **Exécution.** L’agent local n’a ni outil réseau, ni LLM, ni décision autonome sur le nombre de neurones. Il bloque un vote hors budget (4 ms/pas, trois séquences d’accord avec la référence Q10). Une promotion de précision prédéfinie est essayée une fois ; si elle échoue, l’agent ne change rien. Les poids effectifs, le rayon et l’écart sont affichés, pas déduits du format demandé. Une saisie ou configuration concurrente annule la décision.
5. **Déclenchement.** Bouton manuel par défaut. L’option auto relance la politique lors d’une question représentée ou d’une capture terminée. Une reconfiguration invalide le modèle prédictif précédent.

## Preuves

| Entrée de test sur les poids d’origine | Capacités actives | Vote | Résultat du contrôle des formats |
|---|---:|---|---|
| a | 2 | 100, concentrer | FP16 + FP8 + INT4, 4,68 % de désaccord des événements |
| Pourquoi une étoile brille ? | 19 | 300, étendre | Mix rejeté : 17,26 % même après promotion |
| Comparaison de modèles neuronaux et synapses adaptatives | 20 | 300, étendre | FP16 + FP8 après promotion, 4,96 % |

Test causal de politique : à graphe et texte identiques, changer uniquement la largeur d’activité du signal de test change le vote 100 → 200 → 300. Le rendu simulé vérifie qu’un vote admissible est appliqué et que le mode 100 affiche les trois formats. Ces résultats ne prouvent ni vitesse GPU, ni interprétation sémantique, ni capacité iPhone.
