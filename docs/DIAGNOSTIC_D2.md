# Diagnostic D2 sur le SNN web

Matrice **réelle** de l’orbe : 20×20, 49 liens dirigés, valeurs entières divisées par 1024. La SVD récupère les valeurs singulières. Sur celles supérieures à 10⁻⁵, α_w vaut −2 fois la pente de log σ contre log rang, avec le plancher D2 à 1. On publie aussi la valeur brute et le résultat sur les dix premières valeurs. [Estimateur D2](https://github.com/gatman45/D2-Bayesian-Geometry/blob/fd68c1f7a384bc3a81cf225e337a8f9760899bcf/simulations/measure_alpha_w.py#L14-L44).

Résultat original : **α_w = 2,5000 (17 valeurs)** ou **2,2411** sur les 10 premières ; rayon **0,41166**. Le résultat varie selon la plage de rangs et n’est pas un test de loi de puissance. Ce n’est ni l’exposant de densité de WeightWatcher ni une preuve de criticité.

Le curseur multiplie les poids existants, arrondit et recalcule le rayon des composantes fortement connexes. Cible 1,04 → **ρ(W) = 1,03963**. Une multiplication uniforme ne modifie pas en théorie la pente de rang ; les écarts observés après changement de gain peuvent venir de l’arrondi ou de la coupure numérique.

Le relevé collecte 240 pas après 48 pas de stabilisation, avec le mode et les poids fixes. Activité = fraction de neurones émetteurs par pas ; coïncidence = fraction des paires qui émettent au même pas. m₁ est la pente des comptes de spikes du pas suivant sur le pas courant, avec intercept. Il reste indisponible sur fenêtres peu actives, trop courtes ou constantes. Les avalanches sont des suites de cases actives ; les épisodes qui touchent un bord sont signalés. Ces mesures décrivent un réseau piloté et réfractaire. Le curseur ne classe donc pas automatiquement la simulation en régime sous-critique, critique ou supercritique.

Contrôle à entrée fixe, 240 pas après stabilisation : sur le stimulus de type Raisonnement, la fraction de spikes monte de 4,35 % à 5,10 % entre la matrice d’origine et la cible 1,50. Sur le stimulus de type Incertitude, le même réglage donne 2,92 % dans les deux cas. Il n’existe pas ici de transition critique démontrée.

**Vérification :** tests Node du rendu simulé, SVD, normalisation, capture et export ; script NumPy reproduisant α_w, ρ et m₁ sur le même JSON synthétique. Pas d’essai Safari sur iPhone.
