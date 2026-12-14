# GENESIS — Orbe neuronal

**Un laboratoire interactif de réseaux neuronaux à impulsions (SNN), exécuté dans le navigateur.**

<p align="center">
  <img src="assets/orbe-concept.webp" alt="Illustration conceptuelle de l’Orbe GENESIS" width="300">
  <img src="assets/orbe-iphone-capture.webp" alt="Capture réelle recadrée de l’Orbe sur iPhone, réseau de 20 neurones" width="360">
</p>

*À gauche : illustration conceptuelle générée par IA. À droite : capture réelle de la version stable sur iPhone, recadrée ; elle ne constitue pas un test de la préversion.*

**[Ouvrir la version stable](https://tagman45.github.io/Orbe/)** · **[Essayer la préversion adaptative](https://tagman45.github.io/Orbe/versions/genesis-adaptive-20261214/)** · [Rapport technique et résultats](reports/ORBE_ADAPTIVE_PILOT_2026-12-14.md)

## Coque transparente à onze aires égales

La coque convexe possède 18 sommets, 27 arêtes et 11 faces. Trois faces se rejoignent à chaque sommet. En vue fixe, les onze aires réelles valent chacune environ 0,778905255 unité² pour un rayon maximal de 1. La perspective change leur aire apparente. En vue dynamique, les taux mesurés déplacent les plans dans des limites qui évitent les pointes excessives. Le halo et les particules entourent le noyau transparent. L’opacité du remplissage est réglable de 0 à 30 % avec une valeur initiale de 10 %.

Clique ou touche une face pour l’orienter et ouvrir [sa fiche](evidence/orbe-face-details-390.png). Elle donne son rôle historique, l’effectif, les impulsions et le taux de décharge. En direct, elle affiche aussi la prévision du World Model et sa dernière erreur. Les boutons F0 à F10 donnent accès aux faces arrière.

Dans la vue fixe : 20 capacités disposées selon une convention géométrique, éclairées par leurs spikes et traces observés. Au-delà de 20 neurones, les nœuds et arêtes sont agrégés par capacité. Les liens lisent les poids effectifs, pas les transmissions individuelles. La trajectoire représente le barycentre pondéré par les traces ; elle ne prétend pas être une anatomie, une projection apprise ou une preuve de cognition. Sans trace, aucune position n'est inventée. La source externe n'est pas assimilée à une mesure SNN.

Les taux bruts, F10=C20, la coactivité séparée et les API historiques restent inchangés. `readOrbeVisualShell()` décrit la coque affichée ; `readOrbeInternalSnapshot()` expose l'état intérieur local et le graphe. Le sélecteur permet aussi de toucher les capacités à travers la coque.

[Géométrie et mesures actuelles](docs/PLAN_GENESIS.md) · [Rapport sur la coque antérieure](reports/ORBE_EQUAL_TRANSPARENT_SHELL_2026-12-14.md). Les captures d'introduction montrent des versions antérieures.

## Recherche v3 (isolée, non activée)

[Audit croisé, preuves et plan v3](reports/ORBE_PLAN_V3_NON_REGRESSION_2026-12-14.md) · [Banc de reconstruction](reports/ORBE_V3_BENCH_2026-12-14.json) · [Checklist Safari physique](reports/ORBE_SAFARI_DEVICE_CHECKLIST_2026-12-14.md).

La version v2 conserve ses onze groupes et ses taux bruts. La recherche v3 teste des scores distribués et une position dans un hendécaèdre fixe. Les scores ne sont pas des taux neuronaux. La projection 3D reste trop centrale et perd de l'information ; elle n'est pas activée. Aucun gain cognitif n'est revendiqué.

## Architecture

![Chaîne modulaire](assets/genesis-modular.svg)

Les sources sont séparées par domaine dans `src/`. Les fichiers JSON de `config/` centralisent les groupes, hubs, couleurs, modes, topologie, coefficients et tailles prises en charge. La validation v1 limite volontairement le contrat à vingt capacités et onze faces. Les deux HTML restent générés localement, sans bundler ni dépendance npm pour la compilation.

```bash
node scripts/build-orbe.cjs
node scripts/build-orbe.cjs --check
node tests/config-contract.cjs
node tests/world-v2-and-io.cjs
```

Dans le tiroir : Observer, Configurer, Expérimenter, Exporter. Le canvas est accessible au clavier. L'export JSON concerne les observations, pas les souvenirs ; l'import est en lecture seule et ne pilote pas le réseau.


![Architecture GENESIS : SNN, interface, mémoire, contrôle adaptatif et LLM facultatif](assets/genesis-architecture.svg)

[Source SVG modifiable](assets/genesis-architecture.svg). Schéma du pilote publié le 14 décembre 2026 ; les flèches représentent des flux logiques, pas des performances mesurées.

Le moteur SNN reste autonome. Il traite des entrées numériques, produit des impulsions et expose son état. L’interface transforme cet état en onze zones visibles. La préversion ajoute un contrôleur expérimental et un LLM local facultatif, sans confondre les deux réseaux.

| Fonction | Stable | Préversion adaptative |
|---|---|---|
| SNN ALIF Q10, 20 à 5 120 neurones | Oui | Oui |
| 11 faces planes, 11 groupes, zoom et inspecteur | Oui | Oui, avec inspection tactile et scène mobile agrandie |
| Mémoire locale et retours utilisateur | Oui | Oui, avec file de rejeu isolée |
| Motivation algorithmique, bursts, gain adaptatif | Non | Expérimental, à activer |
| Cycle veille–sommeil | Non | Expérimental, à activer |
| LLM WebGPU | Télémétrie externe seulement | Worker WebLLM facultatif ; inférence non validée |
| Rendu | Canvas 2D avec projection de volume | Identique ; pas de moteur WebGL natif |

## Onze faces géométriques, onze groupes neuronaux

Le noyau est un polyèdre convexe fermé formé par onze demi-espaces. Chaque face est un polygone plan et conserve son identifiant F0–F10, même au silence.

F0–F9 gardent leurs groupes. F10 lit maintenant C20 (indice 19), auparavant absent de ces groupes. Les onze groupes couvrent les 20 capacités sans chevauchement. Chaque taux utilise les spikes mesurés, rapportés au nombre de pas et de neurones concernés. Une valeur nulle ne fait pas disparaître la face. La coactivité des hubs est affichée séparément.

Dans l'inspecteur, sélectionne F0–F10 pour orienter le polyèdre. En plein écran, un toucher ouvre le même inspecteur compact sans quitter le mode « Orbe seul ». La vue transparente dessine aussi les faces arrière avec une opacité réduite ; la sélection privilégie les faces avant. Le halo historique est actif par défaut en mode déformable. Ses particules illustratives ne sont pas des neurones supplémentaires.

Compatibilité : le laboratoire propose v2 (onze groupes, C20) et v1 (dix groupes et coactivité). Le widget historique (schéma 1) garde son contrat. Le changement de contrat invalide le modèle ajusté. Le widget schéma 2, `readOrbeFaceSnapshot()` et `readOrbeGeometrySnapshot()` exposent les nouvelles mesures et les polygones. Aucun changement de poids ou de moteur SNN.

[Rapport d'intégration et tests](reports/ORBE_11_FACES_INTEGRATION_2026-12-14.md) · [Sauvegarde avant modification](versions/before-hendecahedron-20261214/)

## Interface mobile : priorité à l’Orbe

Les deux versions affichent une scène agrandie. Les boutons **Activité**, **Fonctions** et **Plein écran** restent sous la conversation. Le zoom, les réglages du réseau et l’inspecteur partagent un tiroir fermé au démarrage ; un seul panneau est visible à la fois. Un toucher du noyau ou d’un grand nœud ouvre son inspecteur. Les gestes de rotation restent distincts des touchers.

La hauteur mobile du canvas est calculée selon la fenêtre visible (unités svh, avec marges de sécurité). Le SNN et les poids restent inchangés. [Ancienne interface stable](versions/orbe-20261214-before-compact.html) · [Ancienne préversion](versions/genesis-adaptive-20261214/before-compact.html).

## Essayer la préversion

1. Ouvre la [préversion](https://tagman45.github.io/Orbe/versions/genesis-adaptive-20261214/) dans un navigateur moderne.
2. Saisis une question. Observe les impulsions et les zones actives. Touche une zone pour ouvrir son inspecteur.
3. Dans **Cycle / bursts**, active le contrôle adaptatif. Choisis l’heure locale, le cycle accéléré de 220 secondes ou une phase manuelle.
4. Dans **Mémoire**, active l’apprentissage par retours. Enregistre une expérience utile, puis reviens au direct et sélectionne le sommeil profond.
5. Pour essayer le langage local, ouvre **LLM local** et choisis **Charger le modèle**. Le téléchargement est volontaire ; utilise **Répondre à la question** après le chargement.

Le stockage de la préversion utilise un préfixe distinct. Il ne modifie pas les expériences ni les poids de la version stable.

## Cycle adaptatif et apprentissage

![Cycle expérimental : éveil, sommeil léger, profond, REM et réveil](assets/genesis-cycle.svg)

[Source SVG modifiable](assets/genesis-cycle.svg).

La motivation est une valeur algorithmique dérivée de l’erreur et du progrès de prédiction. Elle ne représente pas une émotion. Le contrôleur distingue les pics collectifs observés des stimulations motivées programmées.

Pendant le sommeil profond, une trace approuvée peut être rejouée. Un candidat synaptique doit améliorer la MAE de rejeu et respecter les garde-fous sur les traces conservées, le rayon spectral et l’activité. Si le test échoue, les poids restent inchangés.

Le pilote consolide les poids uniquement avec 20 neurones, Q10 et le rayon d’origine. Le sommeil paradoxal alterne des traces acceptées ; le réveil réduit les entrées. Aucun apprentissage n’est effectué lorsque Safari suspend la page.

## Mesures et validation

| Contrôle | Résultat et périmètre |
|---|---|
| Intégration JavaScript, DOM simulé | 11/11 assertions pour chacun des deux scénarios, acceptation et refus |
| Consolidation acceptée | MAE 0,109375 → 0,103646 sur une trace ; révision 1 |
| Consolidation refusée | Révision 0, poids inchangés |
| Essai sur 15 nouvelles traces | 1 améliorée, 7 inchangées, 7 dégradées avant filtrage |
| Banc déterministe, 2 400 pas | Activité moyenne 6,4604 % → 7,6979 % ; pic 40 % inchangé |
| Bursts et motivation sur ce banc | 96 franchissements observés et 96 stimulations programmées par configuration |
| WebLLM | Syntaxe et repli sans GPU contrôlés ; aucune génération réelle validée |
| CI navigateurs | Base aeac24a : Chromium et WebKit réussis. Base 3eb94c8 : contrats et Chromium réussis, WebKit bloqué avant test par HTTP 403. [Journaux](https://github.com/Tagman45/Orbe/actions/runs/49279829587) |
| GitHub Pages | Déploiement du pilote confirmé |

Les configurations 20, 80 et 320 du banc utilisent des répliques identiques. Elles ne constituent pas trois preuves indépendantes. La criticité, la réduction de l’oubli catastrophique et une amélioration cognitive ne sont pas démontrées.

Sources : [rapport du pilote](reports/ORBE_ADAPTIVE_PILOT_2026-12-14.md), [test JavaScript de référence](https://github.com/Tagman45/Orbe/blob/795debc31f3be1faa3eb4940b4a591781e9d1bfe/tests/adaptive-integration.cjs), [CI navigateur](https://github.com/Tagman45/Orbe/actions/runs/49250998143), [déploiement](https://github.com/Tagman45/Orbe/actions/runs/49250530432).

## Code source

| Fichier | Rôle |
|---|---|
| [index.html](index.html) | Version stable autonome : SNN, rendu et diagnostics |
| [Préversion HTML](versions/genesis-adaptive-20261214/index.html) | Interface adaptative et hooks SNN |
| [adaptive-runtime.js](versions/genesis-adaptive-20261214/adaptive-runtime.js) | Contrôleur, motivation, bursts, phases, file persistante |
| [adaptive-ui-faces.js](versions/genesis-adaptive-20261214/adaptive-ui-faces.js) | Intégration adaptative et lecture F10=C20 pour le LLM |
| [llm-worker.js](versions/genesis-adaptive-20261214/llm-worker.js) | WebLLM 0.2.89, Qwen2.5 0,5B Q4F16, contexte 512, sortie maximale 64 tokens |
| [snn_brain_v8.py](snn_brain_v8.py) | Expérience Python/PyTorch distincte du navigateur |
| [Tests navigateur](tests/genesis-preview-browser.cjs) | Scénarios Chromium avec repli CPU |
| [Rapports](reports/) et [documentation](docs/) | Méthodes, limites et résultats |

Pour lancer les deux scénarios simulés, récupère la branche [genesis-adaptive-20261214](https://github.com/Tagman45/Orbe/tree/genesis-adaptive-20261214) ou le commit de référence indiqué ci-dessus :

```bash
node tests/adaptive-integration.cjs
GENESIS_ACCEPTED=1 node tests/adaptive-integration.cjs
```

La CI exécute les contrats, Chromium et WebKit sur Ubuntu 24.04. Aucun test sur iPhone physique n'est revendiqué.

## Fondements et références

Ces publications inspirent les expériences. Elles ne valident pas automatiquement l’implémentation GENESIS.

| Sujet | Source |
|---|---|
| Plasticité modulée par une récompense différée | [Izhikevich, 2007](https://doi.org/10.1093/cercor/bhl152) |
| Apprentissage coordonné par les bursts | [Payeur et al., 2021](https://www.nature.com/articles/s41593-021-00857-x) |
| Apprentissage récurrent, e-prop | [Bellec et al., 2020](https://doi.org/10.1038/s41467-020-17236-y) |
| Dynamique neuronale, estimation multi-échelle | [Wilting et Priesemann, 2018](https://arxiv.org/abs/1608.07035) |
| Sommeil et apprentissage dans les SNN | [Golden et al., 2022](https://doi.org/10.1371/journal.pcbi.1010628) |
| Consolidation et oubli | [Tadros et al., 2022](https://doi.org/10.1038/s41467-022-34938-7) |
| Inférence locale navigateur | [WebLLM](https://github.com/mlc-ai/web-llm) · [article WebLLM](https://arxiv.org/abs/2412.15803) |
| Alternatives à explorer | [wllama](https://github.com/ngxson/wllama) · [Transformers.js](https://github.com/huggingface/transformers.js) |

**Limites actuelles :** pas de validation matérielle Safari de la préversion ; pas de débit LLM mesuré ; pas de preuve de criticité auto-organisée. Le SNN fonctionne à 24 pas/s, pas à l’échelle des bursts biologiques rapides. Le LLM est séparé du SNN et ne modifie pas directement ses poids. Le code du worker charge WebLLM et les poids depuis des services distants ; la confidentialité réseau en situation réelle reste à vérifier.

<details>
<summary>Documentation historique (avant la géométrie exacte)</summary>

Les passages ci-dessous décrivent l'ancienne lecture à dix groupes et coactivité. Les sections actuelles ci-dessus prévalent pour la nouvelle interface.

**[Ouvrir l’orbe dans Safari ou dans un autre navigateur](https://tagman45.github.io/Orbe/)**

GENESIS rend visible l’activité d’un petit réseau de 20 neurones à impulsions. Les modes injectent de l’activité dans des groupes différents. Les impulsions traversent ensuite les liens : le dessin montre le résultat de cette simulation locale.

## Ce que montre l’orbe

| À l’écran | Ce que ça représente |
| --- | --- |
| Les 20 gros nœuds | Les neurones du réseau. Leur couleur repère leur zone ; leur luminosité traduit l’activité. |
| Les points à la surface | Des particules de dessin qui suivent l’activité de leur zone. Ce ne sont pas 420 neurones supplémentaires. |
| Les points qui glissent sur les liens | Une représentation de la propagation. En simulation locale, leur départ suit une impulsion du nœud source. |
| Le noyau qui change de couleur | Sa couleur suit le plus actif des cinq nœuds centraux suivis par l’orbe. |
| Le noyau à 11 faces | Les impulsions du SNN déforment le contour quand une question est saisie. Sans question, le noyau suit les modes de démonstration. |

## Principe du réseau

À chaque pas, un neurone additionne le signal du mode et les impulsions reçues de ses voisins. Son potentiel baisse naturellement avec le temps. S’il dépasse ou atteint son seuil, il émet une impulsion, se remet à zéro, et son seuil monte temporairement. Le neurone doit alors accumuler davantage d’activité pour émettre de nouveau. La simulation utilise un pas fixe de 1/24 s ; Canvas dessine indépendamment.

Utilise **Repos**, **Écoute**, **Analyse**, **Raisonnement**, **Génération**, **Mémoire**, **Incertitude** ou **Outils** pour changer les entrées du réseau. Le curseur change l’intensité du dessin, pas la taille du réseau. Tu peux faire tourner l’orbe au doigt. Pour revenir, touche **Afficher les contrôles**.

## La question fait travailler le SNN

Tape une question puis touche **Représenter**. L’orbe encode dans l’ordre les groupes de trois caractères en entrées électriques simulées. Les 20 neurones traitent ces entrées, et leurs impulsions dessinent le contour. Aucune règle du type « pourquoi = tel dessin » ne choisit la forme.

Les faces F0 à F9 regroupent les neurones selon les familles de couleurs GENESIS. Dans le contrat historique v1 uniquement, le dernier signal (coact_hubs, ancien emplacement numérique 10) compte les impulsions rapprochées de deux hubs distincts. Il ne désigne pas la face F10 du contrat v2. Les particules rejouent les impulsions qui ont produit le contour. La question seule fixe le contour ; les expériences restent un halo séparé.

À entrée identique, la géométrie est reproductible. Retirer les connexions récurrentes change les impulsions et les faces dans les contrôles du [rapport](docs/GENESIS_11_FACES_SNN.md). Le réseau n’est pas entraîné à comprendre ou répondre aux questions.

## Mémoire d’expérience

Une fois la question représentée, ouvre **Mémoire d’expérience**. Inscris éventuellement ce qui t’a aidé, puis choisis **Ça m’a aidé** ou **À revoir**. Une nouvelle question peut retrouver des expériences par mots communs. Un halo vert d’eau signale un souvenir utile ; un halo orange, une expérience à revoir. Le halo ne change pas la forme.

Rien n’est enregistré sans ton choix. Jusqu’à 40 expériences restent dans le navigateur, sans synchronisation ni envoi. **Effacer les expériences** vide cette mémoire après confirmation.

## Simulation, télémétrie et calcul

- Par défaut, les boutons simulent des états. Aucun LLM n’est connecté, et l’orbe ne mesure ni pensée, ni conscience, ni mémoire réelle.
- Une intégration peut fournir ses mesures à `window.updateLLMState({...})` : mode, activité des 20 nœuds, énergie, synchronie, incertitude et débit de tokens. Les champs absents restent simulés.
- **SNN local · WebGPU** concerne le mode de simulation sans question, si l’autotest numérique accepte le GPU. L’analyse d’une question est calculée en JavaScript avec le même pas neuronal. Canvas dessine le résultat dans les deux cas.

La démo web est autonome dans [index.html](index.html). [SNN Brain v8](snn_brain_v8.py) est une expérience PyTorch séparée : le navigateur ne l’exécute pas.

[Notes sur le SNN web](docs/SNN_ADAPTATIF.md) · [Correction et vérification de la v8 Python](docs/ALIF_V8.md) · [Apprentissage e-prop Python (ALIF)](docs/EPROP_V8.md)

## Diagnostic D2 sur l’orbe web

Ouvre **Poids et spikes**. Le badge α_w utilise une SVD de la matrice réelle, pas un chiffre importé. Le curseur règle le rayon spectral ρ(W) : touche **Appliquer**, puis **Capturer 240 pas** sans question ni télémétrie externe. L’export JSON contient la matrice, les spikes et les mesures, sans aucune question ni note personnelle.

Le script `python tools/orbe_d2_report.py orbe-d2-trace.json` (NumPy) recalcule les mesures hors ligne. [Méthode et contrôles](docs/DIAGNOSTIC_D2.md).

### Jusqu’à 5 120 neurones, précision et apprentissage

Dans **Poids et spikes**, choisis de **20 à 5 120 neurones**, puis applique. **Max mesuré** essaie les tailles et retient la plus grande sous 4 ms/pas pour le calcul CPU et la projection, sans compter le dessin. Le nombre de répliques varie pour chacune des 20 capacités. Le mode **Auto** essaie les poids compactés INT2, INT4 et INT8 sur trois sondes locales et revient à Q10 si le désaccord est trop grand. Le calcul du SNN principal reste en Q10.

Le relevé montre les neurones silencieux et les spikes sans effet décisif au pas suivant. Le JSON contient aussi les entrées de rejeu afin que le script hors ligne puisse reproduire les événements.

Dans **Mémoire d’expérience**, coche **Apprendre de mes retours** pour que les boutons modifient les liens qui ont participé à l’activité. Les poids appris restent locaux et peuvent être réinitialisés indépendamment des souvenirs. La question et la révision des poids déterminent le contour ; le halo de mémoire n’entre pas dans le calcul.

## Modèle prédictif local

Dans **Modèle prédictif · laboratoire**, touche **Entraîner le prédicteur**. Choisis ensuite une action, lance **Prédire**, puis **Observer le SNN**. Les barres et le texte distinguent ce que le modèle attendait de ce que le SNN a réellement produit. Ce banc répond sur ses 11 faces à une demi-seconde simulé, pas sur le sens des questions. Il n’appelle aucun LLM ni service externe. [Protocole et résultats](docs/WORLD_MODEL_ORBE.md).

À partir de 160 neurones, le calcul et le reçu utilisent la liste des liens existants, pas une matrice pleine. ρ(W) est calculé sur un quotient dont les sommes de poids sont vérifiées sur toutes les répliques ; le badge α_w de la matrice entière reste indisponible sur ces grandes tailles. [Mode creux et banc de capacité](docs/ORB_CAPACITE.md).

## Agent piloté par les neurones

Dans **Fonctions → Réseau → Agent piloté par le SNN**, choisis un budget de poids et une précision minimale. Le réseau utilise la répartition des impulsions et la sensibilité des liens aux arrondis pour proposer une taille et une précision par groupe. Les décisions automatiques comparent les erreurs de prédiction avant de basculer. La demande ponctuelle **Ajuster N** conserve les contrôles de fidélité et de mémoire mais laisse la comparaison prédictive informative. Une hausse déclenche deux ondes visibles une fois le panneau fermé. [Critères et limites](docs/PLAN_GENESIS.md).

Dans **Topologie WebGPU**, un moteur expérimental distinct réserve 8 192 places. Il propose les poids mixtes INT2, INT4 et INT8, les trois formats uniformes et un témoin FP32. La plasticité STDP et la comparaison de populations sont réglables séparément. Les poids de cette simulation sont conservés pendant la session. [Architecture et essais WebGPU](research/WEBGPU.md).

## Audit 3D et LLM WebGPU

[Plan 3D, comparatif des moteurs et banc d’essai mobile](reports/ORBE_3D_WEBGPU_2026-12-14.md). Le rendu actuel reste Canvas 2D avec projection, et le LLM WebGPU reste à valider.

## Autoportrait, expression et précision en direct

L’Orbe montre d’abord ses 11 zones et ce que ses propres spikes lui font signaler. Le laboratoire, les modes et les diagnostics sont derrière **Laboratoire et réglages**. Une question présente un rejeu, et **Revenir au direct** reprend l’observation autonome. En direct, la même zone doit dominer deux fenêtres avant une prise de parole littérale. Aucun LLM ni synthèse vocale n’est utilisé.

Dans les réglages réseau, **Adapter en direct après un vote stable** active l’adaptation sur les observations du SNN. Le banc local refuse les candidats qui dégradent trop les spikes, le rayon ou le temps par pas. Le poids est stocké sous forme de véritable bloc FP16/FP8/INT4 ; le pas CPU décompresse seulement les poids des spikes entrants et accumule en Q10. Détails et limites : [audit](reports/ORBE_AUTOPORTRAIT_PRECISION_2026-12-14.md).

[Widgets iOS/Android : données et intégration native](reports/ORBE_WIDGETS_MOBILE_2026-12-14.md). Le site expose un instantané en lecture seule ; les widgets natifs ne sont pas inclus.

À droite de l’Orbe, le compteur affiche le total du SNN, les neurones distincts qui ont émis et la source de la vue. « Actifs » couvre 12 pas en direct ou tout le passage en rejeu. `0` signifie silence mesuré ; `—` signifie donnée non disponible. Les 420 particules du dessin ne font pas partie du total.

## Barre de menus, zoom et autoportrait

La vue principale garde le compteur, le zoom et la question avec son résultat mesuré. Les menus **Vue · Réseau · Prédiction · Mémoire** regroupent les autres réglages. Le zoom de 75 à 300 % ne change ni les spikes, ni le choix du SNN. Le noyau est un volume de 11 zones, construit en 3D puis projeté dans Canvas ; il ne s’agit pas d’un moteur WebGL. Dans **Prédiction**, entraîne le modèle puis sélectionne **Prédire et mesurer** pour obtenir les deux colonnes en une fois. Le texte de question stimule le réseau, qui montre sa réaction mais ne répond pas encore au sens comme un LLM.

Sur petit écran, la scène garde toute la largeur. Le compteur se superpose dans le coin ; le zoom présente une seule valeur et un bouton de remise à zéro. La question précède le panneau de réponse.


</details>

---

Dernière mise à jour : 14 décembre 2026. La version stable reste inchangée. Les illustrations ne représentent pas des résultats expérimentaux.
