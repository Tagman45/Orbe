# GENESIS : l’orbe neuronal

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

Les faces F0 à F9 regroupent les neurones selon les familles de couleurs GENESIS. F10 est une nouvelle lecture : elle s’allume quand des impulsions de deux hubs distincts arrivent à quelques pas d’intervalle. Les particules rejouent les impulsions qui ont produit le contour. La question seule fixe le contour ; les expériences restent un halo séparé.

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

Dans **Poids et spikes**, choisis de **20 à 5 120 neurones**, puis applique. **Max mesuré** essaie les tailles et retient la plus grande sous 4 ms/pas pour le calcul CPU et la projection, sans compter le dessin. Les 20 capacités et les 11 faces restent les mêmes ; chaque capacité est animée par quatre neurones internes. Le mode **Auto** de la précision essaie les poids INT2, INT4 et INT8 sur trois sondes locales et revient à Q10 si le désaccord est trop grand. Cette version ne simule que la quantification des poids : elle ne promet ni stockage compact ni accélération matériel.

Le relevé montre les neurones silencieux et les spikes sans effet décisif au pas suivant. Le JSON contient aussi les entrées de rejeu afin que le script hors ligne puisse reproduire les événements.

Dans **Mémoire d’expérience**, coche **Apprendre de mes retours** pour que les boutons modifient les liens qui ont participé à l’activité. Les poids appris restent locaux et peuvent être réinitialisés indépendamment des souvenirs. La question et la révision des poids déterminent le contour ; le halo de mémoire n’entre pas dans le calcul.

## Modèle prédictif local

Dans **Modèle prédictif · laboratoire**, touche **Entraîner le prédicteur**. Choisis ensuite une action, lance **Prédire**, puis **Observer le SNN**. Les barres et le texte distinguent ce que le modèle attendait de ce que le SNN a réellement produit. Ce banc répond sur ses 11 faces à une demi-seconde simulé, pas sur le sens des questions. Il n’appelle aucun LLM ni service externe. [Protocole et résultats](docs/WORLD_MODEL_ORBE.md).

À partir de 160 neurones, le calcul et le reçu utilisent la liste des liens existants, pas une matrice pleine. ρ(W) est calculé sur un quotient dont les sommes de poids sont vérifiées sur toutes les répliques ; le badge α_w de la matrice entière reste indisponible sur ces grandes tailles. [Mode creux et banc de capacité](docs/ORB_CAPACITE.md).

## Agent piloté par les neurones

Ouvre **Agent piloté par le SNN** puis **Demander une décision au SNN**. Les impulsions choisissent une action : concentrer (100 neurones), équilibrer (200) ou étendre (300). Elles répartissent aussi la précision entre les capacités les plus ou les moins actives. L’agent applique le réglage local seulement si les contrôles de spikes, de rayon et de temps passent. Les décisions automatiques s’activent séparément après une question ou une capture.

FP16, FP8 et INT4 peuvent cohabiter dans les poids. C’est une quantification simulée avant le calcul fixe Q10, pas un noyau GPU mixte. **Max mesuré** reste un réglage manuel distinct, jusqu’à 5 120 neurones. [Contrat de décision et cas testés](docs/AGENT_SNN.md).

## Audit 3D et LLM WebGPU

[Plan 3D, comparatif des moteurs et banc d’essai mobile](reports/ORBE_3D_WEBGPU_2026-12-14.md). Le rendu actuel reste Canvas 2D avec projection, et le LLM WebGPU reste à valider.

## Autoportrait, expression et précision en direct

L’Orbe montre d’abord ses 11 zones et ce que ses propres spikes lui font signaler. Le laboratoire, les modes et les diagnostics sont derrière **Laboratoire et réglages**. Une question présente un rejeu, et **Revenir au direct** reprend l’observation autonome. En direct, la même zone doit dominer deux fenêtres avant une prise de parole littérale. Aucun LLM ni synthèse vocale n’est utilisé.

Dans le laboratoire, **Adapter en direct après un vote stable** active l’adaptation sur les observations du SNN. Le banc local refuse les candidats qui dégradent trop les spikes, le rayon ou le temps par pas. Le poids est stocké sous forme de véritable bloc FP16/FP8/INT4 ; le pas CPU décompresse seulement les poids des spikes entrants et accumule en Q10. Détails et limites : [audit](reports/ORBE_AUTOPORTRAIT_PRECISION_2026-12-14.md).

[Widgets iOS/Android : données et intégration native](reports/ORBE_WIDGETS_MOBILE_2026-12-14.md). Le site expose un instantané en lecture seule ; les widgets natifs ne sont pas inclus.

À droite de l’Orbe, le compteur affiche le total du SNN, les neurones distincts qui ont émis et la source de la vue. « Actifs » couvre 12 pas en direct ou tout le passage en rejeu. `0` signifie silence mesuré ; `—` signifie donnée non disponible. Les 420 particules du dessin ne font pas partie du total.

## Barre de menus, zoom et autoportrait

La vue principale garde le compteur, le zoom et la question avec son résultat mesuré. Les menus **Vue · Réseau · Prédiction · Mémoire** regroupent les autres réglages. Le zoom de 75 à 300 % ne change ni les spikes, ni le choix du SNN. Le noyau est un volume de 11 zones, construit en 3D puis projeté dans Canvas ; il ne s’agit pas d’un moteur WebGL. Dans **Prédiction**, entraîne le modèle puis sélectionne **Prédire et mesurer** pour obtenir les deux colonnes en une fois. Le texte de question stimule le réseau, qui montre sa réaction mais ne répond pas encore au sens comme un LLM.


## GENESIS Charm — EGO (architecture cible ESP32-S3)

[Plan technique et critères de validation](docs/GENESIS_CHARM_EGO_PLAN.md). Prototype prévu, non testé sur carte. La version web reste indépendante.

```mermaid
flowchart TD
    EGO["EGO — adaptation cerveau-corps"]
    C0["Cœur 0 : perception, audio, Wi-Fi"]
    C1["Cœur 1 : SNN Q10, plasticité"]
    SNN["100 neurones : 20 populations × 5"]
    R["Orbe : 11 zones, rendu indépendant"]
    M["RAM interne : états actifs"]
    P["PSRAM : réserve et buffers compatibles"]
    U["ULP : veille compatible"]
    EGO --> C0
    EGO --> C1
    C0 --> SNN
    C1 --> SNN
    SNN --> R
    SNN --> M
    EGO --> P
    EGO --> U
    SNN -->|mesures| EGO
```

Affinités CPU provisoires : respecter les priorités audio et radio du SDK. L'ULP ne calcule pas le SNN principal.

### Boucle d'homéostasie matérielle

```mermaid
flowchart TD
    A["Démarrage : 100 neurones"] --> B["Mesurer latence, mémoire, audio, batterie"]
    B --> C{"Ressources suffisantes ?"}
    C -->|Trois fenêtres saines| D["Essayer le palier supérieur"]
    C -->|Violation critique| F["Réduire le rendu ou revenir au profil stable"]
    C -->|Sinon| B
    D --> G{"Tests et garde-fous OK ?"}
    G -->|Oui| H["Conserver le profil"]
    G -->|Non| F
    H --> B
    F --> B
```

Paliers candidats : 100 → 200 → 300 → 640 → 1 280 → 2 560 → 5 120. Aucun maximum garanti. Le pas neuronal initial reste à 24 Hz.

### Héritage scientifique et expression

```mermaid
flowchart LR
    A["Multi-SNN / InitiaIX"] --> E["GENESIS Charm"]
    B["UltraLIF : optimisation à mesurer"] --> E
    C["SOSC / OSI : stabilité à valider"] --> E
    D["STDP / Dale : plasticité bornée"] --> E
    E --> F["Spikes mesurés"]
    F --> G["Orbe : 11 zones"]
```

Ces liens représentent les intégrations envisagées, pas des dépendances déjà implémentées ni une nouveauté scientifique démontrée. Les 420 particules du dessin ne sont pas des neurones. Les seuils EGO et les gains énergétiques restent à mesurer.

Sauvegarde web : [branche backup](https://github.com/Tagman45/Orbe/tree/backup/orbe-20261214-20243d74).
