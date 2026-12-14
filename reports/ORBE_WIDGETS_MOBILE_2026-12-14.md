# Orbe sur l’écran d’accueil : iOS et Android

14 décembre 2026. **Livré côté web** : `readOrbeWidgetSnapshot()` renvoie un instantané local versionné ou `null`. Charge utile : onze amplitudes réellement issues du SNN, zone dominante, nombre de zones actives, source direct/rejeu et horodatage. Impossible de lancer une action, d'envoyer des données, ou de lire le texte d'une question par cette API.

## Expérience proposée

Petit widget : silhouette dans l'état capturé, âge de la mesure et état « À ouvrir » si vide ou ancien. Format moyen : ajout du mode direct/rejeu et de la zone dominante. Toucher = ouvrir **Orbe**. Le widget n'affiche ni question, ni souvenir, ni texte du LLM. Pas de faux spikes animés lorsque l'app est fermée ; c'est un instantané. Le même payload doit produire la même représentation sur les deux plateformes.

| Plateforme | Intégration proposée | Limite système |
|---|---|---|
| iOS | App SwiftUI + WebKit embarqué + extension WidgetKit. L'app écrit atomiquement un JSON dans un App Group commun. Le widget lit le cache et son fournisseur de timeline ; demander `WidgetCenter.reloadTimelines` seulement pour changements utiles. Lien vers l'app ; App Intent possible pour une action locale bornée. Tester l'App Group signé sur l'iPhone. | Les rechargements sont budgétés et non garantis ; ce n'est pas une boucle SNN. ActivityKit sert éventuellement à une session démarrée, sur écran verrouillé/Dynamic Island, pas à l'écran d'accueil en permanence. [WidgetKit](https://developer.apple.com/documentation/widgetkit/keeping-a-widget-up-to-date/), [App Groups](https://developer.apple.com/documentation/xcode/configuring-app-groups), [ActivityKit](https://developer.apple.com/documentation/activitykit/displaying-live-data-with-live-activities). |
| Android | App Kotlin + HTML embarqué via WebViewAssetLoader. Valider le message à l'origine locale autorisée et dans la frame principale, puis écrire DataStore ou un fichier atomique. Jetpack Glance/AppWidget actualise à la demande via `updateAll`. Premier appareil à tester : OnePlus 15. | `updatePeriodMillis` n'est pas inférieur à 30 min ; WorkManager périodique est inexact, minimum 15 min. Aucun service permanent nécessaire. Un fond d'écran animé Android serait un autre produit (WallpaperService), pas un widget. [WebViewAssetLoader](https://developer.android.com/reference/androidx/webkit/WebViewAssetLoader), [Glance](https://developer.android.com/develop/ui/compose/glance/glance-app-widget), [WorkManager](https://developer.android.com/reference/androidx/work/PeriodicWorkRequest), [WallpaperService](https://developer.android.com/reference/android/service/wallpaper/WallpaperService.Engine.html). |

## Contrôles d'intégration

1. Pages reste le site ; ajouter son raccourci à l'écran d'accueil ne crée pas un widget. [Guide Apple](https://support.apple.com/en-az/guide/iphone/iphea86e5236/26/ios/26).
2. Embarquer les fichiers de l'app sans charger de page arbitraire dans le bridge. iOS valide la frame et son origine ; Android limite WebViewCompat aux origines exactes autorisées et vérifie la frame principale. [WKFrameInfo](https://developer.apple.com/documentation/webkit/wkframeinfo), [WebViewCompat](https://developer.android.com/reference/androidx/webkit/WebViewCompat).
3. Valider le schéma versionné et les champs autorisés, refuser une observation future/hors bornes. Aucun secret ni donnée personnelle en stockage partagé ou en trace de diagnostic.
4. App fermée, mode avion, cache vide ou périmé, suppression, retour depuis le widget, changement d'heure, et correspondance à 11 zones avec l'app ouverte.
5. Commencer par Android, puis signer/tester iOS depuis Xcode. Pas besoin d'un programme Apple Enterprise ; vérifier la capacité App Groups du compte utilisé avant de promettre une installation iOS. [Apple, comptes développeur](https://developer.apple.com/help/account/basics/about-your-developer-account/).

**Limites** : seul le contrat de données web est implémenté et testé. Aucune app/extension native, aucun binaire et aucun essai iPhone/Android pour les widgets.
