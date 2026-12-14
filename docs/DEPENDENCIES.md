# Dépendances d'Orbe

Node.js 22. `npm install` installe Playwright et Playwright Core 1.66.0. `npx playwright install chromium webkit` installe les navigateurs de test. Les tests GPU avec `channel: chrome` nécessitent Google Chrome. La compilation HTML n'a pas besoin de npm. Ne pas versionner `node_modules/`.

Python 3.12 : `python -m pip install numpy==2.3.5` puis `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. Les tests Python v8 restent indépendants de l'interface web. SPYKORBE conserve son propre prototype et ses dépendances dans https://github.com/gat45/spykorbe .

Vérifier `npm run check`, puis consulter le workflow `.github/workflows/genesis-preview-ci.yml`. La validation navigateur sur Linux ne démontre pas l'exécution sur téléphone physique.
