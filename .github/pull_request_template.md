## Ce que change cette Pull Request

<!-- En 1 ou 2 phrases : quoi et pourquoi. -->

## Paramètres modifiés

<!-- Coller ici la sortie de : dvc params diff main --md -->

## Comparaison des métriques

<!-- Coller ici la sortie de : dvc metrics diff main --md -->

## Vérifications

- [ ] `dvc repro` exécuté : `dvc.lock` et `reports/metrics.json` sont à jour
- [ ] La porte de qualité est franchie (rappel ≥ 0,95 et accuracy ≥ 0,94)
- [ ] `pytest -v` passe en local
- [ ] `dvc push` fait (le nouveau modèle est dans le stockage DVC)
- [ ] Aucun fichier de données, modèle ou secret dans le commit
