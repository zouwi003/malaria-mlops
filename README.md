# malaria-mlops

Détection du paludisme sur images de cellules sanguines, avec une chaîne MLOps complète :
**DVC → API → tests → Git/DVC → CI → Docker → CD → surveillance de la dérive**.

> ⚠️ **Projet académique.** Ce n'est **pas** un dispositif médical. Les prédictions ne doivent
> en aucun cas servir à poser un diagnostic.

## 1. Contexte

Le paludisme se diagnostique au microscope : un technicien examine des cellules sanguines et
cherche le parasite *Plasmodium*. Au Niger et en Afrique de l'Ouest, les techniciens qualifiés
manquent. Ce projet classe une image de cellule en **infectée** ou **saine**, et surtout montre
comment **industrialiser** un tel modèle : données versionnées, tests, déploiement automatique
et surveillance en production.

Le projet s'inspire du TP « lung-tumor-mlops » du cours.

## 2. Données

- **NIH Malaria Cell Images** : 27 558 images (13 779 infectées, 13 779 saines), 200 patients.
- Validation automatique (`validate`) : formats, tailles, images illisibles, doublons → 0 problème.
- **Découpage par patient** (`split`) : un même patient n'est jamais à la fois en train et en test.

| Ensemble | Images | Patients |
|---|---|---|
| train | 18 289 | 133 |
| val | 3 030 | 22 |
| test | 3 545 | 25 |
| réserve « production » | 2 694 | 20 |

## 3. Architecture

### Pipeline DVC (`dvc.yaml`)

```
download → validate → split → make_drift → assemble → train → export
   │          │         │         │            │         │        │
 images    rapport   CSV par   lot « nouveau  ajoute ou  modèle   modèle
  NIH     validation  patient  microscope »   non le lot .keras  .tflite
                                               production + porte de qualité
```

Chaque étape déclare ses entrées, ses paramètres (`params.yaml`) et ses sorties. `dvc repro`
ne relance que ce qui a changé ; `dvc.lock` garde l'empreinte (MD5) de chaque résultat.

### Chaîne complète

```
 développeur ──git push──► GitHub ──► CI (lint, pipeline mini, pytest, docker build)
     │                        │
     └──dvc push──► ~/dvc-storage (données + modèles)
                              │
           git tag v1.x.y ────┴──► CD : modèle depuis la Release GitHub
                                        → vérification MD5 vs dvc.lock
                                        → docker build + test /health
                                        → ghcr.io/zouwi003/malaria-mlops:1.x.y
                                                     │
                       utilisateur ◄── API Flask (/predict) ──► logs/predictions.csv
                                                                      │
                                                     src/monitor.py (dérive ?)
```

| Dossier / fichier | Rôle |
|---|---|
| `src/` | Code : étapes du pipeline, API (`app.py`), prédiction, surveillance |
| `params.yaml` | Tous les réglages (taille d'image, epochs, seuils…) |
| `dvc.yaml` / `dvc.lock` | Pipeline et empreintes de ses résultats |
| `tests/` | Tests des données, du modèle et de l'API (pytest) |
| `.github/workflows/` | CI (`ci.yml`) et CD (`cd.yml`) |
| `Dockerfile` | Image légère de l'API (runtime TFLite, sans TensorFlow) |
| `docs/` | Journal des séances, glossaire, captures |

## 4. Installation et utilisation

```bash
git clone https://github.com/zouwi003/malaria-mlops.git
cd malaria-mlops
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

dvc pull          # récupère données et modèles depuis le stockage DVC (~/dvc-storage)
# ou, sans stockage : dvc repro   (télécharge les images et réentraîne, ~25 min sur CPU)

pytest            # 33 tests
python -m src.app # API sur http://localhost:5000
```

### Utiliser l'API

```bash
curl http://localhost:5000/health
curl -F "image=@examples/cellule_infectee.png" http://localhost:5000/predict
# {"prediction":"infectee","probabilite_infection":0.966,"version_modele":"simple_cnn-1063d62a"}
```

### Avec Docker (image publiée)

```bash
docker run -d --rm -p 5000:5000 ghcr.io/zouwi003/malaria-mlops:latest
```

### Surveiller la dérive

```bash
python -m src.monitor logs/predictions.csv          # images reçues par l'API
python -m src.monitor data/new/production_batch      # lot « nouveau microscope »
```

## 5. Résultats

Mesurés sur les 3 545 images de test (25 patients jamais vus).
Porte de qualité : rappel ≥ 0,95 et accuracy ≥ 0,94.

| Version | Modèle | Accuracy | Rappel | Précision | AUC | Porte |
|---|---|---|---|---|---|---|
| v1.0.0 | simple_cnn | 0,970 | 0,958 | 0,984 | 0,993 | ✅ |
| (refusé, PR #1) | MobileNetV2 | 0,942 | 0,940 | — | — | ❌ |
| (refusé, PR « dérive ») | simple_cnn + lot « nouveau microscope » | 0,960 | 0,950 (0,9498) | 0,975 | 0,986 | ❌ |

- Modèle TFLite : 0,205 Mo (−84 % par rapport au `.keras`), mêmes métriques, ~3 ms par image.
- Image Docker : 396 Mo.
- Dérive simulée détectée : luminosité 3,9σ, contraste 5,3σ, netteté 8,0σ (seuil 0,5σ).
- Réentraînement avec le lot « nouveau microscope » : rappel 0,9498, juste sous le seuil de 0,95
  → refusé par la porte de qualité et par la CI ; **v1.0.0 reste en production**.

## 6. Écarts justifiés avec l'énoncé

1. **Vraies données (images)** au lieu de données synthétiques générées.
2. **Étape `split` par patient** ajoutée, pour éviter une fuite de données (des cellules du même
   patient en train et en test gonfleraient artificiellement les scores).
3. **Étape `export` TFLite** ajoutée : modèle léger, utilisable sur une petite machine de terrain.
4. **Stockage DVC local** (`~/dvc-storage`) : DagsHub était prévu, mais la création de comptes
   était fermée. Le modèle déployé passe donc par une **GitHub Release**, et la CD vérifie son
   MD5 contre `dvc.lock`.
5. **La CI ne réentraîne pas le vrai modèle** (27 000 images sur un runner CPU, et pas de
   stockage en ligne) : elle rejoue le pipeline en **mode mini** pour tester le code ; la porte
   de qualité est vérifiée sur le `metrics.json` committé.
6. **Dérive simulée** par un changement de microscope (images plus sombres et floues) au lieu
   d'un changement de population de patients.

## 7. Limites

- **Pas un outil médical** : aucune validation clinique, données d'un seul hôpital (Bangladesh).
- Le modèle classe une **cellule isolée**, pas un frottis complet (il faudrait d'abord détecter
  les cellules sur l'image du microscope).
- Entraînement sur CPU : modèles simples, peu d'expériences possibles (~25 min par essai).
- La dérive est **simulée** ; la surveillance ne regarde que 4 caractéristiques d'image, pas
  directement la performance (les vraies étiquettes ne sont pas connues en production).
- Le stockage DVC est local : un nouveau membre d'équipe doit pouvoir y accéder (ou relancer
  `dvc repro`).
