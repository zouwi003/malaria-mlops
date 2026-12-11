# malaria-mlops

Détection du paludisme sur images de cellules sanguines, avec une chaîne MLOps complète
(DVC → API → tests → Git/DVC → CI → Docker → CD → surveillance).

> ⚠️ **Projet académique.** Ce n'est **pas** un dispositif médical. Les prédictions ne doivent
> en aucun cas servir à poser un diagnostic.

## 1. Contexte

_À compléter (séance 9)._ Diagnostic du paludisme au microscope, manque de techniciens qualifiés
au Niger et en Afrique de l'Ouest. Objectif : classer une cellule en **infectée** ou **saine**.

## 2. Données

_À compléter (séance 2)._ NIH Malaria Cell Images (~27 560 images, 2 classes).

## 3. Architecture

_À compléter : schéma du pipeline et des services._

```
download → validate → split → make_drift → assemble → train → export
```

## 4. Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
```

_À compléter : `dvc pull`, `dvc repro`, lancement de l'API._

## 5. Résultats

_À compléter (séances 3, 6 et 8) : tableau des métriques._

## 6. Écarts justifiés avec l'énoncé

_À compléter (séance 9)._

## 7. Limites

_À compléter (séance 9)._
