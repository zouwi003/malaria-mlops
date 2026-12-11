"""Porte de qualité « seule » : revérifie un modèle déjà entraîné, SANS le réentraîner.

Relit reports/metrics.json (écrit par train.py) et le compare aux seuils
de quality_gate dans params.yaml. Code de sortie 1 si un seuil n'est pas atteint.

À quoi ça sert ?
- démontrer la porte de qualité en quelques secondes (au lieu de 21 min d'entraînement) ;
- en CI (séance 6) : la CI ne réentraîne pas, mais doit refuser un modèle insuffisant.

Ce n'est pas une étape DVC : on le lance à la main ou depuis la CI.
Lancement : python -m src.porte_qualite
"""

from __future__ import annotations

import json
import sys

from src.config import DOSSIER_REPORTS, PARAMS


def verifier_porte(metriques: dict, porte: dict) -> bool:
    """Affiche le bilan de la porte de qualité et renvoie True si elle est franchie.
    (Même règle et même affichage qu'à la fin de train.py.)"""
    print("\n======================= PORTE DE QUALITÉ =======================")
    ok_recall = metriques["recall"] >= porte["min_recall"]
    ok_accuracy = metriques["accuracy"] >= porte["min_accuracy"]
    print(f"  [{'ok' if ok_recall else 'ÉCHEC'}] recall   "
          f"{metriques['recall']:.4f} >= {porte['min_recall']}")
    print(f"  [{'ok' if ok_accuracy else 'ÉCHEC'}] accuracy "
          f"{metriques['accuracy']:.4f} >= {porte['min_accuracy']}")
    return ok_recall and ok_accuracy


def main() -> int:
    fichier = DOSSIER_REPORTS / "metrics.json"
    metriques = json.loads(fichier.read_text(encoding="utf-8"))
    print(f"Modèle vérifié : {metriques['type_modele']} (entraîné le {metriques['date']})")

    if verifier_porte(metriques, PARAMS["quality_gate"]):
        print("PORTE DE QUALITÉ OK : le modèle peut être déployé.")
        return 0
    print("PORTE DE QUALITÉ ÉCHOUÉE : le modèle ne doit pas être déployé.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
