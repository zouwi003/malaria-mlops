"""Surveillance : détecter une DÉRIVE des images reçues en production.

Idée : un modèle n'est fiable que sur des images qui RESSEMBLENT à celles
de son entraînement. On mesure 4 caractéristiques simples sur chaque image
(luminosité, contraste, netteté, ratio rouge/bleu), on calcule leur moyenne
sur un échantillon de référence (train) et sur le lot à surveiller, puis
l'écart en nombre d'écarts-types (σ) de la référence :

    écart (σ) = |moyenne production - moyenne référence| / écart-type référence

Si un écart dépasse monitoring.drift_threshold (0,5 σ) -> ALERTE.

Sources acceptées pour le lot à surveiller :
  - un dossier d'images               : python -m src.monitor data/new/production_batch
  - un CSV avec une colonne "path"    : python -m src.monitor data/new/production_batch.csv
  - le journal de l'API               : python -m src.monitor logs/predictions.csv

Produit : reports/drift_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import DOSSIER_PROCESSED, DOSSIER_REPORTS, PARAMS, RACINE, est_image
from src.predict import caracteristiques_image

VARIABLES = ["luminosite", "contraste", "nettete", "ratio_rouge_bleu"]


def mesurer(chemins: list[Path], description: str) -> pd.DataFrame:
    """Calcule les 4 caractéristiques pour chaque image."""
    lignes = []
    for chemin in tqdm(chemins, desc=description, unit="img"):
        with Image.open(chemin) as img:
            lignes.append(caracteristiques_image(img))
    return pd.DataFrame(lignes, columns=VARIABLES)


def reference() -> pd.DataFrame:
    """Échantillon de référence : reference_sample images du train (graine fixe)."""
    train = pd.read_csv(DOSSIER_PROCESSED / "train.csv")
    if "origine" in train.columns:
        # Après un réentraînement, le train contient aussi des images « production » :
        # la référence reste le microscope d'origine.
        train = train[train["origine"] == "base"]
    n = min(PARAMS["monitoring"]["reference_sample"], len(train))
    echantillon = train.sample(n=n, random_state=PARAMS["data"]["random_state"])
    return mesurer([RACINE / p for p in echantillon["path"]], "Référence (train)")


def lot_a_surveiller(source: Path) -> pd.DataFrame:
    """Charge les caractéristiques du lot, quelle que soit la forme de la source."""
    if source.is_dir():
        chemins = sorted(f for f in source.rglob("*") if f.is_file() and est_image(f))
        return mesurer(chemins, "Lot à surveiller")
    df = pd.read_csv(source)
    if set(VARIABLES) <= set(df.columns):
        # Journal de l'API : les caractéristiques sont déjà calculées.
        return df[VARIABLES]
    if "path" in df.columns:
        return mesurer([RACINE / p for p in df["path"]], "Lot à surveiller")
    raise ValueError(f"{source} : ni colonne 'path', ni colonnes {VARIABLES}.")


def comparer(ref: pd.DataFrame, prod: pd.DataFrame, seuil: float) -> list[dict]:
    """Une ligne par variable : moyennes, écart en σ, statut."""
    resultats = []
    for v in VARIABLES:
        ecart_type = ref[v].std() or 1e-9
        ecart = abs(prod[v].mean() - ref[v].mean()) / ecart_type
        resultats.append({
            "variable": v,
            "moyenne_reference": round(float(ref[v].mean()), 3),
            "moyenne_production": round(float(prod[v].mean()), 3),
            "ecart_sigma": round(float(ecart), 3),
            "statut": "DÉRIVE" if ecart > seuil else "ok",
        })
    return resultats


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage : python -m src.monitor <dossier | fichier.csv | logs/predictions.csv>")
        return 2
    source = Path(sys.argv[1])
    seuil = PARAMS["monitoring"]["drift_threshold"]

    ref = reference()
    prod = lot_a_surveiller(source)
    resultats = comparer(ref, prod, seuil)

    print(f"\n============ SURVEILLANCE DE LA DÉRIVE ({len(prod)} images) ============")
    print(f"Référence : {len(ref)} images du train | seuil d'alerte : {seuil} σ\n")
    print(f"{'variable':<18}{'moy. ref':>10}{'moy. prod':>11}{'écart (σ)':>11}  statut")
    for r in resultats:
        print(f"{r['variable']:<18}{r['moyenne_reference']:>10.2f}{r['moyenne_production']:>11.2f}"
              f"{r['ecart_sigma']:>11.2f}  {r['statut']}")

    derives = [r["variable"] for r in resultats if r["statut"] != "ok"]
    rapport = {
        "source": str(source),
        "n_images": len(prod),
        "n_reference": len(ref),
        "seuil_sigma": seuil,
        "derive_detectee": bool(derives),
        "variables": resultats,
    }
    DOSSIER_REPORTS.mkdir(parents=True, exist_ok=True)
    (DOSSIER_REPORTS / "drift_report.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    if derives:
        print(f"ALERTE : dérive détectée sur {', '.join(derives)} -> réentraîner le modèle.")
    else:
        print("Aucune dérive : les images ressemblent à celles de l'entraînement.")
    print("Rapport écrit dans reports/drift_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
