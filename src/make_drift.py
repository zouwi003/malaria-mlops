"""Étape 4 du pipeline : simuler un « nouveau microscope » (dérive des données).

Sur le terrain, un centre de santé peut changer de microscope ou d'éclairage :
les images deviennent plus sombres et moins nettes. Le modèle, entraîné sur
les anciennes images, risque alors de se tromper davantage.
On fabrique ce scénario à partir de la réserve de production (des patients
jamais vus à l'entraînement) pour pouvoir le DÉTECTER (séance 8) puis
RÉENTRAÎNER le modèle.

Produit : data/new/production_batch/<classe>/*.png + data/new/production_batch.csv
Lancement : python -m src.make_drift   (ou via : dvc repro make_drift)
"""

from __future__ import annotations

import shutil
import sys

import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

from src.config import (
    DOSSIER_NEW,
    DOSSIER_SPLITS,
    NOMS_CLASSES,
    PARAMS,
    RACINE,
    chemin_relatif,
)


def appliquer_derive(img: Image.Image, luminosite: float, flou: float) -> Image.Image:
    """Assombrit puis floute une image (le « nouveau microscope »)."""
    img = ImageEnhance.Brightness(img.convert("RGB")).enhance(luminosite)   # 0.6 = 60 % de la lumière
    return img.filter(ImageFilter.GaussianBlur(radius=flou))


def main() -> int:
    p_drift = PARAMS["drift"]
    graine = PARAMS["data"]["random_state"]

    reserve = pd.read_csv(DOSSIER_SPLITS / "production_pool.csv")
    n = min(p_drift["n_images"], len(reserve))
    # Tirage équilibré : moitié infectées, moitié saines (si possible).
    lot = pd.concat(
        [g.sample(n=min(len(g), n // 2), random_state=graine) for _, g in reserve.groupby("label")],
        ignore_index=True,
    )

    dossier_lot = DOSSIER_NEW / "production_batch"
    if dossier_lot.exists():
        shutil.rmtree(dossier_lot)          # on repart de zéro : pas de reste d'un ancien lot

    lignes = []
    for _, ligne in tqdm(lot.iterrows(), total=len(lot), desc="Nouveau microscope", unit="img"):
        source = RACINE / ligne["path"]
        # Même nom de fichier qu'à l'origine : l'identifiant patient reste lisible.
        cible = dossier_lot / NOMS_CLASSES[ligne["label"]] / source.name
        cible.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as img:
            appliquer_derive(img, p_drift["brightness_factor"], p_drift["blur_radius"]).save(cible)
        lignes.append({
            "path": chemin_relatif(cible),
            "label": ligne["label"],
            "patient_id": ligne["patient_id"],
            "source": ligne["path"],        # image d'origine (utile pour comparer en séance 8)
        })

    resultat = pd.DataFrame(lignes)
    resultat.to_csv(DOSSIER_NEW / "production_batch.csv", index=False)

    print(f"\nLot de production : {len(resultat)} images "
          f"({(resultat['label'] == 1).sum()} infectées, {(resultat['label'] == 0).sum()} saines, "
          f"{resultat['patient_id'].nunique()} patients)")
    print(f"Dérive appliquée : luminosité x{p_drift['brightness_factor']}, "
          f"flou de rayon {p_drift['blur_radius']}")
    print(f"DÉRIVE SIMULÉE : images écrites dans {chemin_relatif(dossier_lot)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
