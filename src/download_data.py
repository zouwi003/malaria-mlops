"""Étape 1 du pipeline : télécharger et décompresser les images.

Produit : data/raw/cell_images/{Parasitized,Uninfected}/*.png
Lancement : python -m src.download_data   (ou via : dvc repro download)
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from src.config import CLASSES, DOSSIER_RAW, PARAMS, est_image


def compter_images(dossier: Path) -> dict[str, int]:
    """Nombre d'images par classe (0 si le dossier de la classe n'existe pas)."""
    return {
        classe: sum(1 for f in (dossier / classe).glob("*") if est_image(f))
        if (dossier / classe).is_dir()
        else 0
        for classe in CLASSES
    }


def telecharger(url: str, destination: Path) -> None:
    """Télécharge un fichier par morceaux, avec une barre de progression.

    On écrit d'abord dans un fichier ".part" : si le téléchargement est
    interrompu, on ne laisse pas un zip incomplet qui ressemblerait à un bon.
    """
    temporaire = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as reponse:
        taille = int(reponse.headers.get("Content-Length", 0)) or None
        with open(temporaire, "wb") as f, tqdm(
            total=taille, unit="o", unit_scale=True, unit_divisor=1024,
            desc="Téléchargement",
        ) as barre:
            while morceau := reponse.read(1024 * 1024):     # 1 Mo à la fois
                f.write(morceau)
                barre.update(len(morceau))
    temporaire.rename(destination)


def main() -> int:
    url = PARAMS["data"]["url"]
    dossier_parent = DOSSIER_RAW.parent                      # data/raw

    # 1) Données déjà présentes ? -> on ne retélécharge pas (350 Mo).
    comptes = compter_images(DOSSIER_RAW)
    if all(n > 0 for n in comptes.values()):
        print(f"Données déjà présentes dans {DOSSIER_RAW} : pas de téléchargement.")
    else:
        dossier_parent.mkdir(parents=True, exist_ok=True)
        archive = dossier_parent / "cell_images.zip"
        if not archive.exists():
            print(f"Téléchargement de {url}")
            telecharger(url, archive)

        # 2) Décompression. L'archive contient déjà un dossier "cell_images/",
        #    donc on décompresse dans data/raw/ pour obtenir data/raw/cell_images/.
        print("Décompression de l'archive...")
        with zipfile.ZipFile(archive) as z:
            for membre in tqdm(z.infolist(), desc="Décompression", unit="fichier"):
                z.extract(membre, dossier_parent)
        archive.unlink()                                     # le zip ne sert plus
        comptes = compter_images(DOSSIER_RAW)

    # 3) Bilan
    print("\nNombre d'images par classe :")
    for classe, n in comptes.items():
        print(f"  {classe:<12} : {n:>6} images")
    print(f"  {'TOTAL':<12} : {sum(comptes.values()):>6} images")

    if not all(n > 0 for n in comptes.values()):
        print(f"ERREUR : classes introuvables dans {DOSSIER_RAW}.")
        return 1
    print("TÉLÉCHARGEMENT OK : les images sont prêtes à être validées.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
