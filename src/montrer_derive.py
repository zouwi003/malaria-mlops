"""Crée une image « avant / après » pour visualiser la dérive simulée.

Pourquoi : le monitoring donne des chiffres (écarts en σ). Pour la présentation,
il est plus parlant de MONTRER ce qu'est un « nouveau microscope » :
image d'origine à gauche, même cellule dans le lot de production à droite.

Usage : python -m src.montrer_derive
Sortie : reports/comparaison_derive.png
"""

import pandas as pd
from PIL import Image, ImageDraw

from src.config import DOSSIER_NEW, DOSSIER_REPORTS, RACINE

TAILLE = 160      # taille d'affichage de chaque cellule (pixels)
NB_PAIRES = 4     # nombre de cellules montrées
SORTIE = DOSSIER_REPORTS / "comparaison_derive.png"


def main() -> None:
    lot = pd.read_csv(DOSSIER_NEW / "production_batch.csv")
    # On prend 2 cellules infectées et 2 saines, toujours les mêmes (random_state fixe).
    exemples = pd.concat(
        [lot[lot["label"] == c].sample(NB_PAIRES // 2, random_state=0) for c in (1, 0)]
    )

    marge_haut = 30
    planche = Image.new("RGB", (2 * TAILLE, NB_PAIRES * TAILLE + marge_haut), "white")
    dessin = ImageDraw.Draw(planche)
    dessin.text((10, 8), "Original", fill="black")
    dessin.text((TAILLE + 10, 8), "Nouveau microscope (derive)", fill="black")

    for i, ligne in enumerate(exemples.itertuples()):
        y = marge_haut + i * TAILLE
        # « source » = image d'origine, « path » = la version modifiée.
        for x, chemin in ((0, ligne.source), (TAILLE, ligne.path)):
            img = Image.open(RACINE / chemin).convert("RGB").resize((TAILLE, TAILLE))
            planche.paste(img, (x, y))

    SORTIE.parent.mkdir(exist_ok=True)
    planche.save(SORTIE)
    print(f"Image enregistrée : {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
