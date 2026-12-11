"""Étape 5 du pipeline : construire les jeux finaux d'entraînement.

Deux cas, selon data.include_production dans params.yaml :
- false (par défaut) : on recopie simplement train/val/test de data/splits/ ;
- true (réentraînement, séance 8) : on découpe AUSSI le lot de production
  par patient, et on ajoute chaque morceau au jeu correspondant. Le modèle
  apprend ainsi à reconnaître les images du « nouveau microscope ».

Produit : data/processed/{train,val,test}.csv  (path, label, patient_id, origine)
Lancement : python -m src.assemble_data   (ou via : dvc repro assemble)
"""

from __future__ import annotations

import sys

import pandas as pd

from src.config import (
    DOSSIER_NEW,
    DOSSIER_PROCESSED,
    DOSSIER_SPLITS,
    PARAMS,
    chemin_relatif,
)
from src.split_data import patients_partages, separer_par_patient

COLONNES = ["path", "label", "patient_id", "origine"]


def main() -> int:
    p = PARAMS["data"]
    graine = p["random_state"]

    # "origine" dit d'où vient chaque image : base (microscope d'origine) ou production.
    jeux = {}
    for nom in ["train", "val", "test"]:
        df = pd.read_csv(DOSSIER_SPLITS / f"{nom}.csv")
        df["origine"] = "base"
        jeux[nom] = df

    if p["include_production"]:
        lot = pd.read_csv(DOSSIER_NEW / "production_batch.csv")
        lot["origine"] = "production"
        # Même logique que split_data : par patient, mêmes proportions.
        reste, lot_test = separer_par_patient(lot, p["test_size"], graine)
        lot_train, lot_val = separer_par_patient(reste, p["val_size"], graine)
        for nom, morceau in [("train", lot_train), ("val", lot_val), ("test", lot_test)]:
            jeux[nom] = pd.concat([jeux[nom], morceau], ignore_index=True)
        print("RÉENTRAÎNEMENT : le lot de production est ajouté aux trois jeux.")
    else:
        print("Jeux de base uniquement (include_production: false).")

    conflits = patients_partages(jeux)
    if conflits:
        for paire, patients in conflits.items():
            print(f"ERREUR : patients partagés entre {paire} : {sorted(patients)[:10]}")
        return 1

    DOSSIER_PROCESSED.mkdir(parents=True, exist_ok=True)
    print(f"\n{'jeu':<8}{'images':>8}{'dont production':>17}{'infectées':>11}")
    for nom, df in jeux.items():
        df[COLONNES].to_csv(DOSSIER_PROCESSED / f"{nom}.csv", index=False)
        print(f"{nom:<8}{len(df):>8}{(df['origine'] == 'production').sum():>17}"
              f"{(df['label'] == 1).sum():>11}")
    print(f"\nASSEMBLAGE OK : jeux écrits dans {chemin_relatif(DOSSIER_PROCESSED)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
