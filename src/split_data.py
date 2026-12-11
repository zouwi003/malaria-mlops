"""Étape 3 du pipeline : découpage PAR PATIENT.

Pourquoi par patient ? Les cellules d'un même patient se ressemblent
(même lame, même coloration, même microscope). Si un patient a des cellules
dans le train ET dans le test, le modèle "reconnaît le patient" au lieu
d'apprendre à reconnaître le parasite : le score de test serait trop beau
(c'est une fuite de données). Donc chaque patient va dans UN SEUL jeu.

Ordre :
  1) on met de côté ~10 % des patients = production_pool (simulation du terrain) ;
  2) sur le reste : test (~15 %), val (~15 %), train (le reste).

Produit : data/splits/{train,val,test,production_pool}.csv  (path, label, patient_id)
Lancement : python -m src.split_data   (ou via : dvc repro split)
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    CLASSES,
    DOSSIER_RAW,
    DOSSIER_SPLITS,
    PARAMS,
    chemin_relatif,
    est_image,
    extraire_patient_id,
)


def lister_images(dossier: Path) -> pd.DataFrame:
    """Une ligne par image : path (relatif à la racine), label (0/1), patient_id."""
    lignes = [
        {"path": chemin_relatif(f), "label": label, "patient_id": extraire_patient_id(f.name)}
        for classe, label in CLASSES.items()
        for f in sorted((dossier / classe).iterdir())
        if f.is_file() and est_image(f)
    ]
    return pd.DataFrame(lignes, columns=["path", "label", "patient_id"])


def separer_par_patient(df: pd.DataFrame, proportion: float, graine: int):
    """Sépare df en (reste, part) : part contient ~proportion des patients.

    StratifiedGroupKFold découpe en "plis" (folds) en respectant deux contraintes :
    - groupes : tous les patients d'un pli y sont en entier ;
    - stratification : chaque pli garde à peu près la même proportion
      infectées/saines que l'ensemble.
    Avec proportion = 0.10 on fait 10 plis et on garde le premier comme "part".
    """
    n_plis = max(2, round(1 / proportion))
    # Garde-fou : on ne peut pas faire plus de plis qu'il n'y a de patients
    # (cas d'un petit lot, ex. lot de production ou mode rapide).
    n_plis = min(n_plis, df["patient_id"].nunique())
    plis = StratifiedGroupKFold(n_splits=n_plis, shuffle=True, random_state=graine)
    idx_reste, idx_part = next(plis.split(df, y=df["label"], groups=df["patient_id"]))
    return df.iloc[idx_reste].reset_index(drop=True), df.iloc[idx_part].reset_index(drop=True)


def patients_partages(jeux: dict[str, pd.DataFrame]) -> dict[str, set[str]]:
    """Pour chaque paire de jeux, les patients présents dans les deux (doit être vide)."""
    conflits = {}
    for (nom_a, a), (nom_b, b) in combinations(jeux.items(), 2):
        communs = set(a["patient_id"]) & set(b["patient_id"])
        if communs:
            conflits[f"{nom_a} / {nom_b}"] = communs
    return conflits


def main() -> int:
    p = PARAMS["data"]
    graine = p["random_state"]

    df = lister_images(DOSSIER_RAW)
    sans_id = df["patient_id"].isna()
    if sans_id.any():
        print(f"AVERTISSEMENT : {sans_id.sum()} image(s) sans identifiant patient, écartées.")
        df = df[~sans_id]

    # Mode rapide : on garde au plus max_per_class images par classe (tirage au hasard,
    # mais toujours le même grâce à la graine).
    if p["max_per_class"]:
        df = pd.concat(
            [g.sample(n=min(len(g), p["max_per_class"]), random_state=graine)
             for _, g in df.groupby("label")],
            ignore_index=True,
        )
        print(f"MODE RAPIDE : au plus {p['max_per_class']} images par classe.")

    # 1) Réserve de production (patients jamais vus pendant l'entraînement).
    reste, production = separer_par_patient(df, p["production_pool_size"], graine)
    # 2) Test, puis validation, pris sur le reste.
    reste, test = separer_par_patient(reste, p["test_size"], graine)
    train, val = separer_par_patient(reste, p["val_size"], graine)

    jeux = {"train": train, "val": val, "test": test, "production_pool": production}

    # Bilan des effectifs
    total = sum(len(j) for j in jeux.values())
    print("\n================= DÉCOUPAGE PAR PATIENT =================")
    print(f"{'jeu':<16}{'images':>8}{'part':>8}{'patients':>10}{'infectées':>11}{'saines':>8}")
    for nom, j in jeux.items():
        print(f"{nom:<16}{len(j):>8}{len(j) / total:>8.1%}{j['patient_id'].nunique():>10}"
              f"{(j['label'] == 1).sum():>11}{(j['label'] == 0).sum():>8}")
    print(f"{'TOTAL':<16}{total:>8}{'':>8}{df['patient_id'].nunique():>10}")

    # Contrôle anti-fuite : aucun patient ne doit apparaître dans deux jeux.
    conflits = patients_partages(jeux)
    if conflits:
        for paire, patients in conflits.items():
            print(f"ERREUR : patients partagés entre {paire} : {sorted(patients)[:10]}")
        print("DÉCOUPAGE REFUSÉ : fuite de données entre les jeux.")
        return 1
    for nom, j in jeux.items():
        if j["label"].nunique() < len(CLASSES):
            print(f"ERREUR : le jeu {nom} ne contient pas les deux classes.")
            return 1

    DOSSIER_SPLITS.mkdir(parents=True, exist_ok=True)
    for nom, j in jeux.items():
        j.to_csv(DOSSIER_SPLITS / f"{nom}.csv", index=False)

    print("\nAucun patient partagé entre deux jeux.")
    print(f"DÉCOUPAGE OK : 4 fichiers CSV écrits dans {chemin_relatif(DOSSIER_SPLITS)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
