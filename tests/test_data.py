"""Tests des DONNÉES : format des CSV, labels, absence de fuite entre jeux, validation.

Ces tests lisent les fichiers produits par le pipeline (data/splits, data/processed) :
il faut donc avoir lancé « dvc repro » (en local) ou « dvc pull » (en CI) avant.
"""

from itertools import combinations

import pandas as pd
import pytest
from PIL import Image

from src.config import DOSSIER_PROCESSED, DOSSIER_SPLITS, extraire_patient_id
from src.validate_data import valider_dossier

JEUX_SPLITS = ["train", "val", "test", "production_pool"]
JEUX_PROCESSED = ["train", "val", "test"]


def lire(dossier, nom):
    return pd.read_csv(dossier / f"{nom}.csv")


@pytest.mark.parametrize("nom", JEUX_SPLITS)
def test_colonnes_des_splits(nom):
    """Chaque CSV de découpage a exactement les colonnes attendues."""
    assert list(lire(DOSSIER_SPLITS, nom).columns) == ["path", "label", "patient_id"]


@pytest.mark.parametrize("nom", JEUX_PROCESSED)
def test_labels_0_ou_1_et_deux_classes(nom):
    """Les labels valent 0 (saine) ou 1 (infectée), et les deux classes sont présentes."""
    labels = set(lire(DOSSIER_PROCESSED, nom)["label"].unique())
    assert labels == {0, 1}


def test_aucun_patient_partage_entre_les_jeux():
    """LE test anti-fuite : aucun patient ne doit apparaître dans deux jeux."""
    patients = {nom: set(lire(DOSSIER_SPLITS, nom)["patient_id"]) for nom in JEUX_SPLITS}
    for a, b in combinations(JEUX_SPLITS, 2):
        communs = patients[a] & patients[b]
        assert not communs, f"Patients partagés entre {a} et {b} : {sorted(communs)[:5]}"


def test_aucun_patient_partage_dans_les_jeux_finaux():
    """Même contrôle sur les jeux réellement utilisés par l'entraînement."""
    patients = {nom: set(lire(DOSSIER_PROCESSED, nom)["patient_id"]) for nom in JEUX_PROCESSED}
    for a, b in combinations(JEUX_PROCESSED, 2):
        assert not (patients[a] & patients[b]), f"Fuite entre {a} et {b}"


@pytest.mark.parametrize("nom_fichier, attendu", [
    ("C33P1thinF_IMG_20150619_114756a_cell_179.png", "C33P1"),
    ("C1_thinF_IMG_20150604_104722_cell_9.png", "C1"),
    ("C61P22N_ThinF_IMG_20150818_110407_cell_1.png", "C61P22N"),
    ("C47P8thinOriginalOlympusCX21_IMG_x_cell_2.png", "C47P8"),   # 2 microscopes ...
    ("C47P8thin_Original_Motic_IMG_x_cell_3.png", "C47P8"),       # ... même patient
    ("Thumbs.db", None),                                          # pas une image de cellule
])
def test_extraction_identifiant_patient(nom_fichier, attendu):
    assert extraire_patient_id(nom_fichier) == attendu


def creer_images(dossier, classe, n, prefixe):
    """Crée n petites images RGB valides (couleurs différentes : pas de doublons)."""
    (dossier / classe).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (64, 64), (i * 20 % 256, 100, 150)).save(
            dossier / classe / f"{prefixe}thinF_IMG_test_cell_{i}.png")


def test_validation_accepte_des_donnees_correctes(tmp_path):
    """Contrôle du contrôle : des données propres doivent être acceptées."""
    creer_images(tmp_path, "Parasitized", 5, "C1P1")
    creer_images(tmp_path, "Uninfected", 5, "C2P2")
    rapport, _ = valider_dossier(tmp_path)
    assert rapport["statut"] == "OK"


def test_validation_detecte_une_image_corrompue(tmp_path):
    """Une image tronquée doit être détectée et faire échouer la validation."""
    creer_images(tmp_path, "Parasitized", 5, "C1P1")
    creer_images(tmp_path, "Uninfected", 5, "C2P2")
    bonne = (tmp_path / "Uninfected" / "C2P2thinF_IMG_test_cell_0.png").read_bytes()
    (tmp_path / "Uninfected" / "C2P2thinF_IMG_test_cell_99.png").write_bytes(bonne[:100])  # coupée

    rapport, problemes = valider_dossier(tmp_path)
    assert rapport["nb_illisibles"] == 1
    assert rapport["statut"] == "ECHEC"
    assert "C2P2thinF_IMG_test_cell_99.png" in problemes["illisibles"][0]
