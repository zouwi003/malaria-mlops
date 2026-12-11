"""Configuration commune à tous les scripts du projet.

Ce module est importé par toutes les étapes du pipeline. Il centralise :
- la lecture de params.yaml (un seul endroit pour tous les réglages) ;
- les chemins des dossiers (calculés depuis la racine du projet, pour que
  les scripts marchent quel que soit le dossier d'où on les lance) ;
- les classes (Uninfected = 0, Parasitized = 1) ;
- l'extraction de l'identifiant patient à partir du nom de fichier.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

# --- Racine du projet ---------------------------------------------------------
# __file__ = .../malaria-mlops/src/config.py -> parent = src/ -> parent = racine.
RACINE = Path(__file__).resolve().parent.parent
FICHIER_PARAMS = RACINE / "params.yaml"


def charger_params(chemin: Path = FICHIER_PARAMS) -> dict:
    """Lit params.yaml et renvoie son contenu sous forme de dictionnaire."""
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


PARAMS = charger_params()

# --- Chemins ------------------------------------------------------------------
DOSSIER_RAW = RACINE / PARAMS["data"]["raw_dir"]       # data/raw/cell_images
DOSSIER_SPLITS = RACINE / "data" / "splits"
DOSSIER_NEW = RACINE / "data" / "new"
DOSSIER_PROCESSED = RACINE / "data" / "processed"
DOSSIER_MODELS = RACINE / "models"
DOSSIER_REPORTS = RACINE / "reports"
DOSSIER_LOGS = RACINE / "logs"

# --- Classes ------------------------------------------------------------------
# Le label 1 = la classe qu'on cherche à détecter (cellule infectée).
# C'est important pour le calcul du rappel (recall) dans la porte de qualité.
CLASSES = {"Uninfected": 0, "Parasitized": 1}
NOMS_CLASSES = {v: k for k, v in CLASSES.items()}       # 0 -> "Uninfected"

# Seules ces extensions sont considérées comme des images.
# Tout le reste (ex. Thumbs.db de Windows) est ignoré.
EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg"}

# --- Identifiant patient --------------------------------------------------------
# Les noms ressemblent à : C33P1thinF_IMG_20150619_114756a_cell_179.png
#   préfixe avant "_IMG"   -> "C33P1thinF"
#   on coupe avant "thin"  -> "C33P1"
# Vérifié sur les 27 558 vrais noms : 19 variantes de suffixe existent
# (thinF, ThinF, _ThinF, thin_original, thinOriginalOlympusCX21...).
# Couper avant "thin" (sans tenir compte de la casse) les gère toutes et
# donne 200 identifiants distincts, sans collision.
_MOTIF_IMG = re.compile(r"_IMG", re.IGNORECASE)
_MOTIF_THIN = re.compile(r"thin", re.IGNORECASE)
# Format "normal" d'un identifiant : C + chiffres, éventuellement une lettre,
# éventuellement P + chiffres, éventuellement un suffixe (N, RE).
# Sert seulement à SIGNALER les noms inattendus, pas à les rejeter.
FORMAT_ATTENDU = re.compile(r"C\d+[A-Z]?(P\d+)?[A-Z]*")


def extraire_patient_id(nom_fichier: str) -> str | None:
    """Renvoie l'identifiant patient (ex. "C33P1"), ou None si le nom n'a pas de "_IMG".

    Accepte un simple nom ou un chemin complet. Le résultat est en majuscules,
    pour que "C7Nthin" et "C7NThin" donnent bien le même patient.
    """
    nom = Path(nom_fichier).name
    m = _MOTIF_IMG.search(nom)
    if m is None:
        return None
    prefixe = nom[: m.start()]                              # avant "_IMG"
    prefixe = _MOTIF_THIN.split(prefixe, maxsplit=1)[0]     # avant "thin"
    prefixe = prefixe.rstrip("_").upper()                   # sans "_" final
    return prefixe or None


def est_image(chemin: Path) -> bool:
    """Vrai si le fichier a une extension d'image (insensible à la casse)."""
    return chemin.suffix.lower() in EXTENSIONS_IMAGES


def chemin_relatif(chemin: Path) -> str:
    """Chemin relatif à la racine, avec des "/" : les CSV restent valables
    sur un autre PC, dans Docker, dans la CI ou sur Colab."""
    return Path(chemin).resolve().relative_to(RACINE).as_posix()
