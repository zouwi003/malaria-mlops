"""Étape 2 du pipeline : contrôle qualité des images.

Comme un contrôle à la réception d'une livraison : on vérifie que les
données sont utilisables AVANT de s'en servir. Si une règle bloquante
échoue, le script renvoie le code de sortie 1 et DVC arrête le pipeline.

Produit : reports/data_validation.json
Lancement : python -m src.validate_data   (ou via : dvc repro validate)
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from src.config import (
    CLASSES,
    DOSSIER_RAW,
    DOSSIER_REPORTS,
    FORMAT_ATTENDU,
    est_image,
    extraire_patient_id,
)

# Plage "raisonnable" de dimensions pour une image de cellule (en pixels).
DIMENSION_MIN = 16
DIMENSION_MAX = 1024
# Écart maximal autorisé entre les deux classes (10 %).
DESEQUILIBRE_MAX = 0.10
# Nombre maximal d'exemples de fichiers problématiques affichés à l'écran.
NB_EXEMPLES = 5


def valider_dossier(dossier: Path) -> tuple[dict, dict[str, list[str]]]:
    """Contrôle toutes les images du dossier.

    Renvoie (rapport, problemes) :
    - rapport : les compteurs et le statut (écrit dans le JSON) ;
    - problemes : pour chaque type de problème, la liste des fichiers concernés.
    """
    problemes: dict[str, list[str]] = defaultdict(list)
    par_classe = {classe: 0 for classe in CLASSES}
    empreintes: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)
    patients: set[str] = set()
    largeurs, hauteurs = [], []
    nb_ignores = 0

    classes_presentes = [c for c in CLASSES if (dossier / c).is_dir()]

    for classe in classes_presentes:
        fichiers = sorted((dossier / classe).iterdir())
        for f in tqdm(fichiers, desc=f"Contrôle {classe}", unit="img"):
            if not f.is_file():
                continue
            if not est_image(f):
                nb_ignores += 1                       # ex. Thumbs.db
                continue

            par_classe[classe] += 1
            contenu = f.read_bytes()                  # lu une seule fois
            nom = f.relative_to(dossier).as_posix()   # ex. "Parasitized/C33P1..._cell_1.png"

            if len(contenu) == 0:
                problemes["vides"].append(nom)
                continue

            # Empreinte MD5 : deux fichiers identiques ont la même empreinte.
            pid = extraire_patient_id(f.name)
            empreintes[hashlib.md5(contenu).hexdigest()].append((nom, classe, pid))

            # Identifiant patient (nécessaire au découpage par patient).
            if pid is None:
                problemes["sans_patient"].append(nom)
            else:
                patients.add(pid)
                if not FORMAT_ATTENDU.fullmatch(pid):
                    problemes["patient_format_inattendu"].append(nom)

            # Lisibilité : load() décode vraiment l'image (détecte les fichiers tronqués).
            try:
                with Image.open(io.BytesIO(contenu)) as img:
                    img.load()
                    mode, (largeur, hauteur) = img.mode, img.size
            # Erreurs que Pillow lève pour un fichier abîmé ou qui n'est pas une image.
            # On ne met PAS "except Exception" : un bug de notre code serait caché.
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                problemes["illisibles"].append(nom)
                continue

            if mode != "RGB":
                problemes["non_rgb"].append(f"{nom} (mode {mode})")
            if not (DIMENSION_MIN <= largeur <= DIMENSION_MAX
                    and DIMENSION_MIN <= hauteur <= DIMENSION_MAX):
                problemes["hors_dimensions"].append(f"{nom} ({largeur}x{hauteur})")
            largeurs.append(largeur)
            hauteurs.append(hauteur)

    # Doublons : même empreinte MD5 pour plusieurs fichiers.
    nb_doublons = 0
    nb_doublons_classes = 0       # même image rangée dans les 2 classes
    nb_doublons_patients = 0      # même image chez 2 patients différents
    for groupe in empreintes.values():
        if len(groupe) > 1:
            nb_doublons += len(groupe) - 1
            problemes["doublons"].append(" = ".join(chemin for chemin, _, _ in groupe))
            if len({classe for _, classe, _ in groupe}) > 1:
                nb_doublons_classes += 1
            if len({pid for _, _, pid in groupe}) > 1:
                nb_doublons_patients += 1

    total = sum(par_classe.values())
    n_max = max(par_classe.values()) if total else 0
    desequilibre = (n_max - min(par_classe.values())) / n_max if n_max else 1.0

    # Règles BLOQUANTES : si une seule échoue, on arrête le pipeline.
    regles = {
        "deux_classes_presentes": len(classes_presentes) == len(CLASSES),
        "aucun_fichier_vide": not problemes["vides"],
        "toutes_lisibles": not problemes["illisibles"],
        "toutes_rgb": not problemes["non_rgb"],
        "dimensions_raisonnables": not problemes["hors_dimensions"],
        "desequilibre_inferieur_10pct": desequilibre < DESEQUILIBRE_MAX,
        "toutes_avec_patient": not problemes["sans_patient"],
    }

    # Format "plat" (clé -> nombre) : lisible par "dvc metrics show".
    rapport = {
        "statut": "OK" if all(regles.values()) else "ECHEC",
        "nb_images": total,
        "nb_parasitized": par_classe["Parasitized"],
        "nb_uninfected": par_classe["Uninfected"],
        "nb_fichiers_ignores": nb_ignores,
        "nb_vides": len(problemes["vides"]),
        "nb_illisibles": len(problemes["illisibles"]),
        "nb_non_rgb": len(problemes["non_rgb"]),
        "nb_hors_dimensions": len(problemes["hors_dimensions"]),
        "nb_doublons": nb_doublons,
        "nb_doublons_classes_differentes": nb_doublons_classes,
        "nb_doublons_patients_differents": nb_doublons_patients,
        "nb_patients": len(patients),
        "nb_sans_patient": len(problemes["sans_patient"]),
        "nb_patient_format_inattendu": len(problemes["patient_format_inattendu"]),
        "desequilibre": round(desequilibre, 4),
        "largeur_min": min(largeurs, default=0),
        "largeur_max": max(largeurs, default=0),
        "hauteur_min": min(hauteurs, default=0),
        "hauteur_max": max(hauteurs, default=0),
        **{f"regle_{nom}": int(ok) for nom, ok in regles.items()},
    }
    return rapport, problemes


def afficher(rapport: dict, problemes: dict[str, list[str]]) -> None:
    """Affiche un bilan lisible dans la console."""
    print("\n=========== VALIDATION DES DONNÉES ===========")
    print(f"Images             : {rapport['nb_images']} "
          f"(Parasitized {rapport['nb_parasitized']}, Uninfected {rapport['nb_uninfected']})")
    print(f"Fichiers ignorés   : {rapport['nb_fichiers_ignores']} (pas des images, ex. Thumbs.db)")
    print(f"Patients           : {rapport['nb_patients']}")
    print(f"Dimensions         : largeur {rapport['largeur_min']}-{rapport['largeur_max']} px, "
          f"hauteur {rapport['hauteur_min']}-{rapport['hauteur_max']} px")
    print(f"Déséquilibre       : {rapport['desequilibre']:.1%} (max {DESEQUILIBRE_MAX:.0%})")

    print("\nRègles bloquantes :")
    for cle, valeur in rapport.items():
        if cle.startswith("regle_"):
            print(f"  [{'ok' if valeur else 'ÉCHEC'}] {cle[len('regle_'):]}")

    # Avertissements : signalés, mais ne bloquent pas le pipeline.
    if rapport["nb_doublons"]:
        print(f"\nAVERTISSEMENT : {rapport['nb_doublons']} doublon(s) MD5 "
              f"({rapport['nb_doublons_classes_differentes']} entre classes différentes, "
              f"{rapport['nb_doublons_patients_differents']} entre patients différents).")
    if rapport["nb_patient_format_inattendu"]:
        print(f"AVERTISSEMENT : {rapport['nb_patient_format_inattendu']} nom(s) "
              "avec un identifiant patient de format inattendu.")

    for type_probleme, fichiers in problemes.items():
        if fichiers:
            print(f"\nExemples [{type_probleme}] :")
            for f in fichiers[:NB_EXEMPLES]:
                print(f"  - {f}")


def main() -> int:
    rapport, problemes = valider_dossier(DOSSIER_RAW)
    afficher(rapport, problemes)

    DOSSIER_REPORTS.mkdir(parents=True, exist_ok=True)
    sortie = DOSSIER_REPORTS / "data_validation.json"
    sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapport écrit dans {sortie.name}")

    if rapport["statut"] != "OK":
        print("VALIDATION ÉCHOUÉE : corriger les données avant de continuer.")
        return 1
    print("VALIDATION OK : les données peuvent être utilisées.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
