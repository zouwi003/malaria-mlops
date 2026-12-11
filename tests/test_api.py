"""Tests de l'API Flask, sans démarrer de serveur (client de test de Flask).

Le journal des prédictions est redirigé vers un dossier temporaire :
les tests ne salissent pas logs/predictions.csv.
"""

import io

import pytest

import src.app as module_app
from src.config import RACINE

EXEMPLES = RACINE / "examples"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(module_app, "FICHIER_LOG", tmp_path / "predictions.csv")
    return module_app.app.test_client()


def envoyer(client, chemin):
    with open(chemin, "rb") as f:
        return client.post("/predict", data={"image": (f, chemin.name)})


def test_health_repond_200(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.get_json()["status"] == "ok"


def test_image_valide_200_avec_les_bonnes_cles(client):
    reponse = envoyer(client, EXEMPLES / "cellule_infectee.png")
    assert reponse.status_code == 200
    json = reponse.get_json()
    assert set(json) == {"prediction", "probabilite_infection", "version_modele"}
    assert json["prediction"] in {"infectee", "saine"}
    assert 0.0 <= json["probabilite_infection"] <= 1.0


def test_fichier_texte_400(client):
    assert envoyer(client, EXEMPLES / "fichier_invalide.txt").status_code == 400


def test_requete_sans_fichier_400(client):
    assert client.post("/predict", data={}).status_code == 400


def test_fichier_trop_gros_400(client):
    gros = io.BytesIO(b"0" * (6 * 1024 * 1024))        # 6 Mo > limite de 5 Mo
    assert client.post("/predict", data={"image": (gros, "gros.png")}).status_code == 400


def test_prediction_ecrite_dans_le_journal(client):
    envoyer(client, EXEMPLES / "cellule_saine.png")
    lignes = module_app.FICHIER_LOG.read_text(encoding="utf-8").strip().split("\n")
    assert lignes[0].startswith("horodatage,fichier,luminosite")
    assert "cellule_saine.png" in lignes[1]


def test_page_web_avec_mention_academique(client):
    reponse = client.get("/")
    assert reponse.status_code == 200
    assert "Projet académique" in reponse.get_data(as_text=True)
