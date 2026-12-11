"""Étape 6 du pipeline : entraîner le modèle, l'évaluer et appliquer la porte de qualité.

Choix adaptés à un PC sans GPU (voir décision D1 dans docs/JOURNAL.md) :
- images lues PAR LOTS depuis le disque avec tf.data (jamais toutes en mémoire) ;
- TensorFlow limité à runtime.threads threads ;
- EarlyStopping : arrêt quand la validation ne progresse plus, meilleurs poids gardés ;
- temps de chaque epoch affiché (+ estimation dès le début de la 1re epoch).

La normalisation des pixels est faite DANS le modèle (couche Rescaling) :
l'API n'aura qu'à envoyer une image redimensionnée, sans prétraitement à recopier.

Produit : models/malaria.keras + reports/metrics.json
Lancement : python -m src.train   (ou via : dvc repro train)
"""

from __future__ import annotations

import os

# Doit être défini AVANT d'importer TensorFlow : moins de messages techniques.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    DOSSIER_MODELS,
    DOSSIER_PROCESSED,
    DOSSIER_REPORTS,
    PARAMS,
    RACINE,
)

P_MODELE = PARAMS["model"]
TAILLE = P_MODELE["img_size"]
THREADS = PARAMS["runtime"]["threads"]
SEUIL_DECISION = 0.5            # probabilité >= 0.5 -> « infectée »
LIMITE_EPOCH_S = 8 * 60         # règle de bascule vers Colab (décision D1)


# --- 1) Limiter TensorFlow au nombre de threads choisi ---------------------------
def configurer_threads(n: int) -> None:
    """intra_op = threads utilisés DANS un calcul (ex. une convolution) ;
    inter_op = nombre de calculs indépendants lancés en même temps."""
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(2)


# --- 2) Lecture des images par lots (tf.data) --------------------------------------
def charger_image(chemin: tf.Tensor, label: tf.Tensor):
    """Lit UNE image sur le disque et la redimensionne (pixels 0-255 en float32)."""
    octets = tf.io.read_file(chemin)
    image = tf.io.decode_png(octets, channels=3)
    image = tf.image.resize(image, [TAILLE, TAILLE])
    return image, label


def creer_dataset(df: pd.DataFrame, melanger: bool) -> tf.data.Dataset:
    """Construit le « tapis roulant » d'images.

    Seule la LISTE des chemins est en mémoire. Les images sont lues au fur et
    à mesure, par lots de batch_size ; prefetch prépare le lot suivant pendant
    que le modèle calcule sur le lot actuel (le CPU ne reste pas à attendre).
    """
    chemins = [str(RACINE / p) for p in df["path"]]
    ds = tf.data.Dataset.from_tensor_slices((chemins, df["label"].astype("float32").values))
    if melanger:
        # On mélange les CHEMINS (quelques Ko), pas les images : ça ne coûte rien.
        ds = ds.shuffle(len(chemins), seed=PARAMS["data"]["random_state"],
                        reshuffle_each_iteration=True)
    ds = ds.map(charger_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(P_MODELE["batch_size"]).prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.threading.private_threadpool_size = THREADS
    return ds.with_options(options)


# --- 3) Les deux architectures ------------------------------------------------------
def augmentation() -> tf.keras.Sequential:
    """Augmentation légère, active SEULEMENT pendant l'entraînement : une cellule
    retournée ou tournée reste la même cellule, le modèle apprend à l'ignorer."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.1),
    ], name="augmentation")


def creer_simple_cnn() -> tf.keras.Model:
    """Petit CNN : 4 blocs « convolution -> normalisation -> ReLU -> réduction »."""
    entree = tf.keras.Input(shape=(TAILLE, TAILLE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255)(entree)           # pixels 0-255 -> 0-1
    x = augmentation()(x)
    # Peu de filtres au début (grandes images = calcul cher), davantage à la fin.
    # (16, 32, 64, 128) demande ~3x moins de calcul que (32, 64, 128, 128) : adapté au CPU.
    for filtres in (16, 32, 64, 128):
        x = tf.keras.layers.Conv2D(filtres, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)                    # taille divisée par 2
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)                         # limite le surapprentissage
    sortie = tf.keras.layers.Dense(1, activation="sigmoid", name="probabilite_infection")(x)
    return tf.keras.Model(entree, sortie, name="simple_cnn")


def creer_mobilenet_v2() -> tuple[tf.keras.Model, tf.keras.Model]:
    """MobileNetV2 pré-entraîné sur ImageNet (transfer learning).
    Renvoie (modèle complet, base) : la base est gelée au départ."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    entree = tf.keras.Input(shape=(TAILLE, TAILLE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(entree)   # 0-255 -> [-1, 1] (format MobileNetV2)
    x = augmentation()(x)
    # training=False : les couches BatchNormalization de la base gardent leurs
    # statistiques ImageNet, même pendant le fine-tuning (plus stable).
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    sortie = tf.keras.layers.Dense(1, activation="sigmoid", name="probabilite_infection")(x)
    return tf.keras.Model(entree, sortie, name="mobilenet_v2"), base


# --- 4) Suivi du temps -----------------------------------------------------------------
class Chronometre(tf.keras.callbacks.Callback):
    """Affiche la durée de chaque epoch, et une estimation dès le début de la 1re."""

    def __init__(self, nb_lots: int, phase: str):
        super().__init__()
        self.nb_lots, self.phase = nb_lots, phase
        self.durees: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self.debut = time.perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        # Après 30 lots de la 1re epoch, on extrapole la durée totale de l'epoch.
        if not self.durees and batch == 30:
            estimation = (time.perf_counter() - self.debut) / 31 * self.nb_lots
            print(f"\n  [estimation] 1re epoch ≈ {estimation / 60:.1f} min "
                  f"(limite fixée : {LIMITE_EPOCH_S / 60:.0f} min)")

    def on_epoch_end(self, epoch, logs=None):
        duree = time.perf_counter() - self.debut
        self.durees.append(duree)
        print(f"\n  [{self.phase}] epoch {epoch + 1} terminée en {duree:.0f} s ({duree / 60:.1f} min)")
        if len(self.durees) == 1 and duree > LIMITE_EPOCH_S:
            print("ALERTE : la 1re epoch dépasse 8 minutes -> passer sur Google Colab (décision D1).")


def entrainer(modele, ds_train, ds_val, epochs, lr, nb_lots, phase):
    """Compile puis entraîne, avec EarlyStopping et chronomètre."""
    modele.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
    )
    chrono = Chronometre(nb_lots, phase)
    arret = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=P_MODELE["early_stopping_patience"],
        restore_best_weights=True, verbose=1)
    # shuffle=False : le mélange est déjà fait dans creer_dataset() (tf.data),
    # Keras n'a pas à le refaire (sinon il affiche un avertissement).
    historique = modele.fit(ds_train, validation_data=ds_val, epochs=epochs,
                            callbacks=[chrono, arret], verbose=1, shuffle=False)
    return len(historique.history["loss"]), sum(chrono.durees)


# --- 5) Évaluation sur le jeu de TEST ----------------------------------------------
def evaluer(modele, ds_test, y_vrai: np.ndarray) -> dict:
    """Calcule les métriques sur des images que le modèle n'a JAMAIS vues."""
    proba = modele.predict(ds_test, verbose=0).ravel()
    y_pred = (proba >= SEUIL_DECISION).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_vrai, y_pred)), 4),
        "precision": round(float(precision_score(y_vrai, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_vrai, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_vrai, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_vrai, proba)), 4),
        "vrais_negatifs": int(vn),
        "faux_positifs": int(fp),
        "faux_negatifs": int(fn),    # infectées ratées : l'erreur la plus grave
        "vrais_positifs": int(vp),
    }


def main() -> int:
    configurer_threads(THREADS)
    tf.keras.utils.set_random_seed(PARAMS["data"]["random_state"])   # résultats reproductibles

    jeux = {n: pd.read_csv(DOSSIER_PROCESSED / f"{n}.csv") for n in ["train", "val", "test"]}
    ds_train = creer_dataset(jeux["train"], melanger=True)
    ds_val = creer_dataset(jeux["val"], melanger=False)
    ds_test = creer_dataset(jeux["test"], melanger=False)
    nb_lots = int(np.ceil(len(jeux["train"]) / P_MODELE["batch_size"]))

    print(f"Modèle : {P_MODELE['type']} | images {TAILLE}x{TAILLE} | lots de {P_MODELE['batch_size']} "
          f"| {THREADS} threads")
    print(f"Train {len(jeux['train'])} | val {len(jeux['val'])} | test {len(jeux['test'])} images "
          f"-> {nb_lots} lots par epoch")

    if P_MODELE["type"] == "simple_cnn":
        modele = creer_simple_cnn()
        epochs_faites, duree = entrainer(modele, ds_train, ds_val, P_MODELE["epochs"],
                                         P_MODELE["learning_rate"], nb_lots, "entraînement")
    elif P_MODELE["type"] == "mobilenet_v2":
        modele, base = creer_mobilenet_v2()
        # Phase 1 : base gelée, seule la « tête » (Dense) apprend.
        epochs_faites, duree = entrainer(modele, ds_train, ds_val, P_MODELE["epochs"],
                                         P_MODELE["learning_rate"], nb_lots, "phase 1 - base gelée")
        # Phase 2 : fine-tuning court des dernières couches, avec un tout petit pas.
        base.trainable = True
        for couche in base.layers[:-P_MODELE["fine_tune_layers"]]:
            couche.trainable = False
        e2, d2 = entrainer(modele, ds_train, ds_val, P_MODELE["fine_tune_epochs"],
                           P_MODELE["fine_tune_lr"], nb_lots, "phase 2 - fine-tuning")
        epochs_faites, duree = epochs_faites + e2, duree + d2
    else:
        print(f"ERREUR : type de modèle inconnu « {P_MODELE['type']} ».")
        return 1

    # Sauvegarde du modèle (les meilleurs poids, grâce à restore_best_weights).
    DOSSIER_MODELS.mkdir(parents=True, exist_ok=True)
    modele.save(DOSSIER_MODELS / "malaria.keras")

    # Évaluation + rapport (format plat : lisible par « dvc metrics show »).
    metriques = evaluer(modele, ds_test, jeux["test"]["label"].values)
    metriques.update({
        "n_train": len(jeux["train"]),
        "n_val": len(jeux["val"]),
        "n_test": len(jeux["test"]),
        "type_modele": P_MODELE["type"],
        "img_size": TAILLE,
        "epochs_effectuees": epochs_faites,
        "duree_entrainement_min": round(duree / 60, 1),
        "date": datetime.now().isoformat(timespec="seconds"),
    })
    DOSSIER_REPORTS.mkdir(parents=True, exist_ok=True)
    (DOSSIER_REPORTS / "metrics.json").write_text(
        json.dumps(metriques, indent=2, ensure_ascii=False), encoding="utf-8")

    m = metriques
    print("\n================ RÉSULTATS SUR LE JEU DE TEST ================")
    print(f"accuracy  {m['accuracy']:.4f} | precision {m['precision']:.4f} | "
          f"recall {m['recall']:.4f} | F1 {m['f1']:.4f} | ROC AUC {m['roc_auc']:.4f}")
    print("Matrice de confusion :          prédit sain   prédit infecté")
    print(f"   vraiment sain     (0)  {m['vrais_negatifs']:>12} {m['faux_positifs']:>16}")
    print(f"   vraiment infecté  (1)  {m['faux_negatifs']:>12} {m['vrais_positifs']:>16}")
    print(f"Durée d'entraînement : {m['duree_entrainement_min']} min ({epochs_faites} epochs)")

    # --- Porte de qualité : le modèle ne passe que s'il est assez bon ----------------
    porte = PARAMS["quality_gate"]
    print("\n======================= PORTE DE QUALITÉ =======================")
    ok_recall = m["recall"] >= porte["min_recall"]
    ok_accuracy = m["accuracy"] >= porte["min_accuracy"]
    print(f"  [{'ok' if ok_recall else 'ÉCHEC'}] recall   {m['recall']:.4f} >= {porte['min_recall']}")
    print(f"  [{'ok' if ok_accuracy else 'ÉCHEC'}] accuracy {m['accuracy']:.4f} >= {porte['min_accuracy']}")
    if ok_recall and ok_accuracy:
        print("PORTE DE QUALITÉ OK : le modèle peut être déployé.")
        return 0
    print("PORTE DE QUALITÉ ÉCHOUÉE : le modèle ne doit pas être déployé.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
