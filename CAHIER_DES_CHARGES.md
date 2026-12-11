# CAHIER DES CHARGES — malaria-mlops

Détection du paludisme sur images de cellules sanguines · Projet MLOps

## 0. Règles de travail pour Claude Code (à respecter strictement)

1. **Travailler une séance à la fois.** Ne jamais commencer la séance suivante sans que l'utilisateur écrive « séance suivante ».
2. **Points de capture 📸 :** quand une étape porte le symbole 📸, ARRÊTE-TOI. Donne à l'utilisateur la ou les commandes exactes à taper **lui-même** dans le terminal de VS Code, ce qui doit être visible à l'écran et le nom du fichier de capture. Puis ATTENDS « capture faite » (ou le résultat collé) avant de continuer.
3. **Qui fait quoi :** Claude Code **écrit et modifie les fichiers**. L'utilisateur **exécute lui-même** les commandes de démonstration (création de dossiers, venv, `git`, `dvc`, `pytest`, `curl`, `docker`, entraînements). Pour vérifier son propre code, Claude Code peut lancer des commandes rapides (lint, import, petits tests) en le signalant.
4. **Langue :** commentaires, messages console, README et messages de commit en **français**.
5. **Style des sorties console :** clair et pédagogique, inspiré du projet du professeur. Exemples : `VALIDATION OK : les données peuvent être utilisées.`, `PORTE DE QUALITÉ OK : le modèle peut être déployé.`, `ALERTE : dérive détectée sur luminosite -> réentraîner le modèle.`
6. **Ne jamais committer** les images, les CSV de données, les modèles (`.keras`, `.tflite`) ni les secrets.
7. **Ne pas modifier `params.yaml`** sans l'annoncer clairement.
8. À la fin de chaque séance : donner les commandes de commit (+ `dvc push` si `dvc.lock` a changé) et le message de commit proposé.
9. En cas d'erreur, expliquer la cause en termes simples avant de corriger.

## 1. Contexte et objectif

Le diagnostic du paludisme repose sur l'examen au microscope de frottis sanguins : un technicien cherche des globules rouges infectés par le parasite *Plasmodium*. Dans beaucoup de centres de santé (Niger, Afrique de l'Ouest), il manque de personnel qualifié pour ce travail.

**Objectif :** construire un modèle qui classe une image de cellule en **infectée (Parasitized)** ou **saine (Uninfected)**, et surtout **toute la chaîne MLOps** qui permet de le livrer, de le surveiller et de le mettre à jour.

Ce projet reprend l'architecture du projet du professeur (`lung-tumor-mlops` : pipeline DVC → API → tests → Git/DVC → CI → Docker → CD → monitoring) et l'adapte à des **images**.

⚠️ Projet académique : ce n'est PAS un dispositif médical. Cette mention doit apparaître dans le README et sur la page web.

## 2. Environnement et contraintes

| Élément | Valeur |
|---|---|
| Système | Windows + Ubuntu 24.04 (WSL 2), VS Code connecté à WSL. Distribution WSL du projet : **`Ubuntu-24.04`** (vérifié avec `wsl.exe -l -v` ; une autre distribution nommée « Ubuntu » existe sur le PC mais n'est pas utilisée), utilisateur `nanazou` |
| Dossier du projet | `~/projets/malaria-mlops` (jamais dans `/mnt/c`) |
| Python | 3.12, environnement virtuel `venv/` |
| Outils | Git, DVC 3.x, Docker Desktop (intégration WSL) |
| Comptes | GitHub (code, CI/CD, Release du modèle, ghcr.io). DagsHub abandonné : création de comptes fermée (voir 2.2) |
| Matériel | Intel i5-1135G7 (4 cœurs / 8 threads), 8 Go de RAM, Intel Iris Xe (**pas de GPU NVIDIA → entraînement sur CPU uniquement**), ~127 Go libres |
| Configuration WSL | `.wslconfig` côté Windows : 4,8 Go de mémoire, 4 Go de swap, 8 threads (vérifié avec `free -h` et `nproc`) |
| Ports | API sur **5000** (le port 8080 est occupé côté Windows) |

### 2.1 Décision : entraînement en local, Google Colab en secours

**Décision :** on entraîne **en local** sur le CPU. Google Colab sert **uniquement de solution de secours**.

**Adaptations au PC (dans `params.yaml`) :**

| Paramètre | Valeur | Raison |
|---|---|---|
| `model.img_size` | 96 (au lieu de 128) | ~1,8× moins de pixels par image → calcul et mémoire réduits |
| `model.batch_size` | 32 (au lieu de 64) | Moins d'images en mémoire à la fois |
| `model.early_stopping_patience` | 3 | Arrêt si la validation ne s'améliore plus pendant 3 epochs |
| `model.fine_tune_epochs` | 3 | Fine-tuning de MobileNetV2 court |
| `model.fine_tune_lr` | 0.00001 | Petit pas d'apprentissage pour ne pas abîmer les poids pré-entraînés |
| `model.fine_tune_layers` | 20 (au lieu de 30) | Moins de couches dégelées → moins de calcul |
| `runtime.threads` | 8 | Nombre de threads CPU donnés à TensorFlow |

**Exigences pour `train.py` :**
- lecture des images **par lots depuis le disque** avec `tf.data` (jamais toutes en mémoire), avec `prefetch` ;
- `EarlyStopping` avec `restore_best_weights=True` ;
- TensorFlow limité à `runtime.threads` threads ;
- affichage du temps de chaque epoch ;
- `mobilenet_v2` : base gelée d'abord, puis fine-tuning court seulement.

**DVC :** après `dvc init`, cache en mode lien (`dvc config cache.type "hardlink,symlink"`) pour ne pas dupliquer les images sur le disque.

**Règle de bascule vers Colab :** pendant le premier entraînement complet, si **la première epoch dépasse 8 minutes** ou si **l'entraînement plante par manque de mémoire**, on s'arrête et on passe sur Google Colab. Le notebook fera `git clone`, `dvc pull`, `dvc repro`, `dvc push`, `git push`, avec les tokens lus depuis les **Secrets Colab** (jamais écrits dans le notebook).

**Avant chaque entraînement complet :** fermer Docker Desktop et le navigateur, brancher le PC sur secteur.

### 2.2 Décision : stockage DVC local + GitHub Release (DagsHub indisponible)

**Constat (séance 5) :** DagsHub affiche « Registration is closed » : impossible de créer un compte, donc pas de stockage DVC en ligne.

**Décision :**
1. **Stockage DVC local**, comme dans l'énoncé du professeur : `dvc remote add -d stockage ~/dvc-storage`.
2. **CI** : comme GitHub n'a pas accès à ce dossier, elle rejoue le pipeline **en mode mini** (`max_per_class: 100`, 2 epochs) pour vérifier que le code fonctionne, **sans porte de qualité** sur ce mini-modèle ; puis `pytest` et `docker build`. La porte de qualité du vrai modèle est vérifiée sur le `reports/metrics.json` committé (issu du vrai entraînement).
3. **CD** sur tag `v*` : télécharge `models/malaria.tflite` depuis la **GitHub Release** du tag, vérifie que son **MD5 correspond à celui de `dvc.lock`** (sinon échec), puis construit et publie l'image sur ghcr.io.

**Limite assumée :** `~/dvc-storage` est sur le même disque que le projet : ce n'est pas une sauvegarde contre une panne du PC. La Release GitHub garde une copie en ligne du modèle déployé.

## 3. Données

- **Source :** NIH Malaria Cell Images — `https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip`
- Environ 27 560 images PNG, 2 dossiers : `Parasitized/` et `Uninfected/`.
- L'archive contient aussi des fichiers parasites (`Thumbs.db`) : ils doivent être ignorés par la validation.
- **Identifiant patient :** le nom des fichiers contient un identifiant de lame ou de patient avant `_IMG` (ex. `C33P1thinF_IMG_..._cell_179.png`). Claude Code doit écrire une fonction d'extraction robuste (préfixe avant `_IMG`, sans le suffixe `thinF`/`ThinF` ni les `_` finaux, insensible à la casse), **vérifier sur les vraies données** le nombre de patients obtenus et signaler tout nom de fichier qui ne suit pas ce format.

## 4. Architecture

### 4.1 Pipeline DVC

```
download → validate → split → make_drift → assemble → train → export
```

| Étape | Rôle | Produit |
|---|---|---|
| download | Télécharge et décompresse les images | `data/raw/cell_images/` |
| validate | Contrôle qualité des images | `reports/data_validation.json` |
| split | Découpe **par patient** : réserve de production (10 %) + train/val/test | `data/splits/{train,val,test,production_pool}.csv` |
| make_drift | Simule un « nouveau microscope » sur la réserve (images plus sombres et floues) | `data/new/production_batch/` + CSV |
| assemble | Construit les jeux finaux ; si `include_production: true`, ajoute le lot de production (découpé par patient) | `data/processed/{train,val,test}.csv` |
| train | Entraînement + métriques + **porte de qualité** | `models/malaria.keras`, `reports/metrics.json` |
| export | Conversion TFLite + vérification de la perte de précision | `models/malaria.tflite`, `reports/export_metrics.json` |

La réserve de production n'est **jamais** utilisée pour l'entraînement de base : cela évite toute fuite de données.

### 4.2 Service

- API **Flask** + page web d'upload (`templates/index.html`).
- Le modèle servi est **`malaria.tflite`** (runtime léger : paquet `ai-edge-litert` ; repli sur `tensorflow-cpu` si indisponible).
- Chaque prédiction est enregistrée dans `logs/predictions.csv`.

### 4.3 Stockage et automatisation

- **Git → GitHub :** code, `params.yaml`, `dvc.yaml`, `dvc.lock`, métriques JSON.
- **DVC → stockage local `~/dvc-storage` :** images, CSV de données, modèles (DagsHub indisponible, voir 2.2).
- **GitHub Release** (une par tag `v*`) : contient `malaria.tflite`, le modèle à déployer.
- **CI (GitHub Actions)** à chaque push/PR : rejoue le pipeline en **mode mini** (`max_per_class: 100`, 2 epochs, porte de qualité désactivée pour ce mini-modèle) → `pytest` → `docker build`. La porte de qualité du vrai modèle est testée sur le `reports/metrics.json` committé. Pas de réentraînement complet en CI (trop long sur CPU).
- **CD** sur tag `v*` : téléchargement de `malaria.tflite` depuis la Release du tag → **vérification du MD5 avec `dvc.lock`** → build → publication sur `ghcr.io/<utilisateur>/malaria-mlops`.

### 4.4 Arborescence cible

```
malaria-mlops/
├── .github/
│   ├── workflows/ci.yml
│   ├── workflows/cd.yml
│   └── pull_request_template.md
├── data/
│   ├── raw/                  # DVC
│   ├── splits/               # DVC
│   ├── new/                  # DVC
│   └── processed/            # DVC
├── docs/
│   └── captures/             # captures d'écran du rapport (committées)
├── examples/                 # cellule_infectee.png, cellule_saine.png, fichier_invalide.txt
├── logs/                     # ignoré par Git
├── models/                   # DVC
├── reports/                  # JSON de métriques (Git)
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── download_data.py
│   ├── validate_data.py
│   ├── split_data.py
│   ├── make_drift.py
│   ├── assemble_data.py
│   ├── train.py
│   ├── export_tflite.py
│   ├── predict.py
│   ├── app.py
│   └── monitor.py
├── templates/index.html
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_api.py
├── CLAUDE.md
├── CAHIER_DES_CHARGES.md
├── README.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── dvc.yaml
├── params.yaml
├── requirements.txt          # dépendances de l'API (image Docker)
└── requirements-dev.txt      # + tensorflow, dvc, pytest, ruff
```

## 5. Paramètres (`params.yaml`)

```yaml
data:
  url: https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip
  raw_dir: data/raw/cell_images
  max_per_class: null          # null = toutes les images ; ex. 300 = mode rapide
  production_pool_size: 0.10   # part des patients réservée à la simulation de production
  val_size: 0.15
  test_size: 0.15
  include_production: false    # true = réentraînement avec le lot de production
  random_state: 42

drift:
  n_images: 600
  brightness_factor: 0.6       # < 1 = plus sombre
  blur_radius: 1.5

model:
  type: simple_cnn             # simple_cnn ou mobilenet_v2
  img_size: 128
  batch_size: 64
  epochs: 10
  learning_rate: 0.001
  fine_tune_layers: 30         # utilisé seulement par mobilenet_v2

quality_gate:
  min_recall: 0.95             # rappel minimum sur les cellules infectées
  min_accuracy: 0.94

export:
  quantization: float16        # float16 ou int8
  max_accuracy_drop: 0.01

monitoring:
  drift_threshold: 0.5         # écart en écarts-types (σ)
  reference_sample: 1000
```

## 6. Exigences par module

**config.py** — Lit `params.yaml`, définit les chemins et les classes (`Uninfected` = 0, `Parasitized` = 1), contient la fonction d'extraction de l'identifiant patient.

**download_data.py** — Télécharge l'archive avec une barre de progression, la décompresse dans `data/raw/`, ne retélécharge pas si les données sont déjà là, affiche le nombre d'images par classe.

**validate_data.py** — Contrôle : présence des 2 classes, images lisibles, mode RGB, dimensions dans une plage raisonnable, aucun fichier vide, doublons détectés par empreinte MD5, déséquilibre des classes inférieur à 10 %. Les fichiers non images sont ignorés et comptés. Écrit `reports/data_validation.json`. **Code de sortie 1** si une règle bloquante échoue.

**split_data.py** — Groupes par patient (`GroupShuffleSplit` ou équivalent). Réserve d'abord `production_pool`, puis découpe train/val/test. Respecte `max_per_class`. Colonnes : `path, label, patient_id`. Affiche les effectifs et **vérifie qu'aucun patient n'apparaît dans deux jeux** (sinon code de sortie 1).

**make_drift.py** — Prend `n_images` dans `production_pool.csv`, applique l'assombrissement et le flou, enregistre dans `data/new/production_batch/<classe>/` et écrit `production_batch.csv`.

**assemble_data.py** — Copie les splits de base vers `data/processed/`. Si `include_production: true`, découpe le lot de production par patient et l'ajoute aux trois jeux.

**train.py** — Deux architectures : `simple_cnn` (petit CNN) et `mobilenet_v2` (transfer learning ImageNet, puis fine-tuning des `fine_tune_layers` dernières couches). Normalisation et augmentation légère (rotations, retournements). Évaluation sur le **test** : accuracy, precision, recall, F1, ROC AUC, matrice de confusion (VN, FP, FN, VP), effectifs, type de modèle, date. Écrit `reports/metrics.json` (format plat, lisible par `dvc metrics`). Affiche la porte de qualité : **code de sortie 1 si elle échoue**.

**export_tflite.py** — Conversion avec la quantification choisie. Réévalue le modèle TFLite sur le test, compare avec le modèle Keras, écrit `reports/export_metrics.json` (taille en Mo avant/après, accuracy avant/après, perte). Code de sortie 1 si la perte dépasse `max_accuracy_drop`.

**predict.py** — Charge le `.tflite` une seule fois. Fonction `predire(image)` → `{"prediction": "infectee" | "saine", "probabilite_infection": float, "version_modele": str}`.

**app.py** — Routes :

| Route | Méthode | Rôle |
|---|---|---|
| `/` | GET | Page d'upload |
| `/health` | GET | `{"status": "ok", "modele": ...}` |
| `/predict` | POST | Image (multipart, champ `image`) → prédiction JSON ; **400** si fichier absent, illisible, pas une image ou trop gros (> 5 Mo) |
| `/metrics` | GET | Compteurs : total, infectee, saine, erreurs |

Chaque prédiction est ajoutée à `logs/predictions.csv` : horodatage, nom du fichier, luminosité, contraste, netteté, ratio rouge/bleu, prédiction, probabilité.

**templates/index.html** — Formulaire d'upload, aperçu de l'image, résultat sur fond rouge (infectée) ou vert (saine) avec la probabilité, mention « projet académique ».

**monitor.py** — Calcule pour chaque image : luminosité moyenne, contraste (écart-type), netteté (variance du Laplacien), ratio rouge/bleu. Référence : `reference_sample` images de train (graine fixe). Accepte un dossier, un CSV de lot ou `logs/predictions.csv`. Affiche un tableau `variable | moy. ref | moy. prod | écart (σ) | statut` et une ALERTE si un écart dépasse le seuil. Écrit `reports/drift_report.json`.

**Tests (au minimum 10)** :

- `test_data.py` : colonnes des CSV, labels dans {0, 1}, **aucun patient partagé entre jeux**, la validation détecte une image corrompue.
- `test_model.py` : porte de qualité respectée, métriques entre 0 et 1, perte TFLite sous le seuil.
- `test_api.py` : `/health` répond 200, image valide → 200 avec les bonnes clés, fichier texte → 400, requête sans fichier → 400.

**Dockerfile** — `python:3.12-slim`, installe uniquement `requirements.txt`, copie `src/`, `templates/`, `params.yaml`, `models/malaria.tflite` et `reports/metrics.json`, expose le port 5000. **Ne réentraîne pas** : le modèle testé est le modèle déployé.

## 7. Plan de réalisation et captures

> Toutes les captures vont dans `docs/captures/`. Format du nom : `S<séance>-<numéro>_<sujet>.png`.

### Séance 1 — Mise en place

**Tâches :** donner les commandes de création de l'arborescence (`mkdir -p ...`, `touch src/__init__.py`) ; écrire `requirements.txt`, `requirements-dev.txt`, `params.yaml`, `dvc.yaml` (étapes non codées commentées), `.gitignore`, `.dockerignore`, `README.md` (squelette) ; commandes utilisateur : venv, activation, `pip install -r requirements-dev.txt`, `git init`, `dvc init` ; créer le dépôt GitHub `malaria-mlops` et faire le premier push.

| Capture | Ce qui doit être visible |
|---|---|
| S1-00_config_wsl.png | Configuration WSL : `.wslconfig`, `free -h` et `nproc` |
| S1-01_creation_dossiers.png | Terminal VS Code : les commandes `mkdir` exécutées |
| S1-02_arborescence.png | Sortie de `tree -L 2 -a -I venv` + explorateur VS Code |
| S1-03_venv_dependances.png | `(venv)` dans l'invite, `python --version`, `dvc --version` |
| S1-04_git_dvc_init.png | Sorties de `git init` et `dvc init` |
| S1-05_params_dvc_yaml.png | `params.yaml` ouvert dans VS Code |
| S1-06_github_depot.png | Page GitHub du dépôt après le premier push |

**Acceptation :** dépôt sur GitHub, `dvc --version` répond, cadre « WSL: Ubuntu-24.04 » visible. **Commit :** `Initialisation du projet : arborescence, paramètres, Git et DVC`

### Séance 2 — Données

**Tâches :** `config.py`, `download_data.py`, `validate_data.py`, `split_data.py` ; activer les étapes `download`, `validate`, `split` dans `dvc.yaml`.

| Capture | Ce qui doit être visible |
|---|---|
| S2-01_telechargement.png | `dvc repro download` : progression + nombre d'images par classe |
| S2-02_dossier_images.png | Explorateur : `Parasitized/` et `Uninfected/` |
| S2-03_exemples_cellules.png | 2 ou 3 images de chaque classe côte à côte |
| S2-04_validation.png | Sortie de la validation : `VALIDATION OK` |
| S2-05_split_patients.png | Effectifs train/val/test/production + « aucun patient partagé » |
| S2-06_dvc_dag.png | Sortie de `dvc dag` |
| S2-07_gitignore_dvc.png | `data/raw/.gitignore` créé par DVC + `git status` sans les images |

**Acceptation :** `dvc repro` réussit, aucun patient dans deux jeux. **Commit :** `Pipeline données : téléchargement, validation, split par patient`

### Séance 3 — Modèle

**Tâches :** `make_drift.py`, `assemble_data.py`, `train.py` ; étapes `make_drift`, `assemble`, `train`. Test d'abord avec `max_per_class: 300`, puis entraînement complet (`simple_cnn`).

| Capture | Ce qui doit être visible |
|---|---|
| S3-01_entrainement_rapide.png | Entraînement en mode rapide (epochs + métriques) |
| S3-02_entrainement_complet.png | Fin de l'entraînement complet : métriques + `PORTE DE QUALITÉ OK` |
| S3-03_metrics_json.png | `reports/metrics.json` ouvert |
| S3-04_dvc_metrics_show.png | Sortie de `dvc metrics show` |
| S3-05_porte_qualite_echec.png | Démo : `min_recall: 0.999` → `PORTE DE QUALITÉ ÉCHOUÉE` (puis remise à 0.95) |
| S3-06_dvc_repro_skip.png | Second `dvc repro` : « didn't change, skipping » |

**Acceptation :** rappel ≥ 0.95 et accuracy ≥ 0.94 sur le test. **Commit :** `Entraînement du modèle simple_cnn avec porte de qualité`

### Séance 4 — Export et API

**Tâches :** `export_tflite.py` (étape `export`), `predict.py`, `app.py`, `templates/index.html`, fichiers dans `examples/`.

| Capture | Ce qui doit être visible |
|---|---|
| S4-01_export_tflite.png | Tailles avant/après + perte de précision |
| S4-02_api_demarrage.png | `python -m src.app` : serveur sur le port 5000 |
| S4-03_page_web_infectee.png | Navigateur : image infectée → résultat rouge |
| S4-04_page_web_saine.png | Navigateur : image saine → résultat vert |
| S4-05_curl_predict.png | `curl` sur `/predict` avec les 2 images d'exemple |
| S4-06_curl_erreur_400.png | `curl` avec `fichier_invalide.txt` → code 400 |
| S4-07_health_metrics.png | `curl /health` et `curl /metrics` |
| S4-08_log_predictions.png | `logs/predictions.csv` ouvert |

**Commit :** `Export TFLite et API Flask avec page d'upload`

### Séance 5 — Tests et stockage DVC

**Tâches :** les 3 fichiers de tests ; configurer le stockage DVC local (`dvc remote add -d stockage ~/dvc-storage`), `dvc push`. (DagsHub abandonné : voir 2.2.)

| Capture | Ce qui doit être visible |
|---|---|
| S5-01_pytest_vert.png | `pytest -v` : tous les tests passent |
| S5-03_dvc_remote.png | `dvc remote list` + `cat .dvc/config` |
| S5-04_dvc_push.png | Sortie de `dvc push` |
| S5-05_dvc_storage.png | Contenu de `~/dvc-storage` (dossiers nommés par empreinte) + taille (`du -sh`) |
| S5-06_github_dvc_lock.png | `dvc.lock` sur GitHub (empreintes, pas les fichiers) |

**Commit :** `Tests automatisés et stockage DVC local`

### Séance 6 — Travail en équipe et CI

**Tâches :** `ci.yml` (pipeline en mode mini + `pytest` + `docker build`), `pull_request_template.md` ; branche `feature/mobilenet` (`type: mobilenet_v2`), `dvc repro`, comparaison, Pull Request.

| Capture | Ce qui doit être visible |
|---|---|
| S6-02_ci_verte_main.png | Onglet Actions : CI verte sur `main` |
| S6-03_branche.png | `git checkout -b feature/mobilenet` + barre d'état VS Code |
| S6-04_params_metrics_diff.png | `dvc params diff` et `dvc metrics diff` |
| S6-05_pull_request.png | Formulaire de la PR rempli avec le `metrics diff` |
| S6-06_pr_checks.png | « All checks have passed » |
| S6-07_files_changed.png | Onglet Files changed (`params.yaml`, `dvc.lock`, `metrics.json`) |
| S6-08_pr_merged.png | Badge « Merged » |
| S6-09_git_log_graph.png | `git log --oneline --graph` après le `git pull` |

**Commit :** `Modèle : MobileNetV2 (transfer learning)`

### Séance 7 — Docker et CD

**Tâches :** `Dockerfile`, `cd.yml` ; installation de `gh` (GitHub CLI) ; tag `v1.0.0` + GitHub Release contenant `malaria.tflite` (`gh release create`).

| Capture | Ce qui doit être visible |
|---|---|
| S7-01_docker_build.png | Sortie de `docker build -t malaria-api:1.0 .` |
| S7-02_docker_run.png | `docker run` + `docker ps` |
| S7-03_docker_curl.png | `curl /predict` sur le conteneur |
| S7-04_tag_push.png | `git tag -a v1.0.0` + `git push origin v1.0.0` |
| S7-04b_github_release.png | Page de la GitHub Release v1.0.0 avec `malaria.tflite` en pièce jointe |
| S7-04c_cd_md5.png | Log de la CD : « MD5 conforme à dvc.lock » |
| S7-05_cd_verte.png | Onglet Actions : CD verte |
| S7-06_package_public.png | Page du package ghcr.io avec le badge Public |
| S7-07_docker_pull_prod.png | `docker pull` + `docker run` de l'image publiée + `curl` |

**Tag :** `v1.0.0`

### Séance 8 — Surveillance, dérive et réentraînement

**Tâches :** `monitor.py` ; branche `feature/reentrainement-derive`, `include_production: true`, PR #2, tag `v1.1.0`, retour arrière.

| Capture | Ce qui doit être visible |
|---|---|
| S8-01_images_derive.png | Image originale et version « nouveau microscope » côte à côte |
| S8-02_monitor_alerte.png | Tableau de `monitor.py` avec DÉRIVE et ALERTE |
| S8-03_monitor_ok.png | `monitor.py` sur des images normales : tout est « ok » |
| S8-04_reentrainement.png | `dvc repro` qui relance les étapes concernées |
| S8-05_metrics_diff_derive.png | `dvc params diff` + `dvc metrics diff` |
| S8-06_pr2_merged.png | PR #2 fusionnée |
| S8-07_v110_package.png | Package avec les tags 1.0.0, 1.1.0 et latest |
| S8-08_retour_v100.png | `git checkout v1.0.0` + `dvc checkout` + nombre d'images |
| S8-09_retour_main.png | `git checkout main` + `dvc checkout` + nombre d'images |

**Tag :** `v1.1.0`

### Séance 9 — Finalisation

**Tâches :** README complet (contexte, schéma de l'architecture, commandes, tableau des résultats, écarts justifiés avec l'énoncé, limites, mention « projet académique »), intégration des captures clés, vérification depuis un clone propre.

| Capture | Ce qui doit être visible |
|---|---|
| S9-01_clone_propre.png | `git clone` + `dvc pull` + `pytest` vert dans un dossier neuf |
| S9-02_readme_github.png | README affiché sur GitHub |

## 8. Écarts justifiés par rapport au projet du professeur

À expliquer dans le README :

1. **Vraies données (images)** au lieu de données synthétiques générées.
2. **Étape `split` par patient** ajoutée, pour éviter une fuite de données.
3. **Étape `export` TFLite** ajoutée, pour un modèle léger utilisable sur le terrain.
4. **Stockage DVC local, comme l'énoncé** (DagsHub prévu au départ, mais création de comptes fermée). Conséquence : le modèle déployé est publié dans une **GitHub Release**, et la CD vérifie son MD5 contre `dvc.lock`.
5. **La CI ne réentraîne pas le vrai modèle** (27 000 images sur un runner CPU = trop long, et pas de stockage en ligne pour `dvc pull`) : elle rejoue le pipeline en **mode mini** pour tester le code, et la porte de qualité est vérifiée sur le `metrics.json` committé.
6. **Dérive simulée** par un changement de microscope (images plus sombres et floues) au lieu d'un changement de population de patients.

## 9. Livrables

- Lien du dépôt GitHub `malaria-mlops`
- Nom de l'image publiée : `ghcr.io/<utilisateur>/malaria-mlops:1.1.0`
- Dossier `docs/captures/` complet
- README final
