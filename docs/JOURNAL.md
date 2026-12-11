# Journal de bord — malaria-mlops

## Décisions importantes

### D1 — Entraînement en local, Google Colab en secours (2026-12-11)

**Contexte :** PC portable avec Intel i5-1135G7 (4 cœurs / 8 threads) et 8 Go de RAM, dont 4,8 Go donnés à WSL (+ 4 Go de swap). La carte graphique est une Intel Iris Xe : **pas de GPU NVIDIA**, donc TensorFlow ne peut utiliser que le CPU.

**Décision :** on entraîne **en local** ; Google Colab (GPU gratuit) est gardé **en secours seulement**.

**Justification :**
- Tout le pipeline (`dvc repro`) tourne sur la même machine que le reste du projet : c'est plus simple à montrer et à reproduire.
- Pas de dépendance à un service extérieur ni à une connexion internet pendant l'entraînement.
- On réduit la charge pour que ça tienne sur le CPU : images 96×96 au lieu de 128×128, lots de 32, arrêt anticipé (patience 3), fine-tuning court de MobileNetV2 (3 epochs, 20 couches), lecture des images par lots depuis le disque (`tf.data`) pour ne jamais tout charger en mémoire.
- Cache DVC en mode lien (hardlink/symlink) pour ne pas stocker deux fois les ~27 000 images.

**Critère de bascule vers Colab :** si la première epoch du premier entraînement complet dépasse **8 minutes**, ou si l'entraînement plante par **manque de mémoire**.

**Précautions avant chaque entraînement complet :** fermer Docker Desktop et le navigateur, brancher le PC sur secteur.

---

## Séance 1 — Mise en place (2026-12-11)

**Objectif :** préparer l'atelier : arborescence, dépendances, paramètres, Git, DVC et dépôt GitHub.

**Ce qu'on a fait :**
- Arborescence complète du projet créée (`mkdir -p`, `touch src/__init__.py`).
- Dépendances séparées en deux listes : API (légère) et développement (complète).
- Environnement virtuel `venv` créé et dépendances installées.
- `params.yaml` écrit avec des valeurs adaptées à un PC sans GPU (décision D1) ; `dvc.yaml` écrit avec les 7 étapes en commentaire.
- `.gitignore`, `.dockerignore`, squelette du `README.md`.
- `git init -b main`, `dvc init`, cache DVC en mode lien.
- Dépôt GitHub `malaria-mlops` créé (public) et premier push via SSH.

**Fichiers créés/modifiés :**
- `requirements.txt` → dépendances de l'API (flask, pillow, numpy, pyyaml, ai-edge-litert) ; c'est ce que Docker installera.
- `requirements-dev.txt` → `-r requirements.txt` + tensorflow, pandas, scikit-learn, tqdm, dvc, pytest, ruff.
- `params.yaml` → tous les réglages (données, dérive, modèle, porte de qualité, export, surveillance, runtime).
- `dvc.yaml` → plan du pipeline `download → validate → split → make_drift → assemble → train → export` (étapes commentées, `stages: {}`).
- `.gitignore` → exclut venv, données, modèles, logs, secrets.
- `.dockerignore` → exclut du build Docker tout sauf ce que l'API utilise (garde `malaria.tflite` et `metrics.json`).
- `README.md` → squelette + mention « projet académique ».
- `.dvc/config` → `cache.type = "hardlink,symlink"`.
- `CAHIER_DES_CHARGES.md` → section 2 complétée (matériel, WSL, décision D1) + capture S1-00.
- `docs/GLOSSAIRE.md` → ~35 termes définis.
- `docs/JOURNAL.md` → ce journal.

**Commandes clés :**
- `mkdir -p dossier/sous-dossier` → crée des dossiers (et leurs parents).
- `python3 -m venv venv` puis `source venv/bin/activate` → crée et active l'environnement isolé.
- `pip install -r requirements-dev.txt` → installe toutes les dépendances de la liste.
- `git init -b main` → crée le dépôt Git avec la branche `main`.
- `dvc init` → active DVC dans le dépôt.
- `dvc config cache.type "hardlink,symlink"` → relie les données au cache sans les copier.
- `ssh -T git@github.com` → teste l'authentification SSH à GitHub.
- `git add .` / `git commit -m` / `git remote add origin` / `git push -u origin main` → premier envoi sur GitHub.

**Résultats :**
- Python 3.12.3, DVC 3.67.1, Git 2.43.0.
- 1er commit `bc78d48` : 15 fichiers suivis par Git ; `venv/` correctement ignoré.
- WSL : 4,8 Go de RAM, 8 threads.

**Captures :** S1-00_config_wsl.png, S1-01_creation_dossiers.png, S1-02_arborescence.png, S1-03_venv_dependances.png, S1-04_git_dvc_init.png, S1-05_params_dvc_yaml.png, S1-06_github_depot.png

**Problèmes rencontrés et solutions :**
- Message « command 'python' not found » avant l'activation du venv : hors venv, Ubuntu ne connaît que `python3`. Solution : activer le venv (`source venv/bin/activate`).
- Confusion sur le nom de la distribution WSL : `wsl.exe -l -v` a montré deux distributions, `Ubuntu-24.04` (celle du projet) et `Ubuntu` (non utilisée). Le cahier des charges a été corrigé. Leçon : toujours vérifier dans quelle distribution et dans quel dossier on travaille (jamais dans `/mnt/c`).
- PC sans GPU NVIDIA et 8 Go de RAM : paramètres réduits (images 96×96, lots de 32, early stopping) et Colab gardé en secours (décision D1).

**🎤 À dire en présentation :**
- « La première séance a servi à poser les fondations : une arborescence claire, un environnement Python isolé et deux outils de versionnage. »
- « Git versionne le code et les paramètres ; DVC versionne les données et les modèles, trop lourds pour Git. »
- « Tous les réglages sont centralisés dans params.yaml : DVC sait ainsi quelles étapes relancer quand une valeur change. »
- « J'ai séparé les dépendances : l'API n'utilise qu'un runtime léger, TensorFlow ne sert qu'à l'entraînement. L'image Docker sera donc plus petite. »
- « Mon PC n'a pas de GPU : j'ai adapté les paramètres (images 96×96, lots de 32) et fixé une règle claire de bascule vers Colab. »
- « Le cache DVC utilise des liens physiques, pour ne pas stocker deux fois les 27 000 images. »

**Questions possibles du jury :**
- *Pourquoi ne pas mettre les images dans Git ?* → Git est fait pour de petits fichiers texte ; des centaines de Mo d'images le rendraient très lent. DVC les stocke à part, et Git ne garde que leurs empreintes.
- *Pourquoi deux fichiers requirements ?* → L'image Docker n'a besoin que de servir le modèle : sans TensorFlow, elle est beaucoup plus légère et démarre plus vite.
- *À quoi sert params.yaml si on pourrait écrire les valeurs dans le code ?* → Un seul endroit pour tout régler, et DVC détecte les changements pour relancer seulement les étapes concernées (et `dvc params diff` permet de comparer deux expériences).

---

## Séance 2 — Données : téléchargement, validation, découpage par patient (2026-12-11)

**Objectif :** récupérer les images, vérifier leur qualité et les découper par patient, le tout piloté par DVC.

**Ce qu'on a fait :**
- Analyse des vrais noms de fichiers AVANT d'écrire le code (lecture du seul « sommaire » du zip, 4 Mo sur 353 Mo) : 19 variantes de suffixe trouvées (`thinF`, `_ThinF`, `thin_original`, `thinOriginalOlympusCX21`…).
- Écriture de `config.py`, `download_data.py`, `validate_data.py`, `split_data.py`.
- Tests sur une copie du projet avec de fausses images : déséquilibre, fichier vide, image tronquée → la validation échoue bien (code 1) ; données correctes → OK.
- Activation des étapes `download`, `validate`, `split` dans `dvc.yaml` ; exécution avec `dvc repro`.
- Correction du `.gitignore` (règle `/data/` remplacée par `data/**/*.png` et `data/**/*.csv`) pour que les `.gitignore` écrits par DVC soient committés.

**Fichiers créés/modifiés :**
- `src/config.py` → lecture de `params.yaml`, chemins, classes (Uninfected = 0, Parasitized = 1), `extraire_patient_id()`.
- `src/download_data.py` → téléchargement avec barre de progression, décompression, pas de retéléchargement si les données sont là.
- `src/validate_data.py` → 7 règles bloquantes + doublons MD5 en avertissement ; écrit `reports/data_validation.json` ; code de sortie 1 si échec.
- `src/split_data.py` → découpage par patient avec `StratifiedGroupKFold` ; vérifie l'absence de patient partagé ; écrit `data/splits/*.csv`.
- `dvc.yaml` → 3 étapes actives ; `download` ne dépend pas de `config.py` (éviter de retélécharger 350 Mo pour rien).
- `.gitignore` → voir ci-dessus.
- `dvc.lock` → créé par DVC (empreintes de toutes les entrées/sorties).
- `data/.gitignore`, `data/raw/.gitignore` → écrits par DVC.

**Commandes clés :**
- `dvc repro download` → lance seulement l'étape de téléchargement (et ce qui la précède).
- `dvc repro` → lance toutes les étapes qui ne sont pas à jour.
- `dvc repro -f -s split` → `-f` force la relance, `-s` lance uniquement cette étape.
- `dvc dag` → dessine le graphe des étapes.
- `dvc status` → dit si le pipeline est à jour.

**Résultats :**
- 27 558 images (13 779 par classe), déséquilibre 0 %, 2 fichiers ignorés (Thumbs.db), 0 vide, 0 illisible, 0 non RGB, 0 doublon.
- 200 patients, aucun nom au format inattendu. Dimensions : 46–394 px de large, 40–385 px de haut.
- Découpage : train 18 289 (66,4 %, 133 patients), val 3 030 (11,0 %, 22), test 3 545 (12,9 %, 25), production_pool 2 694 (9,8 %, 20) ; ~50 % d'infectées dans chaque jeu ; **0 patient partagé** sur les 6 paires.
- Cache DVC en hardlink : chaque image a 2 liens physiques → 391 Mo stockés une seule fois.

**Captures :** S2-01_telechargement.png, S2-02_dossier_images.png, S2-03_exemples_cellules.png, S2-04_validation.png, S2-05_split_patients.png, S2-06_dvc_dag.png, S2-07_gitignore_dvc.png

**Problèmes rencontrés et solutions :**
- Noms de fichiers très variés (19 formats) → règle « préfixe avant `_IMG`, coupé avant `thin`, en majuscules », vérifiée sur les 27 558 vrais noms : 200 patients, aucune collision (ex. `C47P8` photographié avec 2 microscopes → bien regroupé).
- pandas 3 : `groupby().apply()` retire la colonne de regroupement → remplacé par `pd.concat` de tirages par classe.
- `ruff` a signalé `except Exception` (cacherait nos propres bugs) → remplacé par les erreurs précises de Pillow.
- `.gitignore` avec `/data/` aurait caché les `.gitignore` écrits par DVC → règle remplacée.
- Proportions val/test (11 % et 12,9 %) inférieures aux 15 % demandés : normal, on découpe des patients de tailles très différentes (65 à 702 images).
- Relancer `python -m src.split_data` directement échouerait : les CSV sont reliés au cache (hardlink) et protégés en lecture seule → utiliser `dvc repro -f`.

**🎤 À dire en présentation :**
- « Les données viennent du NIH : 27 558 images de cellules, parfaitement équilibrées entre infectées et saines. »
- « Avant tout entraînement, une étape de validation contrôle 7 règles ; si l'une échoue, le pipeline s'arrête grâce au code de sortie 1. »
- « Le découpage se fait par patient et non par image : sinon le modèle reconnaîtrait le patient au lieu du parasite, et le score de test serait faussement bon. »
- « J'ai extrait l'identifiant patient du nom de fichier, après avoir analysé les 19 formats de noms réels : on obtient 200 patients, et je vérifie automatiquement qu'aucun n'est dans deux jeux. »
- « 10 % des patients sont mis de côté pour simuler la production : ils ne servent jamais à l'entraînement. »
- « Grâce à la graine 42 et à DVC, relancer le pipeline redonne exactement le même découpage. »

**Questions possibles du jury :**
- *Pourquoi vos jeux de validation et de test ne font-ils pas exactement 15 % ?* → On découpe des patients entiers, qui ont entre 65 et 702 images ; impossible de tomber pile. L'important est qu'aucun patient ne soit partagé et que la proportion d'infectées reste ~50 %.
- *Comment savez-vous que l'identifiant patient est fiable ?* → Testé sur les 27 558 vrais noms : 200 identifiants, aucune collision, aucun format inattendu (compté dans le rapport de validation).
- *Que se passe-t-il si une image est corrompue ?* → La règle « toutes_lisibles » échoue, le script renvoie le code 1 et DVC arrête le pipeline avant le découpage (testé).
