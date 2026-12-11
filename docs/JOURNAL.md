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
