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

### D2 — Stockage DVC local + GitHub Release, au lieu de DagsHub (2026-12-11, séance 5)

**Contexte :** le plan prévoyait DagsHub comme stockage DVC en ligne (pour que la CI puisse faire `dvc pull`). Au moment de créer le compte : « Registration is closed — New accounts cannot be created at this time ».

**Décision :**
1. Stockage DVC **local** `~/dvc-storage`, exactement comme dans l'énoncé du professeur.
2. **CI** : rejoue le pipeline en **mode mini** (100 images par classe, 2 epochs) pour vérifier que le code fonctionne de bout en bout, sans porte de qualité sur ce mini-modèle ; puis `pytest` et `docker build`. La porte de qualité du vrai modèle est testée sur le `reports/metrics.json` committé.
3. **CD** (tag `v*`) : télécharge `malaria.tflite` depuis la **GitHub Release** du tag, vérifie que son **MD5 est celui de `dvc.lock`**, puis construit et publie l'image Docker.

**Justification :**
- Aucun service tiers supplémentaire : GitHub suffit (code, CI/CD, Release, registre d'images).
- Le MD5 de `dvc.lock` garantit que l'image publiée contient **exactement** le modèle entraîné et testé (traçabilité DVC conservée).
- La CI teste toujours tout le code (pipeline, tests, Docker), seulement sur un petit échantillon.

**Limites assumées :** `~/dvc-storage` est sur le même disque que le projet (pas une sauvegarde en cas de panne) ; la CI ne peut pas refaire le vrai entraînement ; un autre PC ne peut pas faire `dvc pull` sans copie du dossier de stockage.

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

---

## Séance 3 — Modèle : dérive simulée, assemblage, entraînement et porte de qualité (2026-12-11)

**Objectif :** entraîner un CNN sur CPU, l'évaluer sur des patients jamais vus et bloquer automatiquement un modèle insuffisant.

**Ce qu'on a fait :**
- Écriture de `make_drift.py`, `assemble_data.py`, `train.py`, `porte_qualite.py` ; activation de 3 nouvelles étapes DVC (6 sur 7).
- Tests sur une copie avec de fausses images : `simple_cnn`, `mobilenet_v2` (2 phases) et `include_production: true` fonctionnent.
- CNN allégé (16-32-64-128 filtres au lieu de 32-64-128-128) : ~2x plus rapide.
- Essai rapide (`max_per_class: 300`) : la chaîne fonctionne, la porte de qualité bloque le modèle (attendu).
- Entraînement complet en local : porte de qualité franchie.
- Démonstration de la porte qui échoue (`min_recall: 0.999`), puis retour à 0.95.
- Second `dvc repro` : toutes les étapes sautées.

**Fichiers créés/modifiés :**
- `src/make_drift.py` → 600 images de la réserve de production, assombries (×0,6) et floutées (rayon 1,5) ; `data/new/production_batch.csv`.
- `src/assemble_data.py` → `data/processed/{train,val,test}.csv` ; ajoute le lot de production découpé par patient si `include_production: true`.
- `src/train.py` → `tf.data` par lots + `prefetch`, 8 threads, augmentation, `EarlyStopping(restore_best_weights=True)`, chronomètre par epoch (+ alerte 8 min), `simple_cnn` / `mobilenet_v2`, métriques sur le test, porte de qualité.
- `src/porte_qualite.py` → revérifie la porte à partir de `metrics.json`, sans réentraîner (démonstration + future CI).
- `src/split_data.py` → garde-fou : pas plus de plis que de patients.
- `dvc.yaml` → étapes `make_drift`, `assemble`, `train`.
- `reports/metrics.json` → métriques du modèle (dans Git).

**Commandes clés :**
- `dvc repro` → relance seulement ce qui a changé (ici : split, make_drift, assemble, train après le changement de `max_per_class`).
- `dvc metrics show` → tableau des métriques ; `dvc metrics show reports/metrics.json` → un seul fichier.
- `python -m src.porte_qualite ; echo "code de sortie : $?"` → vérifie la porte et affiche le code de sortie.
- `sed -i 's/ancien/nouveau/' fichier` → remplace un texte dans un fichier.
- `dvc status` → montre que DVC détecte un paramètre modifié.

**Résultats :**
- Essai rapide (600 images) : accuracy 0,573, rappel 0,784 → porte ÉCHOUÉE (attendu, trop peu de données) ; 9 epochs, 0,7 min.
- **Entraînement complet `simple_cnn`** (18 289 images train, 3 545 test, 25 patients de test) :
  accuracy **0,9704**, rappel **0,9583**, précision 0,9837, F1 0,9708, ROC AUC 0,9934.
  Matrice de confusion : VN 1 692, FP 29, FN 76, VP 1 748.
- Durée : **21,4 min pour 10 epochs** (~2 min/epoch) → bien sous la limite de 8 min/epoch : pas besoin de Colab (décision D1 validée).
- Modèle `malaria.keras` : 1,3 Mo.
- Second `dvc repro` : 6 étapes « didn't change, skipping » → 0 s au lieu de ~22 min.

**Captures :** S3-01_entrainement_rapide.png, S3-01b_entrainement_rapide_resultats.png, S3-02_entrainement_complet.png, S3-03_metrics_json.png, S3-04_dvc_metrics_show.png, S3-05_porte_qualite_echec.png, S3-06_dvc_repro_skip.png

**Problèmes rencontrés et solutions :**
- Première version du CNN trop lente (~0,6 s par lot, ~6 min/epoch estimées) → filtres réduits, ~2 min/epoch réelles.
- Avertissement Keras `shuffle=True was passed` → `shuffle=False` dans `fit()` (le mélange est déjà fait par `tf.data`).
- Messages `oneDNN` et `cuInit: CUDA error` : sans gravité, TensorFlow cherche un GPU NVIDIA absent et travaille sur CPU.
- Démontrer la porte en changeant `min_recall` aurait relancé 21 min d'entraînement (le seuil est un paramètre de l'étape `train`) → script `porte_qualite.py` qui revérifie sans réentraîner.
- Modifier `train.py` après l'entraînement relancerait l'étape : on a évité de le toucher une fois le modèle entraîné.

**🎤 À dire en présentation :**
- « Le modèle est un petit CNN de 1,3 Mo, entraîné en 21 minutes sur le processeur de mon PC portable, sans GPU. »
- « Les images sont lues par lots depuis le disque avec tf.data : la mémoire ne contient jamais tout le jeu de données. »
- « Sur 3 545 images de 25 patients jamais vus, il atteint 97 % d'accuracy et 95,8 % de rappel. »
- « Une porte de qualité bloque automatiquement tout modèle sous 95 % de rappel ou 94 % d'accuracy : je l'ai montré avec un essai sur 600 images, et avec un seuil volontairement impossible. »
- « Le rappel est la métrique clé : rater une cellule infectée est plus grave qu'une fausse alerte. Notre modèle rate encore 76 cellules sur 1 824 : c'est la piste d'amélioration. »
- « Grâce à DVC, relancer le pipeline sans changement prend zéro seconde : chaque étape est sautée. »

**Questions possibles du jury :**
- *Pourquoi le rappel plutôt que l'accuracy ?* → Un faux négatif = un patient infecté renvoyé chez lui sans traitement. Une fausse alerte = un contrôle supplémentaire. Le rappel mesure directement les infectés trouvés.
- *Votre rappel (0,958) est juste au-dessus du seuil : est-ce solide ?* → C'est juste. Pistes : MobileNetV2 (séance 6), plus d'epochs (l'EarlyStopping ne s'est pas déclenché), ou un seuil de décision plus bas que 0,5 pour trouver plus d'infectées au prix de quelques fausses alertes.
- *Pourquoi ne pas avoir utilisé Colab ?* → Règle fixée à l'avance : passer sur Colab si une epoch dépassait 8 minutes. Mesuré : ~2 minutes. Tout reste donc reproductible sur une seule machine.

---

## Séance 4 — Export TFLite et API Flask avec page d'upload (2026-12-11)

**Objectif :** transformer le modèle en service utilisable : format léger (TFLite), API web, page d'upload, journal des prédictions.

**Ce qu'on a fait :**
- `export_tflite.py` + étape DVC `export` (les 7 étapes du pipeline sont actives).
- `predict.py` (chargement unique du modèle), `app.py` (4 routes), `templates/index.html`.
- `examples/` : 2 vraies cellules du jeu de test + un fichier texte invalide.
- Tests avec le client de test Flask (4 réponses 200, 4 erreurs 400), puis démonstration réelle : navigateur + `curl`.

**Fichiers créés/modifiés :**
- `src/export_tflite.py` → conversion float16 (via SavedModel), réévaluation Keras vs TFLite sur le test, `reports/export_metrics.json`, code 1 si la perte > 0,01.
- `src/predict.py` → `predire(image)` et `caracteristiques_image(image)` (luminosité, contraste, netteté, ratio rouge/bleu) ; runtime `ai-edge-litert`, repli sur TensorFlow.
- `src/app.py` → `/`, `/health`, `/predict`, `/metrics` ; 400 si fichier absent, vide, pas une image ou > 5 Mo ; journal `logs/predictions.csv` (chemin modifiable par variable d'environnement, pour les tests).
- `templates/index.html` → upload, aperçu, résultat rouge/vert, mention « projet académique » ; aucune ressource externe.
- `examples/cellule_infectee.png` (patient C70P31, test), `examples/cellule_saine.png` (patient C219, test), `examples/fichier_invalide.txt`.
- `dvc.yaml` → étape `export`.

**Commandes clés :**
- `dvc repro` → ne relance que `export` (tout le reste est à jour).
- `python -m src.app` → démarre l'API sur le port 5000.
- `curl -F "image=@fichier" http://localhost:5000/predict` → envoie une image à l'API.
- `curl -i ...` → affiche aussi le code HTTP de la réponse.
- `curl http://localhost:5000/health` et `/metrics` → état du service et compteurs.

**Résultats :**
- Export : 1,271 Mo → **0,205 Mo (−84 %)** ; accuracy 0,9704 et rappel 0,9583 **identiques** ; même prédiction sur 100 % des 3 545 images de test (écart de probabilité max 0,0022) ; ~30 s.
- `predict.py` : 97,2 % de bonnes réponses sur 600 images de test avec la préparation Pillow de l'API ; **3,3 ms par image**.
- API : `cellule_infectee.png` → infectee (0,966) ; `cellule_saine.png` → saine (0,005) ; fichier texte → 400 ; version servie `simple_cnn-1063d62a`.

**Captures :** S4-01_export_tflite.png, S4-02_api_demarrage.png, S4-03_page_web_infectee.png, S4-04_page_web_saine.png, S4-05_curl_predict.png, S4-06_curl_erreur_400.png, S4-07_health_metrics.png, S4-08_log_predictions.png

**Problèmes rencontrés et solutions :**
- Conversion TFLite refusée : `'tf.StatelessRandomUniformV2' op is neither a custom op nor a flex op`. Cause : les couches d'augmentation (RandomFlip, RandomRotation) contiennent des opérations aléatoires non supportées par TFLite. Solution : reconstruire le modèle sans la couche d'augmentation (mêmes poids) avant la conversion ; `train.py` inchangé, donc pas de réentraînement.
- Flask renvoie 413 pour un fichier trop gros ; le cahier des charges demande 400 → gestionnaire d'erreur dédié.
- Avertissement Flask « development server » : normal pour une démonstration ; pour une vraie production on utiliserait un serveur comme gunicorn (à discuter en séance 7).

**🎤 À dire en présentation :**
- « Le modèle est converti en TFLite avec une quantification float16 : il passe de 1,27 Mo à 0,2 Mo, sans perdre un seul point d'accuracy. »
- « L'export est lui aussi contrôlé : il réévalue le modèle sur le jeu de test et refuse la conversion si la précision baisse de plus d'un point. »
- « L'API Flask n'utilise pas TensorFlow mais un petit runtime, ai-edge-litert : une prédiction prend environ 3 millisecondes. »
- « L'API refuse proprement les mauvaises entrées avec un code 400 : fichier absent, vide, trop gros ou qui n'est pas une image. »
- « Chaque prédiction est journalisée avec 4 mesures de l'image : c'est ce qui permettra de détecter une dérive en séance 8. »

**Questions possibles du jury :**
- *Pourquoi TFLite plutôt que le modèle Keras dans l'API ?* → Pas besoin de TensorFlow (500 Mo) dans le conteneur, modèle 6 fois plus petit, utilisable sur des machines modestes de terrain ; et on a vérifié qu'il donne exactement les mêmes réponses.
- *Comment savez-vous que la page web et l'entraînement préparent l'image de la même façon ?* → La normalisation est dans le modèle lui-même ; l'API ne fait que redimensionner. Vérifié : 97,2 % de bonnes réponses avec la préparation de l'API, comme à l'entraînement.
- *Que se passe-t-il si on envoie un PDF renommé en .png ?* → L'API n'utilise pas l'extension : elle essaie d'ouvrir le fichier comme image ; s'il est illisible → 400.

---

## Séance 5 — Tests automatisés et stockage DVC (2026-12-11)

**Objectif :** pouvoir vérifier tout le projet en une commande, et mettre une copie des données et modèles hors du cache de travail.

**Ce qu'on a fait :**
- 3 fichiers de tests (20 fonctions, 33 exécutions grâce à `parametrize`) + `pytest.ini`.
- DagsHub abandonné (création de comptes fermée) → décision D2 : stockage DVC local, CI en mode mini, CD via GitHub Release + MD5.
- `dvc remote add -d stockage ~/dvc-storage`, `dvc push`, vérification `dvc status -c`.

**Fichiers créés/modifiés :**
- `pytest.ini` → dossier des tests + racine du projet dans le chemin Python.
- `tests/test_data.py` → colonnes, labels, aucun patient partagé (splits et jeux finaux), extraction patient (6 cas), validation OK / image corrompue détectée.
- `tests/test_model.py` → porte de qualité, métriques entre 0 et 1, matrice de confusion cohérente, perte TFLite, exemples bien classés.
- `tests/test_api.py` → `/health` 200, image 200 + clés, texte 400, sans fichier 400, > 5 Mo 400, journalisation, page web.
- `.dvc/config` → remote `stockage` par défaut.
- `CAHIER_DES_CHARGES.md`, `docs/GLOSSAIRE.md`, `docs/JOURNAL.md` → décision D2.

**Commandes clés :**
- `pytest -v` → lance tous les tests en affichant chacun.
- `dvc remote add -d stockage ~/dvc-storage` → déclare le stockage DVC par défaut.
- `dvc push` → copie le cache vers le stockage.
- `dvc status -c` → compare cache et stockage (« in sync »).
- `du -sh ~/dvc-storage` → taille du stockage.

**Résultats :**
- **33 tests passés en ~1,2 s.**
- Stockage : **408 Mo** dans `~/dvc-storage`, synchronisé avec le cache.
- `dvc.lock` sur GitHub : empreintes seulement (ex. `data/raw/cell_images` : 27 560 fichiers, 351 Mo — 27 558 images + 2 Thumbs.db, ignorés par la validation mais présents dans le dossier).

**Captures :** S5-01_pytest_vert.png, S5-03_dvc_remote.png, S5-04_dvc_push.png, S5-05_dvc_storage.png, S5-06_github_dvc_lock.png

**Problèmes rencontrés et solutions :**
- DagsHub : « Registration is closed » → stockage local (comme l'énoncé du prof) + GitHub Release pour le modèle déployé (décision D2).
- Les tests de l'API ne doivent pas écrire dans le vrai journal → `monkeypatch` redirige `FICHIER_LOG` vers un dossier temporaire.

**🎤 À dire en présentation :**
- « 33 tests automatiques vérifient en une seconde les données, le modèle et l'API. »
- « Le test le plus important vérifie qu'aucun patient n'est dans deux jeux : c'est notre garde-fou contre la fuite de données. »
- « Les tests vérifient aussi que le code refuse ce qui doit être refusé : image corrompue, fichier texte, fichier trop gros. »
- « DagsHub ayant fermé les inscriptions, j'ai utilisé un stockage DVC local comme dans l'énoncé, et prévu une GitHub Release pour le modèle déployé, vérifiée par son empreinte MD5. »

**Questions possibles du jury :**
- *Pourquoi tester qu'une image corrompue fait échouer la validation ?* → Un contrôle qui ne détecte rien ne sert à rien : on vérifie que le garde-fou se déclenche vraiment.
- *Votre stockage DVC est sur le même disque : à quoi sert-il ?* → Il sépare une copie de référence du cache de travail et montre le mécanisme push/pull ; ce n'est pas une sauvegarde contre une panne (limite assumée). Le modèle déployé, lui, est aussi dans la Release GitHub.

---

## Séance 6 — CI et travail en équipe : expérience MobileNetV2 (2026-12-11)

**Objectif :** automatiser les vérifications à chaque push (CI) et tester une nouvelle idée sur une branche, comparée chiffres à l'appui, sans risquer `main`.

**Ce qu'on a fait :**
- `ci.yml` : pipeline DVC complet en mode mini, porte de qualité du vrai modèle, `pytest`, `docker build` (si Dockerfile).
- Simulation locale de la CI (clone propre) avant de l'envoyer : verte.
- CI verte sur `main` dès la 1re exécution.
- Branche `feature/mobilenet` : `type: mobilenet_v2`, `epochs: 5` → entraînement complet → **porte de qualité ÉCHOUÉE** → expérience committée sur la branche, PR ouverte, CI rouge, PR fermée sans fusion. `main` garde `simple_cnn`.

**Fichiers créés/modifiés :**
- `.github/workflows/ci.yml` → la CI.
- `.github/pull_request_template.md` → modèle de PR (paramètres, métriques, cases à cocher).
- `tests/test_model.py` → test des exemples sauté en CI (`MODE_CI_MINI=1`, le .tflite y est un mini-modèle).
- Sur la branche seulement : `params.yaml`, `reports/metrics.json` (MobileNetV2).

**Commandes clés :**
- `git checkout -b feature/mobilenet` → crée une branche et bascule dessus.
- `dvc params diff main` / `dvc metrics diff main` → compare paramètres et métriques avec `main` (`--md` pour la PR).
- `git push -u origin feature/mobilenet` → envoie la branche.
- `git log --oneline --graph --all` → dessine l'historique des branches.

**Résultats :**
- CI sur `main` : verte (1re exécution ~10-15 min, ensuite plus rapide grâce aux caches). Simulation locale : pipeline mini ~5 min, 32 tests passés + 1 sauté.
- MobileNetV2 (5 + 3 epochs, 26,1 min) : accuracy **0,9419** (−0,0285), rappel **0,9397** (−0,0186, sous le seuil 0,95), précision 0,947, ROC AUC 0,9839 ; FN 110 (+34), FP 96 (+67).
- simple_cnn reste le modèle de production (rappel 0,9583, accuracy 0,9704).

**Captures :** S6-02_ci_verte_main.png, S6-04_params_metrics_diff.png, S6-09_git_log_graph.png, S6-ERR01_mobilenet_porte_echec.png, S6-ERR02_test_porte_local.png (+ PR : S6-05, S6-06_pr_checks_echec, S6-07, S6-08_pr_fermee si faites)

**Problèmes rencontrés et solutions :**
- MobileNetV2 moins bon que le petit CNN : pré-entraîné sur ImageNet (photos 224×224) très différent de nos cellules 96×96 ; base gelée + fine-tuning court insuffisants. Décision : ne pas fusionner.
- Commit oublié sur la branche → en revenant sur `main`, Git a emporté les modifications non committées (pytest a échoué : « Rappel insuffisant »). Correction : retour sur la branche, commit, push, retour sur `main`.
- En CI, impossible de faire `dvc pull` (décision D2) → mode mini + restauration de `params.yaml` et `reports/` avant la porte de qualité et les tests.

**🎤 À dire en présentation :**
- « À chaque push, GitHub rejoue tout le pipeline sur un petit échantillon, lance les 33 tests et vérifie la porte de qualité : la CI est l'arbitre automatique. »
- « J'ai testé MobileNetV2 sur une branche séparée : main n'a jamais été touché. »
- « dvc metrics diff montre qu'il rate 34 cellules infectées de plus : le rappel passe sous 95 %. »
- « La porte de qualité a refusé ce modèle en local, et la CI l'a refusé sur la Pull Request : on l'a fermée sans fusionner. »
- « Le modèle le plus gros n'est pas forcément le meilleur : notre petit CNN, appris spécifiquement sur ces cellules, fait mieux. »

**Questions possibles du jury :**
- *Pourquoi MobileNetV2 fait-il moins bien ?* → Images très différentes d'ImageNet et plus petites (96 px) ; base gelée et fine-tuning de 3 epochs sur 20 couches trop courts. Pistes : 128 px, plus de couches dégelées, plus d'epochs (coûteux sur CPU).
- *Votre CI réentraîne-t-elle le modèle ?* → Non : pas de stockage en ligne et un runner CPU. Elle rejoue le pipeline en mode mini (test du code) et vérifie la qualité sur les métriques committées du vrai modèle.
- *À quoi sert une PR si vous êtes seul ?* → Tracer la décision (paramètres, métriques, discussion), et faire valider par la CI avant toute fusion dans main.

## Séance 7 — Docker et déploiement continu (CD) vers ghcr.io (2026-12-11)
**Objectif :** emballer l'API dans une image Docker et la publier automatiquement à chaque version (tag `v*`).

**Ce qu'on a fait :**
- Écrit un `Dockerfile` léger (python:3.12-slim, runtime TFLite seulement, utilisateur non-root `api`) et un `.dockerignore`.
- Construit et testé l'image en local (`docker build`, `docker run`, `curl`).
- Écrit le workflow `cd.yml` : déclenché par un tag `v*`, il télécharge le modèle depuis la Release GitHub, vérifie son MD5 contre `dvc.lock`, construit l'image, la teste (/health), puis la publie sur ghcr.io.
- Créé le tag `v1.0.0` et la Release « v1.0.0 - simple_cnn » (avec `malaria.tflite`) via `gh`.
- Corrigé le refus « denied » de ghcr.io, puis relancé le CD (vert). Rendu l'image publique et testée depuis le registre.

**Fichiers créés/modifiés :**
- `Dockerfile` → recette de l'image de l'API.
- `.dockerignore` → ce qu'on n'envoie pas dans l'image (données, venv, .git…).
- `.github/workflows/cd.yml` → déploiement continu sur tag.

**Commandes clés :**
- `docker build -t malaria-api .` → construire l'image à partir du Dockerfile.
- `docker run -d --rm -p 5000:5000 <image>` → lancer le conteneur en arrière-plan, port 5000 relié.
- `git tag v1.0.0 && git push origin v1.0.0` → marquer une version et déclencher le CD.
- `gh release create v1.0.0 models/malaria.tflite ...` → publier le modèle dans une Release GitHub.
- `gh run rerun <id> --failed` / `gh run watch` → relancer le job échoué / le suivre en direct.

**Résultats :**
- Image de 396 Mo ; API OK dans le conteneur (`simple_cnn-1063d62a`).
- MD5 du modèle téléchargé = MD5 de `dvc.lock` (1063d62a3c4ca886782bb597fef63c37).
- Image publiée : `ghcr.io/zouwi003/malaria-mlops:1.0.0` et `:latest` (digest sha256:182a9fa4…).
- Test de l'image publiée : cellule infectée → « infectee », probabilité 0,966.

**Captures :** S7-01_docker_build.png, S7-02_docker_run.png, S7-03_docker_curl.png, S7-04_tag_push.png, S7-04b_github_release.png, S7-05_cd_vert.png, S7-06_package_public.png, S7-07_docker_pull_run.png.

**Problèmes rencontrés et solutions :**
- La Release a été créée ~20 s après le tag : le CD réessaie le téléchargement (20 essais × 30 s) au lieu d'échouer. Il a réussi au 2ᵉ essai.
- `docker push` refusé (« error from registry: denied ») : les workflows du dépôt étaient en lecture seule. Solution : Settings → Actions → Workflow permissions → « Read and write », puis `gh run rerun --failed`. Pas besoin de nouveau tag.

**🎤 À dire en présentation :**
- Docker emballe l'API, le modèle TFLite et ses dépendances dans une image qui tourne pareil partout.
- L'image est légère car elle ne contient pas TensorFlow, seulement le runtime TFLite.
- Le déploiement est déclenché par un tag de version : `v1.0.0` donne l'image `1.0.0`.
- Comme on n'a pas de stockage DVC en ligne, le modèle passe par une Release GitHub. Le CD vérifie son MD5 contre `dvc.lock` : on est sûr de déployer exactement le modèle testé.
- Avant de publier, le CD lance le conteneur et vérifie que l'API répond.

**Questions possibles du jury :**
- *Pourquoi vérifier le MD5 ?* → Pour garantir que le modèle déployé est exactement celui entraîné, évalué et enregistré dans `dvc.lock`, pas un autre fichier.
- *Différence entre CI et CD ?* → La CI vérifie chaque push (lint, pipeline mini, tests). Le CD livre une version (image publiée) seulement quand on crée un tag.
- *Comment revenir à une ancienne version ?* → Chaque version a son image taguée sur ghcr.io : il suffit de relancer `ghcr.io/zouwi003/malaria-mlops:<ancienne version>`.

## Séance 8 — Surveillance, dérive et réentraînement (2026-12-12)
**Objectif :** détecter la dérive des données en production, réentraîner, et ne déployer que si le nouveau modèle passe la porte de qualité.

**Ce qu'on a fait :**
- `monitor.py` : compare 4 caractéristiques d'image (luminosité, contraste, netteté, ratio rouge/bleu) entre 1000 images du train et un lot à surveiller ; alerte au-delà de 0,5σ.
- `montrer_derive.py` : image avant/après du « nouveau microscope ».
- Branche `feature/reentrainement-derive` avec `include_production: true`, puis `dvc repro`.
- Porte de qualité échouée → PR ouverte, refusée par la CI, fermée sans fusion. v1.0.0 reste en production.
- Retour sur main + `dvc checkout --force` : données et modèle de v1.0.0 restaurés.

**Fichiers créés/modifiés :**
- `src/monitor.py` → surveillance de la dérive.
- `src/montrer_derive.py` → image de comparaison pour la présentation.
- `params.yaml` (sur la branche seulement) → `include_production: true`.
- `docs/RAPPORT_PRESENTATION.md` → plan des diapositives.

**Commandes clés :**
- `python -m src.monitor <dossier|csv>` → mesurer la dérive.
- `dvc params diff main` / `dvc metrics diff main` → comparer réglages et résultats avec main.
- `gh pr create` / `gh pr checks --watch` / `gh pr close` → ouvrir, suivre, fermer la PR.
- `dvc checkout --force` → remettre les données et modèles correspondant au `dvc.lock` du commit courant.

**Résultats :**
- Dérive : luminosité 3,94σ, contraste 5,29σ, netteté 8,02σ → ALERTE ; images de test normales : toutes < 0,25σ.
- Réentraînement : seules `assemble` et `train` relancées ; 18 672 images train, 3 720 test ; 20,8 min (9 epochs, early stopping).
- Métriques : accuracy 0,9602, **rappel 0,9498** (seuil 0,95), précision 0,9745, AUC 0,9856 → porte ÉCHOUÉE.
- CI de la PR : rouge sur la porte de qualité. PR fermée. Production : `ghcr.io/zouwi003/malaria-mlops:1.0.0`.

**Captures :** S8-01_images_derive.png, S8-02_monitor_alerte.txt, S8-03_monitor_ok.txt, S8-04_reentrainement.txt, S8-05_metrics_diff_derive.txt, S8-06_retour_main_v100.txt.

**Problèmes rencontrés et solutions :**
- Rappel à 0,0002 du seuil. On n'a pas baissé le seuil (mauvaise pratique) : décision de garder v1.0.0. Le tag `v1.1.0` prévu par le cahier n'a donc pas été créé.
- Après `git checkout main`, `dvc checkout` n'a pas remplacé les fichiers modifiés : il a fallu `--force` (la version de la branche reste dans le cache).

**🎤 À dire en présentation :**
- En production on ne connaît pas la vraie réponse : on surveille donc les entrées.
- Le monitoring a bien détecté le « nouveau microscope » (jusqu'à 8σ) et rien sur des images normales.
- J'ai réentraîné avec ces images, mais le rappel est tombé à 0,9498, sous le seuil de 0,95.
- La CI a refusé la PR et j'ai gardé v1.0.0 : la porte protège la production, même pour un écart minuscule.
- Grâce à Git + DVC, revenir à la version validée prend deux commandes.

**Questions possibles du jury :**
- *Pourquoi ne pas baisser le seuil ?* → Un seuil se fixe avant l'expérience ; le changer pour faire passer un modèle annule la protection.
- *Les métriques sont-elles comparables ?* → Pas tout à fait : le nouveau test contient des images floues et sombres, il est plus difficile.
- *Que faire ensuite ?* → Plus d'epochs, plus d'images du nouveau microscope, augmentation avec flou et variation de luminosité.

## Séance 9 — Finalisation (2026-12-12)
**Objectif :** README complet, rapport de présentation, vérification depuis un clone propre.

**Ce qu'on a fait :**
- README complet : contexte, données, schémas, installation, API, Docker, monitoring, résultats, écarts, limites.
- `docs/RAPPORT_PRESENTATION.md` : 16 diapositives (contenu, captures, phrases à dire), démo, questions du jury.
- Clone propre dans un dossier neuf : `git clone` + `dvc pull` + `pytest`.

**Résultats :** clone propre → `dvc status` à jour, **33 tests passés**.

**Captures :** S9-01_clone_propre.txt, S9-02_readme_github.png (à prendre sur GitHub).

**🎤 À dire en présentation :**
- N'importe qui peut récupérer le projet et retrouver exactement les mêmes données et le même modèle.
- Le README explique comment installer, utiliser et vérifier le projet.

**Questions possibles du jury :**
- *Pourquoi tester un clone propre ?* → Pour être sûr qu'aucun fichier n'existe que sur mon PC (oubli de commit ou de `dvc push`).
