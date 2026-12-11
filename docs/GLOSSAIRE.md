# Glossaire du projet malaria-mlops

> Chaque terme technique rencontré pendant le projet, expliqué simplement,
> avec un exemple tiré du projet. Classé par ordre d'apparition.

| Terme | Explication simple | Exemple dans le projet |
|---|---|---|
| **MLOps** | Les outils et habitudes pour qu'un modèle d'IA soit reproductible, testé, livré et surveillé, et pas seulement « entraîné une fois ». | Toute la chaîne : DVC → API → tests → CI → Docker → CD → surveillance. |
| **Pipeline** | Une suite d'étapes enchaînées : chaque étape utilise le résultat de la précédente, comme une chaîne de montage. | `download → validate → split → make_drift → assemble → train → export`. |
| **Arborescence** | L'organisation des dossiers et des fichiers du projet, vue comme un arbre (dossiers = branches, fichiers = feuilles). | `src/` pour le code, `data/` pour les données, `tests/` pour les tests. |
| **Package Python** | Un dossier de code Python qu'on peut importer. Le fichier `__init__.py` (même vide) indique à Python que ce dossier en est un. | `src/__init__.py` permet d'écrire `from src.config import ...`. |
| **Dépendance** | Une bibliothèque externe dont notre code a besoin pour fonctionner. | Flask pour l'API, TensorFlow pour l'entraînement. |
| **requirements.txt** | La « liste de courses » des dépendances : pip lit ce fichier et installe tout d'un coup. | `requirements.txt` (API) et `requirements-dev.txt` (développement). |
| **Runtime** | Le moteur qui exécute un modèle déjà entraîné. Il ne sait pas entraîner, seulement prédire, donc il est beaucoup plus léger. | `ai-edge-litert` exécute `malaria.tflite` dans l'API. |
| **Environnement virtuel (venv)** | Une « boîte » isolée qui contient un Python et ses bibliothèques, propre à un seul projet. Les versions installées ici n'interfèrent ni avec les autres projets ni avec le Python du système. | Le dossier `venv/` du projet (jamais envoyé sur GitHub). |
| **pip** | L'outil qui télécharge et installe les bibliothèques Python. | `pip install -r requirements-dev.txt`. |
| **YAML** | Un format de fichier texte lisible, avec des `clé: valeur` et une indentation par espaces pour ranger les sections. | `params.yaml`, `dvc.yaml`. |
| **Hyperparamètre** | Un réglage choisi par nous avant l'entraînement (le modèle ne l'apprend pas tout seul). | `img_size`, `batch_size`, `learning_rate`. |
| **Batch (lot)** | Le groupe d'images que le modèle traite en une fois avant de corriger ses poids. | `batch_size: 32`. |
| **Epoch** | Un passage complet du modèle sur toutes les images d'entraînement. | `epochs: 10` = au maximum 10 passages. |
| **Learning rate** | La taille des « pas » de correction à chaque batch. Trop grand : le modèle saute partout ; trop petit : il apprend très lentement. | `learning_rate: 0.001`, `fine_tune_lr: 0.00001`. |
| **Early stopping** | Arrêt anticipé : on stoppe l'entraînement quand le score de validation ne s'améliore plus, et on garde la meilleure version. | `early_stopping_patience: 3`. |
| **Transfer learning** | Réutiliser un modèle déjà entraîné sur des millions d'images (ImageNet) au lieu de partir de zéro. | `type: mobilenet_v2`. |
| **Fine-tuning** | Après le transfer learning, « dégeler » les dernières couches du modèle pré-entraîné et les ajuster doucement à nos images. | `fine_tune_layers: 20`, `fine_tune_epochs: 3`. |
| **Graine (random_state)** | Un nombre qui fixe le hasard : avec la même graine, on obtient exactement le même résultat aléatoire. | `random_state: 42`. |
| **Thread** | Une « file de travail » du processeur. Notre i5 a 4 cœurs, chacun gère 2 threads = 8 au total. | `runtime.threads: 8`. |
| **Stage (étape DVC)** | Une étape du pipeline décrite dans `dvc.yaml`, avec sa commande, ses dépendances et ses sorties. | `download`, `train`, `export`. |
| **deps / outs** | `deps` : ce dont une étape a besoin ; `outs` : ce qu'elle produit. DVC relance une étape si une de ses `deps` a changé. | `train` dépend de `data/processed`, produit `models/malaria.keras`. |
| **.gitignore** | La liste de ce que Git doit ignorer (ne jamais suivre ni envoyer sur GitHub). | `venv/`, `/data/`, `*.keras`, `logs/`. |
| **Docker / image Docker** | Docker emballe une application avec tout ce dont elle a besoin (Python, bibliothèques, modèle) dans une « image », qui tourne pareil sur n'importe quelle machine. | L'image `malaria-api` (séance 7). |
| **Contexte de build** | Le dossier envoyé à Docker quand on construit une image. | Tout `malaria-mlops/`, moins ce que liste `.dockerignore`. |
| **.dockerignore** | La liste de ce qu'on n'envoie pas à Docker au moment du build. | `data/`, `venv/`, `.git/`, `tests/`. |
| **README** | La « page d'accueil » du projet, affichée sur GitHub : à quoi il sert, comment l'installer et l'utiliser. | `README.md`. |
| **Git** | Un outil qui garde l'historique de toutes les versions du code, comme des « points de sauvegarde » qu'on peut revoir ou restaurer. | Chaque séance se termine par un commit. |
| **Dépôt (repository)** | Le dossier suivi par Git, avec tout son historique (rangé dans le dossier caché `.git/`). | `malaria-mlops`, en local puis sur GitHub. |
| **Branche** | Une ligne de travail parallèle dans Git. `main` est la branche principale. | `main`, puis `feature/mobilenet` en séance 6. |
| **DVC (Data Version Control)** | Le « Git des données » : il versionne les gros fichiers (images, modèles) sans les mettre dans Git, et exécute le pipeline. | `dvc init`, `dvc repro`, `dvc push`. |
| **Hash (empreinte)** | Une courte suite de caractères calculée à partir du contenu d'un fichier. Si un seul octet change, l'empreinte change. | DVC range chaque image sous son empreinte MD5 dans le cache. |
| **Cache DVC** | Le « coffre » où DVC garde une copie de chaque version des données, rangée par empreinte. | `.dvc/cache/`. |
| **Hardlink (lien physique)** | Un deuxième nom pour le même fichier sur le disque : deux chemins, une seule copie des données. | Une image de `data/raw/` et son entrée dans `.dvc/cache/`. |
| **Symlink (lien symbolique)** | Un « raccourci » qui pointe vers un autre fichier. Utilisé si le hardlink est impossible. | Repli automatique de DVC. |
| **Fuite de données (data leakage)** | Quand une information du test « fuit » dans l'entraînement : le score de test est trop beau et ne reflète pas la réalité. | Un même patient dans train et test : le modèle reconnaît le patient, pas le parasite. |
| **Découpage par patient (split groupé)** | Découper les données en gardant toutes les images d'un patient dans un seul jeu. | `split_data.py` : 200 patients répartis entre train, val, test et production_pool. |
| **Pli (fold) / StratifiedGroupKFold** | Outil de scikit-learn qui découpe en « plis » en gardant chaque patient entier (groupe) et la même proportion infectées/saines (stratification). | `separer_par_patient()` dans `split_data.py`. |
| **MD5** | Un algorithme qui calcule une empreinte (hash) de 32 caractères. Deux fichiers identiques ont la même empreinte MD5. | Détection des doublons dans `validate_data.py`. |
| **Code de sortie** | Le nombre qu'un programme renvoie en se terminant : 0 = succès, autre chose = échec. DVC et la CI s'en servent pour s'arrêter en cas de problème. | `validate_data.py` renvoie 1 si une règle bloquante échoue. |
| **dvc repro** | « Reproduire » : DVC exécute les étapes du pipeline qui ne sont pas à jour, dans le bon ordre. | `dvc repro download`, puis `dvc repro`. |
| **dvc.lock** | Fichier écrit par DVC après chaque exécution : il note l'empreinte exacte de chaque dépendance, paramètre et sortie. C'est la « photo » du pipeline, committée dans Git. | Créé à la séance 2 après le premier `dvc repro`. |
| **DAG** | Graphe orienté sans cycle : le dessin des étapes et de leurs dépendances, sans retour en arrière possible. | `dvc dag` affiche `download → validate → split`. |
| **Linter** | Un outil qui relit le code automatiquement pour trouver les erreurs et les mauvaises pratiques. | `ruff check src/`. |
| **Dérive des données (data drift)** | Quand les données reçues en production ne ressemblent plus à celles de l'entraînement : le modèle risque de se tromper davantage. | `make_drift.py` simule un nouveau microscope (images 40 % plus sombres et floues). |
| **CNN (réseau de neurones convolutif)** | Un réseau spécialisé dans les images : il fait glisser de petits filtres sur l'image pour repérer des motifs (bords, taches, formes). | `simple_cnn` : 4 blocs de convolution, 16 → 128 filtres. |
| **Augmentation de données** | Créer des variantes des images d'entraînement (retournées, tournées) pour que le modèle apprenne à ignorer ces différences. | `RandomFlip` et `RandomRotation` dans `train.py`. |
| **tf.data / prefetch** | Le « tapis roulant » de TensorFlow : il lit les images par lots depuis le disque ; `prefetch` prépare le lot suivant pendant que le modèle calcule. | `creer_dataset()` dans `train.py`. |
| **Callback** | Une fonction que Keras appelle automatiquement à certains moments de l'entraînement (début/fin d'epoch…). | `Chronometre` (temps par epoch) et `EarlyStopping`. |
| **Matrice de confusion** | Le tableau des bonnes et mauvaises réponses : VN (sain bien vu), FP (sain vu infecté), FN (infecté raté), VP (infecté bien vu). | Affichée à la fin de `train.py`, et dans `metrics.json`. |
| **Accuracy** | Proportion de bonnes réponses sur toutes les images. | Seuil de la porte de qualité : 0,94. |
| **Rappel (recall)** | Parmi les cellules vraiment infectées, la proportion que le modèle trouve. C'est la métrique la plus importante ici : rater un malade est l'erreur la plus grave. | Seuil de la porte de qualité : 0,95. |
| **Précision (precision)** | Parmi les cellules que le modèle dit infectées, la proportion qui l'est vraiment. | Dans `metrics.json`. |
| **F1** | Moyenne (harmonique) entre précision et rappel : un seul chiffre qui résume les deux. | Dans `metrics.json`. |
| **ROC AUC** | Note entre 0,5 (hasard) et 1 (parfait) de la capacité du modèle à classer les infectées au-dessus des saines, quel que soit le seuil. | Dans `metrics.json`. |
| **Porte de qualité (quality gate)** | Un contrôle automatique : si les métriques sont sous les seuils, le script échoue (code 1) et le modèle n'est pas déployé. | `quality_gate` dans `params.yaml`, vérifié à la fin de `train.py`. |
| **Quantification** | Stocker les poids du modèle avec moins de bits (ex. 16 au lieu de 32) pour le rendre plus léger, au risque d'une petite perte de précision. | `quantization: float16` : 1,27 Mo → 0,2 Mo, 0 perte d'accuracy. |
| **Interpréteur TFLite** | Le moteur qui exécute un fichier `.tflite` : on lui donne une image, il renvoie la prédiction. | `Interpreter` de `ai-edge-litert`, chargé une seule fois dans `predict.py`. |
| **API** | Un programme qui attend des demandes (requêtes) et y répond, ici par le réseau : on lui envoie une image, elle renvoie la prédiction. | `src/app.py`. |
| **Flask** | Une bibliothèque Python légère pour créer des API et des sites web. | `app = Flask(__name__)` dans `app.py`. |
| **Route (endpoint)** | Une « adresse » de l'API, associée à une fonction. | `/health`, `/predict`, `/metrics`. |
| **GET / POST** | Les deux types de requêtes HTTP les plus courants : GET pour lire une information, POST pour envoyer des données. | `GET /health`, `POST /predict` (envoi d'une image). |
| **JSON** | Un format texte de données `{"clé": valeur}`, lisible par les humains et par tous les langages. | `{"prediction": "infectee", "probabilite_infection": 0.966, ...}`. |
| **Code HTTP** | Le nombre qui résume la réponse : 200 = OK, 400 = la requête est mauvaise (erreur du client), 500 = erreur du serveur. | `/predict` avec un fichier texte → 400. |
| **multipart/form-data** | La façon d'envoyer un fichier dans une requête HTTP (comme un formulaire web avec pièce jointe). | `curl -F "image=@examples/cellule_saine.png"`. |
| **Port / localhost** | `localhost` = « cette machine » ; le port est le numéro de la « porte » sur laquelle le programme écoute. | `http://localhost:5000`. |
| **curl** | Un outil en ligne de commande pour envoyer des requêtes HTTP, sans navigateur. | `curl http://localhost:5000/health`. |
| **Test automatique** | Un petit programme qui vérifie qu'une partie du projet fait bien ce qu'elle doit faire, et qu'on peut relancer à chaque modification. | `tests/test_api.py` : un fichier texte doit donner 400. |
| **pytest** | L'outil Python qui trouve et lance tous les tests (les fonctions `test_...`) puis affiche le bilan. | `pytest -v` : 33 tests passent. |
| **Fixture** | Une préparation que pytest fournit à un test (un client d'API, un dossier temporaire…). | `client` dans `test_api.py`, `tmp_path` (dossier jetable). |
| **parametrize** | Lancer le même test avec plusieurs valeurs différentes. | `test_colonnes_des_splits` lancé pour les 4 CSV. |
| **Remote DVC (stockage distant)** | L'endroit où DVC envoie une copie des données et des modèles (comme GitHub pour le code). Peut être en ligne ou un simple dossier. | `stockage` → dossier `~/dvc-storage` (DagsHub étant fermé aux nouveaux comptes). |
| **GitHub Release** | Une « version publiée » d'un dépôt GitHub, liée à un tag, à laquelle on peut joindre des fichiers. | Release `v1.0.0` avec `malaria.tflite` en pièce jointe (séance 7). |
| **Token** | Un « mot de passe pour programmes ». Secret : jamais dans Git ni sur une capture. | Le token de `gh auth login` (séance 7) ; dans la CI/CD, `GITHUB_TOKEN` fourni automatiquement par GitHub. |
| **dvc push / dvc pull** | `push` envoie les données du cache vers le remote ; `pull` les récupère depuis le remote. | `dvc push` vers `~/dvc-storage` (séance 5) ; `dvc pull` pour revenir à une ancienne version (séance 8). |
| **CI (intégration continue)** | À chaque envoi de code, un robot vérifie automatiquement que tout fonctionne encore (pipeline, tests, Docker). | `.github/workflows/ci.yml`. |
| **GitHub Actions / workflow / runner** | Le service de GitHub qui exécute les automatisations. Un *workflow* est un fichier de recette ; le *runner* est l'ordinateur neuf, prêté par GitHub, qui l'exécute. | Le workflow « CI » tourne sur un runner `ubuntu-latest`. |
| **Mode mini (smoke test)** | Faire tourner tout le pipeline sur un tout petit échantillon, juste pour vérifier que le code marche, pas pour obtenir un bon modèle. | En CI : 100 images par classe, 2 epochs. |
| **Pull Request (PR)** | Une demande pour intégrer une branche dans `main`. On y discute, on compare les résultats, et la CI vérifie avant la fusion. | PR `feature/mobilenet` → `main`. |
| **Merge (fusion)** | Intégrer les changements d'une branche dans une autre. | Fusion de la PR MobileNetV2 dans `main`. |
| **Dockerfile** | La recette pour construire une image Docker, ligne par ligne (base, dépendances, fichiers copiés, commande de démarrage). | `Dockerfile` à la racine. |
| **Conteneur** | Une image Docker en train de tourner : un petit environnement isolé qui contient l'API et tout ce qu'il lui faut. | `docker run -d -p 5000:5000 malaria-api:1.0`. |
| **Couche (layer) / cache Docker** | Chaque ligne du Dockerfile crée une couche ; Docker réutilise celles qui n'ont pas changé, d'où des reconstructions rapides. | `requirements.txt` copié AVANT le code. |
| **Tag Git** | Une étiquette permanente posée sur un commit pour marquer une version. | `v1.0.0`, `v1.1.0`. |
| **CD (déploiement continu)** | Publication automatique d'une nouvelle version dès qu'on la marque (ici, par un tag). | `.github/workflows/cd.yml`. |
| **Registre d'images (ghcr.io)** | Un « GitHub pour images Docker » : on y publie les images, et n'importe qui peut les télécharger avec `docker pull`. | `ghcr.io/zouwi003/malaria-mlops:1.0.0`. |
| **Test de fumée (smoke test)** | Vérification minimale qu'une chose démarre et répond, avant d'aller plus loin. | La CD lance le conteneur et appelle `/health` avant de publier. |
| **TFLite** | Format compact d'un modèle TensorFlow, prévu pour les petites machines (téléphone, PC de terrain). | `models/malaria.tflite`, produit par l'étape `export`. |
| **Monitoring (surveillance)** | Observer le modèle une fois en production pour repérer qu'il se dégrade. | `src/monitor.py` compare les images reçues aux images d'entraînement. |
| **Écart-type (σ)** | L'écart « habituel » autour de la moyenne. Un écart de 4σ = 4 fois plus loin que d'habitude. | Seuil d'alerte de la dérive : 0,5σ (`params.yaml`, section `monitoring`). |
| **Réentraînement** | Réapprendre le modèle avec de nouvelles données pour qu'il s'adapte (ici, au nouveau microscope). | `include_production: true` puis `dvc repro` → version `v1.1.0`. |
| **Retour arrière (rollback)** | Revenir à une version précédente qui fonctionnait, en cas de problème. | `git checkout v1.0.0` + `dvc checkout`, ou relancer l'image `:1.0.0`. |
| **Clone propre** | Récupérer le projet dans un dossier vide, comme un nouvel arrivant, pour vérifier qu'il se réinstalle sans rien oublier. | Séance 9 : `git clone` + `dvc pull` + `pytest`. |
