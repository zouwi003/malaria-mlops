# Rapport pour la présentation PowerPoint — malaria-mlops

Ce document sert à construire les diapositives : **une section = une diapositive**.
Pour chacune : le titre, le contenu à mettre sur la diapo (court), l'image à insérer
(dans `docs/captures/`) et **ce que tu dis à l'oral** (🎤).

Durée visée : 15 à 20 min, soit ~1 min par diapo + démo de 3 min.

---

## Diapo 1 — Titre

- **Détection du paludisme par apprentissage profond : une chaîne MLOps complète**
- Ton nom, formation (5e année ingénierie IA), date
- Mention : *Projet académique — pas un dispositif médical*

🎤 « Je vais vous présenter comment j'ai industrialisé un modèle de détection du paludisme :
pas seulement entraîner un modèle, mais le versionner, le tester, le déployer et le surveiller. »

---

## Diapo 2 — Le problème

- Paludisme : diagnostic au microscope, cellule par cellule
- Manque de techniciens qualifiés (Niger, Afrique de l'Ouest)
- Objectif : classer une cellule en **infectée** ou **saine**
- Vrai enjeu du projet : **le MLOps** (un modèle utile doit être fiable dans la durée)

🎤 « Un modèle dans un notebook ne sert à rien en production. Le MLOps, c'est l'ensemble des
pratiques qui rendent un modèle reproductible, testé, déployé et surveillé. »

---

## Diapo 3 — Les données

- Dataset NIH : **27 558 images**, 2 classes équilibrées (13 779 / 13 779), **200 patients**
- Validation automatique : formats, tailles, fichiers illisibles → **0 problème**
- Image : `S2-03_exemples_cellules.png`

| Ensemble | Images | Patients |
|---|---|---|
| train | 18 289 | 133 |
| val | 3 030 | 22 |
| test | 3 545 | 25 |
| réserve production | 2 694 | 20 |

🎤 « J'ai découpé les données **par patient** : un patient n'est jamais à la fois dans
l'entraînement et dans le test. Sinon le modèle reconnaîtrait le patient plutôt que la maladie,
et les scores seraient faussement bons. C'est ce qu'on appelle une fuite de données. »

---

## Diapo 4 — Vue d'ensemble de la chaîne MLOps

- Schéma (à redessiner dans PowerPoint, avec des formes et des flèches) :

```
Données → Pipeline DVC → Modèle → API Flask → Tests
                                    ↓
   Git push → CI (GitHub Actions) → Tag → CD → Image Docker (ghcr.io)
                                                  ↓
                                     Production → Surveillance de la dérive → Réentraînement
```

🎤 « Voici les 8 briques, inspirées du TP lung-tumor-mlops. Je vais les parcourir dans l'ordre. »

---

## Diapo 5 — Pipeline DVC et versionnement

- 7 étapes : `download → validate → split → make_drift → assemble → train → export`
- `params.yaml` : tous les réglages au même endroit
- `dvc.lock` : l'empreinte (MD5) de chaque résultat → reproductible
- Git versionne le code, **DVC versionne les données et les modèles** (stockage `~/dvc-storage`, 408 Mo)
- Images : `S2-06_dvc_dag.png`, `S3-06_dvc_repro_skip.png`

🎤 « `dvc repro` ne relance que ce qui a changé : si rien n'a bougé, il saute toutes les étapes
en 0 seconde au lieu de 22 minutes. Et grâce à `dvc.lock`, je sais exactement quelles données
ont produit quel modèle. »

---

## Diapo 6 — Le modèle et la porte de qualité

- CNN simple (4 blocs de convolution), images 96×96, entraînement **sur CPU** (~2 min/epoch)
- Arrêt anticipé (early stopping) pour ne pas sur-apprendre
- **Porte de qualité** : rappel ≥ 0,95 et accuracy ≥ 0,94, sinon le pipeline échoue
- Image : `S3-05_porte_qualite_echec.png`

🎤 « J'ai choisi le **rappel** comme critère principal : en médecine, rater un malade (faux
négatif) est plus grave qu'une fausse alerte. Si le modèle ne passe pas la porte, il ne peut pas
être livré. »

---

## Diapo 7 — Résultats v1.0.0

| Accuracy | Rappel | Précision | F1 | AUC |
|---|---|---|---|---|
| **0,970** | **0,958** | 0,984 | 0,971 | 0,993 |

- Matrice de confusion (3 545 images de test) : VN 1 692 · FP 29 · FN 76 · VP 1 748
- 21,4 min pour 10 epochs
- Images : `S3-02_entrainement_complet.png`, `S3-04_dvc_metrics_show.png`

🎤 « Sur 25 patients jamais vus, le modèle trouve 96 % des cellules infectées et se trompe
rarement quand il dit "infectée" (98 %). »

---

## Diapo 8 — Export TFLite : un modèle léger

- `.keras` 1,3 Mo → `.tflite` **0,2 Mo (−84 %)**
- Mêmes métriques, **100 % de prédictions identiques**, ~3 ms par image
- Image : `S4-01_export_tflite.png`

🎤 « Le format TFLite permet de faire tourner le modèle sur une petite machine de terrain, et
l'image Docker n'a pas besoin de TensorFlow, ce qui la rend beaucoup plus légère. »

---

## Diapo 9 — L'API Flask

- Routes : `/` (page web), `/predict` (image → prédiction), `/health`, `/metrics`
- Refus propre des mauvais fichiers (code 400), taille max 5 Mo
- Chaque prédiction est journalisée (`logs/predictions.csv`) → sert au monitoring
- Images : `S4-03_page_web_infectee.png`, `S4-05_curl_predict.png`, `S4-06_curl_erreur_400.png`

🎤 « L'API renvoie la prédiction, la probabilité et la version du modèle, pour savoir à tout
moment quel modèle a répondu. »

---

## Diapo 10 — Tests automatisés

- **33 tests pytest** : données (pas de patient partagé…), modèle (porte, TFLite), API
- Image : `S5-01_pytest_vert.png`

🎤 « Les tests vérifient automatiquement ce que je vérifierais à la main : que le split ne fuit
pas, que le modèle respecte la porte, que l'API refuse un fichier texte. »

---

## Diapo 11 — Intégration continue (CI) et travail en équipe

- À chaque push : lint (ruff) → pipeline en **mode mini** → porte de qualité → pytest → docker build
- Expérience sur une branche : **MobileNetV2** → rappel 0,940 → **refusé par la CI**, PR non fusionnée
- Images : `S6-02_ci_verte_main.png`, `S6-ERR01_mobilenet_porte_echec.png`, `S6-04_params_metrics_diff.png`

🎤 « La CI a empêché un modèle moins bon d'arriver dans main. C'est exactement son rôle : la
qualité est contrôlée par une machine, pas par ma bonne volonté. »

---

## Diapo 12 — Docker et déploiement continu (CD)

- Image Docker légère (python 3.12 slim, 396 Mo, utilisateur non-root)
- Un tag `v1.0.0` déclenche le CD :
  1. télécharge le modèle depuis la **Release GitHub**
  2. **vérifie son MD5 contre `dvc.lock`**
  3. construit l'image, teste `/health`
  4. publie sur `ghcr.io/zouwi003/malaria-mlops:1.0.0`
- Images : `S7-04b_github_release.png`, `S7-05_cd_vert.png`, `S7-07_docker_pull_run.png`

🎤 « La vérification du MD5 garantit que le modèle déployé est bit pour bit celui qui a été
entraîné et testé. N'importe qui peut ensuite lancer l'API avec une seule commande docker run. »

---

## Diapo 13 — Surveillance de la dérive

- Scénario : l'hôpital change de microscope → images plus sombres et floues
- `monitor.py` compare 4 caractéristiques (luminosité, contraste, netteté, couleur) aux images d'entraînement
- Image : `S8-01_images_derive.png` + tableau ci-dessous

| Variable | Écart lot « nouveau microscope » | Écart images normales |
|---|---|---|
| luminosité | **3,94 σ — DÉRIVE** | 0,03 σ ok |
| contraste | **5,29 σ — DÉRIVE** | 0,07 σ ok |
| netteté | **8,02 σ — DÉRIVE** | 0,07 σ ok |
| ratio rouge/bleu | 0,15 σ ok | 0,25 σ ok |

🎤 « En production, on ne connaît pas la vraie réponse, donc on ne peut pas mesurer l'accuracy.
On surveille donc les entrées : si elles ne ressemblent plus aux données d'entraînement, une
alerte demande de réentraîner. Seuil : 0,5 écart-type. »

---

## Diapo 14 — Réentraînement : refusé par la porte de qualité

- Réponse à l'alerte : `include_production: true` → le lot « nouveau microscope » entre dans l'entraînement
- Branche → `dvc repro` (seules `assemble` et `train` relancées, 20,8 min) → PR → CI
- Images : `S8-05_metrics_diff_derive.txt` (à mettre en tableau), page de la PR fermée

| Métrique | v1.0.0 (main) | Réentraîné |
|---|---|---|
| accuracy | 0,970 | 0,960 |
| **rappel** | **0,958** | **0,9498** ❌ (< 0,95) |
| précision | 0,984 | 0,975 |
| images de test | 3 545 | 3 720 (dont images « nouveau microscope ») |

- Décision : PR **fermée sans fusion**, **v1.0.0 reste en production**
- Retour à la version validée : `git checkout main` + `dvc checkout` (18 289 images, MD5 du modèle = celui de `dvc.lock`)

🎤 « Le modèle réentraîné ratait la porte de 0,0002 sur le rappel, soit environ une cellule.
La CI l'a refusé automatiquement et j'ai gardé v1.0.0. Je n'ai pas baissé le seuil : changer la
règle pour faire passer un modèle, c'est exactement ce que la porte doit empêcher. Le test est
aussi plus difficile, car il contient maintenant des images floues et sombres. Prochaine étape :
réentraîner avec plus d'epochs ou plus d'images du nouveau microscope. »

---

## Diapo 15 — Écarts avec l'énoncé et limites

**Écarts justifiés**
- Vraies images au lieu de données synthétiques ; split par patient ; export TFLite
- Stockage DVC local + Release GitHub (DagsHub fermé aux inscriptions)
- CI en mode mini (27 000 images sur CPU = trop long)

**Limites**
- Pas de validation clinique, un seul hôpital source
- Cellule isolée, pas un frottis entier
- Dérive simulée ; le monitoring regarde les images, pas la performance réelle

🎤 « Ces écarts sont des choix assumés, chacun avec une raison technique. »

---

## Diapo 16 — Conclusion

- Chaîne complète et automatisée : **données → modèle → tests → CI → Docker → CD → surveillance → réentraînement**
- Ce que j'ai appris : reproductibilité (DVC), qualité contrôlée par la CI, traçabilité du modèle déployé (MD5, versions)
- Pistes : GPU pour tester de plus gros modèles, détection des cellules sur le frottis entier

---

## Démo (3 min, si on te le demande)

```bash
docker run -d --rm -p 5000:5000 --name demo ghcr.io/zouwi003/malaria-mlops:latest
curl http://localhost:5000/health
curl -F "image=@examples/cellule_infectee.png" http://localhost:5000/predict
python -m src.monitor data/new/production_batch
docker stop demo
```

Ou ouvrir `http://localhost:5000` et déposer `examples/cellule_infectee.png` puis `cellule_saine.png`.

---

## Questions probables du jury

| Question | Réponse courte |
|---|---|
| Pourquoi DVC et pas Git pour les données ? | Git n'est pas fait pour 27 000 images. DVC garde les fichiers à part et met dans Git seulement leur empreinte. |
| Pourquoi le rappel plutôt que l'accuracy ? | Rater un malade est plus grave qu'une fausse alerte. |
| Pourquoi découper par patient ? | Sinon des cellules du même patient sont en train et en test : fuite de données, scores trop optimistes. |
| Votre CI réentraîne-t-elle le modèle ? | Non : elle teste le code avec un pipeline mini. La porte est vérifiée sur les métriques du vrai modèle committées. |
| Comment savoir quel modèle tourne en production ? | `/health` renvoie la version `simple_cnn-<MD5>`, et le CD vérifie ce MD5 contre `dvc.lock`. |
| Différence CI / CD ? | CI : vérifie chaque push. CD : livre une version (image publiée) quand on crée un tag. |
| Comment détecter une dérive sans les vraies étiquettes ? | On compare les caractéristiques des images reçues à celles de l'entraînement (écart en σ). |
| Pourquoi MobileNetV2 a-t-il échoué ? | Images très différentes d'ImageNet et petites (96 px), fine-tuning trop court sur CPU. |
| Comment revenir en arrière ? | `git checkout v1.0.0` + `dvc checkout`, ou relancer l'image Docker `:1.0.0`. |
| Pourquoi ne pas avoir baissé le seuil à 0,94 ? | Changer la règle pour qu'un modèle passe annule l'intérêt de la porte. Le seuil est fixé avant l'expérience. |
| Le réentraînement a échoué : la dérive n'est donc pas traitée ? | Elle est détectée et le modèle faible est bloqué. Pistes : plus d'epochs, plus d'images du nouveau microscope, augmentation (flou, luminosité). |
