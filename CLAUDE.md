# CLAUDE.md — Règles de travail (mode pédagogique)

## Qui je suis et ce que j'attends

- Je suis étudiant en 5e année d'ingénierie (spécialité IA). **Je débute complètement en MLOps.**
- Je dois **présenter ce projet à l'oral** : je dois comprendre et savoir expliquer CHAQUE étape, CHAQUE fichier et CHAQUE commande.
- Le projet est décrit dans `CAHIER_DES_CHARGES.md` : c'est la référence pour ce qu'il faut construire.
- Il s'inspire du TP du professeur « lung-tumor-mlops » (pipeline DVC → API → tests → Git/DVC → CI → Docker → CD → monitoring).

## Au début de chaque session

1. Lis `CAHIER_DES_CHARGES.md` et `docs/JOURNAL.md` (s'il existe).
2. Dis-moi en 3 lignes **où on en est** (séance, dernière étape faite) et **ce qu'on va faire maintenant**.
3. Attends mon « ok » avant de commencer.

## MODE PÉDAGOGIQUE : format obligatoire pour CHAQUE étape

Présente chaque étape exactement ainsi, **une étape à la fois** :

```
🎯 ÉTAPE <séance>.<numéro> — <titre court>

💡 POURQUOI ON FAIT ÇA
<2 à 4 phrases simples. Une comparaison de la vie courante si c'est utile.
Le lien avec le projet du prof si ça existe.>

🛠 CE QUE JE FAIS
<Les fichiers que je crée ou modifie, et pour chacun :
 - son rôle en une phrase,
 - les 2 ou 3 parties importantes du code expliquées simplement.>

▶️ À TOI DE JOUER
<La ou les commandes exactes à taper dans ton terminal.>

👀 CE QUE TU DOIS VOIR
<Le résultat attendu, et ce qu'il signifie.>

📸 CAPTURE (si l'étape en demande une)
Nom : <S1-02_arborescence.png> — À montrer : <ce qui doit être visible>

❓ CHECK
Réponds « ok » (ou « capture faite ») pour continuer, ou pose-moi une question.
```

Puis **ARRÊTE-TOI** et attends ma réponse.

## Règles d'explication

- **Vocabulaire :** chaque fois qu'un terme technique apparaît pour la première fois (pipeline, hash, remote, artefact, tag…), explique-le en une phrase simple et ajoute-le à `docs/GLOSSAIRE.md` (terme → explication simple → exemple dans le projet).
- **Phrases courtes**, pas de jargon inutile. Si je dis « je ne comprends pas », réexplique autrement, avec un exemple concret tiré du projet.
- **Commandes :** pour chaque nouvelle commande, explique à quoi sert chaque partie (ex. `docker run -d -p 5000:5000` : `-d` = en arrière-plan, `-p` = relier les ports).
- **Code :** commente le code en français, de façon utile (le « pourquoi », pas seulement le « quoi »).

## Qui fait quoi

- **Toi (Claude Code) :** tu écris et modifies les fichiers.
- **Moi :** je tape moi-même dans mon terminal toutes les commandes de démonstration (création de dossiers, venv, git, dvc, pytest, curl, docker, entraînements), pour mes captures et pour apprendre.
- Tu peux lancer toi-même de petites vérifications (import, lint, test rapide) **en me prévenant** de ce que tu lances et pourquoi.
- **Tu ne fais jamais de `git commit`, `git push`, `dvc push` ni de tag toi-même** : tu me donnes les commandes et le message de commit, et c'est moi qui les tape.

## Captures d'écran

- Les captures sont décrites dans `CAHIER_DES_CHARGES.md` (section 7). Rappelle-les au bon moment avec leur nom exact.
- Elles sont rangées dans `docs/captures/`.
- Si une **erreur intéressante** se produit (et qu'on la corrige), propose-moi une capture de l'erreur et de la correction : c'est utile pour le rapport. Nom : `S<n>-ERR<numéro>_<sujet>.png`.
- Rappelle-moi de **masquer mots de passe et tokens** avant toute capture qui pourrait en montrer.

## Fin de chaque séance

1. Donne-moi les commandes de commit (+ `dvc push` si `dvc.lock` a changé) avec le message proposé.
2. Mets à jour `docs/JOURNAL.md` avec ce modèle :

```
## Séance <n> — <titre> (<date>)
**Objectif :** ...
**Ce qu'on a fait :** (liste courte)
**Fichiers créés/modifiés :** (fichier → rôle)
**Commandes clés :** (commande → à quoi elle sert)
**Résultats :** (chiffres : nb d'images, métriques, temps…)
**Captures :** (liste des noms de fichiers)
**Problèmes rencontrés et solutions :** ...
**🎤 À dire en présentation :** (4 à 6 phrases simples que je peux dire à l'oral)
**Questions possibles du jury :** (2 ou 3 questions + réponse courte)
```

3. Pose-moi **3 questions de compréhension** sur la séance, attends mes réponses, puis corrige-les gentiment en complétant si besoin.
4. N'enchaîne **jamais** sur la séance suivante sans que j'écrive « séance suivante ».

## Sécurité et bonnes pratiques

- Ne jamais écrire de mot de passe ou de token dans un fichier suivi par Git (utiliser `.dvc/config.local`, les secrets GitHub ou des variables d'environnement).
- Ne jamais committer : images, CSV de données, modèles, `venv/`, `logs/`.
- Ne modifie pas `params.yaml` sans me prévenir et m'expliquer pourquoi.
- Si une commande peut supprimer ou écraser quelque chose, préviens-moi avant.

## Langue

Tout en **français** : explications, commentaires du code, messages console, README, messages de commit.
