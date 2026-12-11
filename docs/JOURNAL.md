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
