# Fiche du modèle (`MODEL_CARD.md`)

## 1. Identité du modèle
- **Nom** : CompactUNet-Diffusion-FashionMNIST
- **Type** : Modèle génératif par diffusion gaussienne conditionnelle de classe (DDPM / DDIM + Classifier-Free Guidance)
- **Framework** : PyTorch 2.x
- **Licence** : MIT (code)

## 2. Architecture
- **Backbone** : U-Net compact 3 niveaux (`base_channels=64`, `channel_mults=(1, 2, 2)`, **3,43 M** de paramètres pour la configuration complète ; **1,90 M** pour la baseline `base_channels=48`).
- **Conditionnement** : Encodage sinusoïdal du pas de temps $t$ + embedding de classe $y$ (avec jeton nul $\varnothing$ pour CFG) injectés par modulation FiLM (`scale` & `shift`) dans chaque bloc résiduel.
- **Attention** : Auto-attention multi-têtes légère uniquement au goulot d'étranglement ($7 \times 7$ pour Fashion-MNIST, $8 \times 8$ pour CIFAR-10).
- **Stabilisation** : Moyenne mobile exponentielle des poids (EMA, `decay=0.999`) et précision mixte FP16 (AMP).

## 3. Données d'entraînement
- **Jeu principal** : Fashion-MNIST (60 000 images d'entraînement, 10 000 de test, $28 \times 28$ niveaux de gris, 10 classes).
- **Sous-ensemble baseline** : 4 classes (`T-shirt/haut`, `Pantalon`, `Basket`, `Sac`), 16 000 images.
- **Prétraitement** : normalisation dans $[-1, 1]$ et retournement horizontal aléatoire en entraînement.

## 4. Évaluation et métriques
Les performances sont mesurées selon trois axes complémentaires via `src/evaluate.py` :
- **Vitesse** : temps par image (`ms/img`), débit (`images/s`), NFE et facteur d'accélération DDIM vs DDPM.
- **Qualité & fidélité** : Fréchet Feature Distance (FFD / mini-FID via un classifieur CNN dédié), précision de classe (`class_accuracy`) et Classifier Inception Score.
- **Diversité & généralisation** : distance L2 intra-classe dans l'espace des embeddings/pixels et distance moyenne au plus proche voisin réel (`nn_dist_real`).

## 5. Usages prévus et limites
- **Usages prévus** : démonstration pédagogique des modèles de diffusion, comparaison d'échantillonneurs accélérés (DDPM vs DDIM), visualisation de l'effet de la Classifier-Free Guidance.
- **Hors-champ** : génération d'images haute résolution, usage commercial ou diagnostic visuel réel.
- **Limites connues** :
  - Qualité dégradée si le nombre d'étapes DDIM descend en dessous de 10 étapes sans distillation.
  - Perte de diversité visuelle lorsque l'échelle de guidance $w$ dépasse ~4–5.
  - Confusions possibles entre catégories proches de Fashion-MNIST (`Pull`, `Manteau`, `Chemise`).

## 6. Empreinte matérielle (mesurée sur Google Colab — Tesla T4)
- **VRAM GPU requise** : **1006,3 Mo** (baseline) et **1354,8 Mo** (modèle complet, batch size 128, FP16) sur Tesla T4 (15 Go).
- **Temps d'entraînement** : **3,2 min** (baseline 4 classes, 15 époques) et **26,8 min** (Fashion-MNIST complet, 30 époques).
