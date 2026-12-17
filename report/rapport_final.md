# Rapport final — Projet 4 : Comprendre et accélérer la diffusion

**Équipe :** Lamssalem Med Nizar, Abderahmane Achak, Sami Qamha  
**Date :** 17 décembre 2026  
**Dépôt GitHub :** https://github.com/NIZM670/projet4-diffusion

---

## 1. Résumé exécutif

Ce projet vise à comprendre expérimentalement le fonctionnement d'un modèle de diffusion génératif puis à réduire drastiquement son temps d'inférence. Nous avons implémenté et entraîné un **U-Net compact conditionnel** (1,90 M de paramètres pour la baseline 4 classes, 3,43 M de paramètres pour le modèle complet 10 classes) sur **Fashion-MNIST** ($28 \times 28$ en niveaux de gris) sur GPU **Tesla T4** (Google Colab), en combinant :
1. un processus de diffusion gaussien avec planning **cosinus**,
2. un entraînement par **Classifier-Free Guidance (CFG)** avec dropout de classe ($p = 0.1$) et moyenne mobile exponentielle (**EMA**),
3. une étude quantitative et visuelle comparant **DDPM** (lent, stochastique) et **DDIM** (accéléré, déterministe ou semi-stochastique $\eta \in [0, 1]$) sur le compromis **vitesse / qualité / diversité**.

---

## 2. Cadre technique et choix d'architecture

### 2.1 Processus de diffusion avant et objectif d'entraînement
À partir d'une image normalisée $x_0 \in [-1, 1]^{C \times H \times W}$, le processus avant ajoute du bruit gaussien au pas $t \in \{0, \dots, T-1\}$ :
$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$
Le réseau $\epsilon_\theta(x_t, t, y)$ est entraîné par minimisation de l'erreur quadratique moyenne sur le bruit :
$$\mathcal{L}(\theta) = \mathbb{E}_{x_0, y, t, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t, y)\|_2^2\right]$$
Avec une probabilité $p_{\text{uncond}} = 0.1$, l'étiquette $y$ est remplacée par un jeton nul $\varnothing$ afin de permettre la **Classifier-Free Guidance** à l'inférence sans classifieur externe.

### 2.2 U-Net compact et maîtrise du budget GPU
Conformément aux consignes, nous évitons toute sur-paramétrisation et suivons la VRAM GPU à chaque étape :
- **Résolution** : $28 \times 28$ (Fashion-MNIST) $\to 14 \times 14 \to 7 \times 7$ au goulot d'étranglement (et compatible nativement avec $32 \times 32 \to 16 \times 16 \to 8 \times 8$ pour l'extension CIFAR-10).
- **Blocs résiduels légers** : `GroupNorm` + `SiLU` + modulation **FiLM** (scale/shift) par l'encodage sinusoïdal du temps $t$ additionné à l'embedding de classe $y$.
- **Auto-attention multi-têtes** uniquement au goulot d'étranglement ($7 \times 7 = 49$ jetons), très peu coûteuse en mémoire grâce à `scaled_dot_product_attention`.
- **Entraînement mixte FP16 (AMP)** et **EMA** (`decay = 0.999`).

| Variante | Config | Classes / Images | Paramètres | Best Loss MSE | Pic VRAM GPU | Temps d'entraînement (T4) |
|---|---|---|---:|---:|---:|---:|
| Baseline rapide | `baseline_subset.yaml` (15 ép.) | 4 classes / 16 000 | 1 898 929 (1,90 M) | 0,05635 | 1006,3 Mo | 191,3 s (~3,2 min) |
| Modèle complet | `fashion_mnist_full.yaml` (30 ép.) | 10 classes / 60 000 | 3 425 793 (3,43 M) | 0,06367 | 1354,8 Mo | 1610,4 s (~26,8 min) |
| Extension (optionnelle) | `cifar10_extension.yaml` | 10 classes / 50 000 | ~4,8 M | _optionnel_ | _optionnel_ | _optionnel_ |

![Courbes d'entraînement et suivi VRAM du modèle complet](../results/figures/training_curves_fashion_mnist_full.png)

### 2.3 Stratégies d'échantillonnage comparées
- **DDPM** ($T = 1000$ étapes) : chaîne de Markov stochastique inverse, référence en diversité mais lente.
- **DDIM** ($S \in \{10, 20, 50, 100, 200\}$ étapes) : processus non-markovien déterministe ($\eta = 0$) ou partiellement stochastique ($\eta = 0.5$) qui réutilise exactement les mêmes poids entraînés.
- **Classifier-Free Guidance (CFG)** :
  $$\hat{\epsilon}_{\text{CFG}}(x_t, t, y) = \hat{\epsilon}_\theta(x_t, t, \varnothing) + w \cdot \bigl(\hat{\epsilon}_\theta(x_t, t, y) - \hat{\epsilon}_\theta(x_t, t, \varnothing)\bigr)$$

---

## 3. Protocole d'évaluation : Vitesse, Qualité et Diversité

Pour évaluer objectivement des images $28 \times 28$ en niveaux de gris (où un InceptionV3 ImageNet est mal adapté), nous utilisons un **classifieur CNN d'évaluation** dédié entraîné sur Fashion-MNIST (`src/metrics.py`, précision mesurée sur le jeu de test réel : **86,93 %**). Chaque configuration génère **640 images équilibrées** (64 par classe) :
1. **Vitesse** : temps moyen par image (`ms/img`), débit (`images/s`), NFE et facteur d'accélération vs DDPM.
2. **Qualité distributionnelle (`FFD`)** : distance de Fréchet entre les embeddings CNN des images réelles et générées (mini-FID, plus bas = meilleur).
3. **Fidélité de classe (`Class Accuracy`)** : proportion d'images générées reconnues par le classifieur dans la classe demandée.
4. **Diversité (`Feature Diversity` & `NN Dist Real`)** : distance L2 moyenne intra-classe dans l'espace des features (détecte l'effondrement de mode) et distance au plus proche voisin réel (vérifie l'absence de simple recopie).

---

## 4. Résultats expérimentaux

Les résultats ci-dessous proviennent directement du benchmark exécuté sur **Tesla T4** (`results/tables/benchmark_fashion_mnist_full.csv`).

### 4.1 Comparaison DDPM vs DDIM (à $w = 2.0$ fixe, plus DDIM optimal à $w = 1.0$)

| Méthode | Étapes | $\eta$ | $w$ | NFE | ms / image | img / s | Accélération | FFD (↓) | Fidélité classe (↑) | Classifier IS (↑) | Diversité (↑) | NN Dist Real |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPM (réf.) | 1000 | 1.0 | 2.0 | 2000 | 930.82 | 1.07 | ×1.0 | 2.559 | **97.66 %** | **8.794** | 4.722 | 1.778 |
| DDIM (optimal) | 50 | 0.0 | 1.0 | 50 | 24.43 | 40.93 | **×38.1** | **1.600** | 82.34 % | 7.015 | 5.912 | 2.118 |
| DDIM | 200 | 0.0 | 2.0 | 400 | 189.43 | 5.28 | ×4.9 | 71.466 | 24.37 % | 2.096 | 5.495 | 3.721 |
| DDIM | 100 | 0.0 | 2.0 | 200 | 94.77 | 10.55 | ×9.8 | 55.420 | 34.84 % | 2.520 | 5.872 | 3.457 |
| DDIM | 50 | 0.0 | 2.0 | 100 | 47.43 | 21.08 | ×19.6 | 32.317 | 51.88 % | 3.711 | 6.439 | 3.034 |
| DDIM stoch. | 50 | 0.5 | 2.0 | 100 | 47.47 | 21.07 | ×19.6 | 25.619 | 59.84 % | 4.356 | **6.614** | 2.918 |
| DDIM | 20 | 0.0 | 2.0 | 40 | 18.95 | 52.78 | ×49.1 | 8.358 | 79.22 % | 6.367 | 6.395 | 2.493 |
| DDIM stoch. | 20 | 0.5 | 2.0 | 40 | 19.05 | 52.51 | **×48.9** | 4.881 | 86.56 % | 7.327 | 6.143 | 2.294 |
| DDIM | 10 | 0.0 | 2.0 | 20 | **9.44** | **105.91** | **×98.6** | 3.813 | 93.28 % | 8.012 | 5.084 | 1.876 |

![Compromis vitesse, qualité et diversité](../results/figures/tradeoff_speed_quality_diversity_fashion_mnist_full.png)

### 4.2 Effet de la Classifier-Free Guidance ($w$) sur DDIM 50 étapes ($\eta = 0$)

| Guidance ($w$) | NFE | ms / image | FFD (↓) | Fidélité classe (↑) | Confiance moyenne | Classifier IS (↑) | Diversité features (↑) | NN Dist Real |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (incond.) | 50 | 24.36 | 6.759 | 9.53 % | 9.47 % | 5.296 | **11.262** | 2.434 |
| **1.0 (cond.)** | **50** | **24.43** | **1.600** | **82.34 %** | **79.09 %** | **7.015** | 5.912 | 2.118 |
| 2.0 | 100 | 47.43 | 32.317 | 51.88 % | 49.18 % | 3.711 | 6.439 | 3.034 |
| 3.0 | 100 | 47.37 | 70.930 | 30.16 % | 28.38 % | 2.187 | 5.509 | 3.580 |
| 5.0 | 100 | 47.43 | 94.585 | 19.69 % | 18.31 % | 1.847 | 4.763 | 3.985 |

![Exemples générés sur les 10 classes Fashion-MNIST](../results/samples/final_grid_fashion_mnist_full.png)

### 4.3 Analyse du compromis Vitesse / Qualité / Diversité
- **Zones optimales (*Sweet spots*)** :
  - **Qualité maximale + rapidité** : **DDIM 50 étapes avec $w = 1.0$** obtient le **meilleur FFD de toute la campagne (`1.600`)**, meilleur même que DDPM 1000 étapes (`2.559`), tout en étant **×38,1 plus rapide** (`24.43 ms/img` contre `930.82 ms/img`) et en offrant une meilleure diversité (`5.912` vs `4.722`).
  - **Vitesse extrême + haute fidélité** : **DDIM 10 étapes avec $w = 2.0$** atteint **93.28 % de fidélité de classe** et un FFD très bas (`3.813`) à **105.9 images/seconde** (**×98,6 plus rapide** que DDPM).
  - **Compromis qualité / diversité** : **DDIM stochastique ($\eta = 0.5$, 20 étapes, $w = 2.0$)** améliore systématiquement DDIM déterministe ($\eta = 0$) à budget égal (`FFD = 4.881` vs `8.358`, `Acc = 86.56 %` vs `79.22 %`, **×48,9 d'accélération**).
- **Interaction DDIM déterministe × CFG × *Static Clipping*** :
  - Un résultat expérimental marquant apparaît à $w \ge 2.0$ sur les longues trajectoires DDIM déterministes (50 à 200 étapes) : la qualité se dégrade (`FFD` passant de `1.60` à `32.3`, `70.9`, `94.6` pour $w = 1, 2, 3, 5$). Ce comportement est cohérent avec la littérature (*Imagen*, Saharia et al. 2022) : la guidance amplifie $\hat{\epsilon}_{\text{CFG}}$, pousse $\hat{x}_0$ hors de $[-1, 1]$, et le *clamping* statique répété sur une trajectoire déterministe accumule une saturation vers les extrêmes. L'ajout de bruit stochastique ($\eta = 0.5$ ou DDPM $\eta = 1.0$) ou la réduction du nombre de pas atténue nettement ce biais ; l'implémentation d'un *dynamic thresholding* constituerait l'amélioration directe suivante.
- **Coût caché de CFG** : passer de $w = 1.0$ à $w > 1.0$ double le nombre d'évaluations du U-Net par étape (`NFE × 2`, `24.4 ms/img` → `47.4 ms/img` à 50 étapes), ce qui renforce l'intérêt de coupler CFG avec un faible nombre de pas DDIM.
- **Absence de mémorisation** : la distance moyenne au plus proche voisin réel (`nn_dist_real`) reste entre `1.78` et `2.49` sur les bonnes configurations, confirmant que le modèle génère des variations originales plutôt que des copies exactes du jeu d'entraînement.

---

## 5. Démo interactive

Une application Gradio (`demo/app.py`) et un notebook interactif (`notebooks/05_demo_interactive.ipynb`) permettent de choisir une classe, la méthode (DDPM/DDIM), le nombre d'étapes et la guidance $w$, puis d'observer instantanément les images générées, la trajectoire de débruitage et le temps exact de génération.

---

## 6. Limites et perspectives

- **Résolution** : expériences centrées sur $28 \times 28$ (et architecture prête pour CIFAR-10 $32 \times 32$). Pour des images plus grandes, la diffusion dans un espace latent (VAE + Latent Diffusion) devient indispensable.
- **Accélération supplémentaire** : solveurs d'ordre supérieur (DPM-Solver++, UniPC) ou distillation progressive / Consistency Models pour descendre à 1–4 étapes sans perte de qualité.
- **Répartition du travail** : détaillée via les issues et commits du dépôt GitHub (voir `docs/GITHUB_WORKFLOW.md`).

---

## 7. Références

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models (DDPM)*. NeurIPS.
2. Song, J., Meng, C., & Ermon, S. (2020). *Denoising Diffusion Implicit Models (DDIM)*. ICLR 2021.
3. Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models* (Cosine Schedule). ICML.
4. Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. NeurIPS Workshop on DGMs.
5. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*.
