# Rapport final — Projet 4 : Comprendre et accélérer la diffusion

**Équipe :** _[Noms et prénoms des membres]_  
**Date :** _[Date de rendu]_  
**Dépôt GitHub :** https://github.com/NIZM670/projet4-diffusion

---

## 1. Résumé exécutif

Ce projet vise à comprendre expérimentalement le fonctionnement d'un modèle de diffusion génératif puis à réduire drastiquement son temps d'inférence. Nous avons implémenté et entraîné un **U-Net compact conditionnel** (~1,8 M de paramètres) sur **Fashion-MNIST** ($28 \times 28$ en niveaux de gris), en combinant :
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

| Variante | Config | Classes / Images | Paramètres | Pic VRAM GPU | Temps d'entraînement |
|---|---|---|---:|---:|---:|
| Baseline rapide | `baseline_subset.yaml` | 4 classes / 16 000 | ~1,0 M | _à remplir (Mo)_ | _à remplir (min)_ |
| Modèle complet | `fashion_mnist_full.yaml` | 10 classes / 60 000 | ~1,8 M | _à remplir (Mo)_ | _à remplir (min)_ |
| Extension (optionnelle) | `cifar10_extension.yaml` | 10 classes / 50 000 | ~4,8 M | _à remplir (Mo)_ | _à remplir (min)_ |

### 2.3 Stratégies d'échantillonnage comparées
- **DDPM** ($T = 1000$ étapes) : chaîne de Markov stochastique inverse, référence en diversité mais lente.
- **DDIM** ($S \in \{10, 20, 50, 100, 200\}$ étapes) : processus non-markovien déterministe ($\eta = 0$) ou partiellement stochastique ($\eta = 0.5$) qui réutilise exactement les mêmes poids entraînés.
- **Classifier-Free Guidance (CFG)** :
  $$\hat{\epsilon}_{\text{CFG}}(x_t, t, y) = \hat{\epsilon}_\theta(x_t, t, \varnothing) + w \cdot \bigl(\hat{\epsilon}_\theta(x_t, t, y) - \hat{\epsilon}_\theta(x_t, t, \varnothing)\bigr)$$

---

## 3. Protocole d'évaluation : Vitesse, Qualité et Diversité

Pour évaluer objectivement des images $28 \times 28$ en niveaux de gris (où un InceptionV3 ImageNet est mal adapté), nous utilisons un **classifieur CNN d'évaluation** dédié entraîné sur Fashion-MNIST (`src/metrics.py`, précision test ~91–92 %) :
1. **Vitesse** : temps moyen par image (`ms/img`), débit (`images/s`), NFE et facteur d'accélération vs DDPM.
2. **Qualité distributionnelle (`FFD`)** : distance de Fréchet entre les embeddings CNN des images réelles et générées (mini-FID, plus bas = meilleur).
3. **Fidélité de classe (`Class Accuracy`)** : proportion d'images générées reconnues par le classifieur dans la classe demandée.
4. **Diversité (`Feature Diversity` & `NN Dist Real`)** : distance L2 moyenne intra-classe dans l'espace des features (détecte l'effondrement de mode) et distance au plus proche voisin réel (vérifie l'absence de simple recopie).

---

## 4. Résultats expérimentaux

### 4.1 Comparaison DDPM vs DDIM (à $w = 2.0$ fixe)

> Copier ici les lignes pertinentes de `results/tables/benchmark_fashion_mnist_full.csv` et insérer `results/figures/tradeoff_speed_quality_diversity_fashion_mnist_full.png` ainsi que `results/figures/comparison_steps_fashion_mnist_full.png`.

| Méthode | Étapes | $\eta$ | NFE | ms / image | Accélération | FFD (↓) | Fidélité classe (↑) | Classifier IS (↑) | Diversité (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDPM | 1000 | 1.0 | 2000 | _..._ | ×1.0 | _..._ | _..._ | _..._ | _..._ |
| DDIM | 200 | 0.0 | 400 | _..._ | _..._ | _..._ | _..._ | _..._ | _..._ |
| DDIM | 100 | 0.0 | 200 | _..._ | _..._ | _..._ | _..._ | _..._ | _..._ |
| DDIM | 50 | 0.0 | 100 | _..._ | _..._ | _..._ | _..._ | _..._ | _..._ |
| DDIM | 20 | 0.0 | 40 | _..._ | _..._ | _..._ | _..._ | _..._ | _..._ |
| DDIM | 10 | 0.0 | 20 | _..._ | _..._ | _..._ | _..._ | _..._ | _..._ |

### 4.2 Effet de la Classifier-Free Guidance ($w$) sur DDIM 50 étapes

> Insérer `results/figures/comparison_guidance_fashion_mnist_full.png`.

| Guidance ($w$) | NFE | FFD (↓) | Fidélité classe (↑) | Confiance moyenne | Diversité features (↑) | Diversité pixels (↑) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (incond.) | 50 | _..._ | _..._ | _..._ | _..._ | _..._ |
| 1.0 (cond.) | 50 | _..._ | _..._ | _..._ | _..._ | _..._ |
| 2.0 | 100 | _..._ | _..._ | _..._ | _..._ | _..._ |
| 3.0 | 100 | _..._ | _..._ | _..._ | _..._ | _..._ |
| 5.0 | 100 | _..._ | _..._ | _..._ | _..._ | _..._ |

### 4.3 Analyse du compromis Vitesse / Qualité / Diversité
- **Zone optimale (Sweet spot)** : _[Commenter le point d'équilibre observé, typiquement DDIM 20 à 50 étapes avec $w \in [1.5, 2.5]$ : accélération ×20 à ×50 par rapport à DDPM avec une qualité très proche.]_
- **Limite des très faibles pas (5–10 étapes)** : _[Commenter l'apparition de flou ou d'artefacts lorsque le pas de discrétisation devient trop grand.]_
- **Effet de sur-guidance ($w \ge 5.0$)** : _[Commenter le gain en fidélité de classe au prix d'une perte de diversité et d'un contraste excessif.]_
- **Coût caché de CFG** : _[Rappeler que $w > 1$ double le nombre d'évaluations réseau (NFE × 2) par étape, d'où l'intérêt de combiner CFG avec DDIM.]_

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
