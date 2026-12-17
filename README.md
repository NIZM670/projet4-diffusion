# Projet 4 — Comprendre et accélérer la diffusion

> **En une phrase :** Construire un petit modèle de diffusion conditionnel (U-Net compact sur Fashion-MNIST $28 \times 28$), puis réduire drastiquement le nombre d'étapes de génération en comparant **DDPM**, **DDIM** et la **Classifier-Free Guidance (CFG)** selon le compromis **vitesse / qualité / diversité**.

Optimisé pour **Google Colab (GPU T4)** et **Kaggle (GPU T4 / P100)**, tout en restant 100 % reproductible en local.

---

## Arborescence du dépôt

```text
projet4-diffusion/
├── README.md                  # Présentation, installation, lancement et résultats principaux
├── requirements.txt           # Dépendances Python (compatible Colab / Kaggle / local)
├── LICENSE                    # Licence MIT du code
├── configs/                   # Paramètres des expériences (YAML)
│   ├── baseline_subset.yaml   # Démarrage rapide : 4 classes, 16 000 images
│   ├── fashion_mnist_full.yaml# Modèle complet : 10 classes, 60 000 images, cosinus + CFG + EMA
│   └── cifar10_extension.yaml # Extension optionnelle : CIFAR-10 (32x32 RGB)
├── data/                      # Script de téléchargement et fiche des données (sans données lourdes)
│   ├── download_data.py
│   └── DATASHEET.md
├── src/                       # Code réutilisable du projet
│   ├── data.py                # Chargement Fashion-MNIST / CIFAR-10 + filtrage par classes
│   ├── unet.py                # U-Net compact conditionnel (temps + classe + attention 7x7)
│   ├── diffusion.py           # Diffusion avant, DDPM, DDIM accéléré et Classifier-Free Guidance
│   ├── metrics.py             # Classifieur CNN d'évaluation, FFD (mini-FID), précision et diversité
│   ├── train.py               # Entraînement AMP FP16, EMA et suivi mémoire GPU
│   ├── evaluate.py            # Benchmark systématique DDPM vs DDIM & CFG + export figures/CSV
│   └── utils.py               # Reproductibilité, suivi VRAM, EMA, checkpoints et grilles PNG
├── notebooks/                 # Notebooks numérotés prêts pour Google Colab & Kaggle
│   ├── 01_donnees_exploration.ipynb
│   ├── 02_baseline_ddpm.ipynb
│   ├── 03_modele_cfg_unet.ipynb
│   ├── 04_evaluation_vitesse_qualite_diversite.ipynb
│   └── 05_demo_interactive.ipynb
├── demo/                      # Application interactive Gradio et guide vidéo
│   ├── app.py
│   └── README.md
├── results/                   # Figures, tableaux CSV et grilles générées (légers)
│   ├── figures/
│   ├── tables/
│   └── samples/
├── report/                    # Rapport final structuré
│   └── rapport_final.md
├── docs/                      # Licences, fiche du modèle, réflexion éthique et workflow GitHub
│   ├── MODEL_CARD.md
│   ├── ETHICS.md
│   ├── LICENSES.md
│   └── GITHUB_WORKFLOW.md
└── tests/                     # Tests unitaires (architecture, diffusion, configs)
    └── test_smoke.py
```

---

## Démarrage rapide sur Google Colab / Kaggle (Recommandé)

1. Activez l'accélérateur matériel **GPU (T4)** dans Colab (`Exécution > Modifier le type d'exécution > T4 GPU`) ou Kaggle (`Accelerator > GPU T4 x2 / P100`).
2. Ouvrez et exécutez les notebooks dans l'ordre :
   - [`notebooks/01_donnees_exploration.ipynb`](notebooks/01_donnees_exploration.ipynb) — Exploration Fashion-MNIST & comparaison des plannings linéaire vs cosinus.
   - [`notebooks/02_baseline_ddpm.ipynb`](notebooks/02_baseline_ddpm.ipynb) — Baseline rapide (4 classes, 16 000 images, ~3 min sur T4).
   - [`notebooks/03_modele_cfg_unet.ipynb`](notebooks/03_modele_cfg_unet.ipynb) — Entraînement complet (10 classes, 60 000 images, ~10 min sur T4 en FP16).
   - [`notebooks/04_evaluation_vitesse_qualite_diversite.ipynb`](notebooks/04_evaluation_vitesse_qualite_diversite.ipynb) — Benchmark DDPM vs DDIM & CFG, export des figures et tableaux dans `results/`.
   - [`notebooks/05_demo_interactive.ipynb`](notebooks/05_demo_interactive.ipynb) — Démo interactive (widgets + lien public Gradio).

> **Note Colab** : chaque notebook inclut une cellule d'initialisation qui détecte l'environnement, clone votre dépôt si nécessaire, vérifie la VRAM GPU et installe uniquement les bibliothèques manquantes.

---

## Installation et lancement en ligne de commande (Local ou terminal Colab)

```bash
# 1. Créer un environnement virtuel et installer les dépendances
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
pip install -r requirements.txt

# 2. Télécharger les données (ignorées par Git)
python data/download_data.py --dataset fashion_mnist

# 3. Entraîner la baseline rapide (4 classes, 16 000 images)
python -m src.train --config configs/baseline_subset.yaml

# 4. Entraîner le modèle complet Fashion-MNIST (10 classes, 60 000 images)
python -m src.train --config configs/fashion_mnist_full.yaml

# 5. Lancer le benchmark complet DDPM vs DDIM & CFG
python -m src.evaluate --checkpoint checkpoints/fashion_mnist_full/best.pt

# 6. Lancer l'application interactive Gradio
python demo/app.py --checkpoint checkpoints/fashion_mnist_full/best.pt
```

---

## Résultats principaux (à compléter après exécution sur GPU)

Exécutez le notebook `04_evaluation_vitesse_qualite_diversite.ipynb` (ou `python -m src.evaluate`) puis reportez les valeurs exactes issues de `results/tables/benchmark_fashion_mnist_full.csv` :

| Méthode | Étapes | Guidance ($w$) | Temps / image (ms) | Accélération | FFD (↓) | Fidélité classe (↑) | Diversité features (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DDPM** (référence) | 1000 | 2.0 | _à remplir_ | ×1.0 | _à remplir_ | _à remplir_ | _à remplir_ |
| **DDIM** ($\eta=0$) | 100 | 2.0 | _à remplir_ | ~×10 | _à remplir_ | _à remplir_ | _à remplir_ |
| **DDIM** ($\eta=0$) | 50 | 2.0 | _à remplir_ | ~×20 | _à remplir_ | _à remplir_ | _à remplir_ |
| **DDIM** ($\eta=0$) | 20 | 2.0 | _à remplir_ | ~×50 | _à remplir_ | _à remplir_ | _à remplir_ |
| **DDIM** ($\eta=0$) | 10 | 2.0 | _à remplir_ | ~×100 | _à remplir_ | _à remplir_ | _à remplir_ |

---

## Bonnes pratiques GitHub suivies par l'équipe

- **Aucun fichier lourd dans Git** : `data/raw/`, `checkpoints/` et `*.pt` sont exclus via `.gitignore`.
- **Reproductibilité** : toutes les expériences sont pilotées par les fichiers YAML dans `configs/`.
- **Organisation collaborative** : voir [`docs/GITHUB_WORKFLOW.md`](docs/GITHUB_WORKFLOW.md) pour les modèles d'issues et les conventions de commits.
