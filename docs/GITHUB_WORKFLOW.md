# Organisation GitHub et carnet de bord d'équipe (`GITHUB_WORKFLOW.md`)

Ce guide reprend les 4 règles attendues pour l'évaluation du dépôt GitHub :
1. **Ne pas déposer de gros fichiers de données ou de modèles dans Git** (`data/raw/`, `checkpoints/`, `*.pt` sont bloqués par `.gitignore`).
2. **Faire des commits réguliers avec des messages précis** (format *Conventional Commits*).
3. **Utiliser des GitHub Issues pour répartir les tâches**.
4. **Assurer une contribution visible de chaque membre** (branches + Pull Requests + attribution d'issues).

---

## 1. Modèle d'Issues GitHub prêt à créer pour répartir le projet

Créez ces issues dans l'onglet **Issues** de votre dépôt GitHub et assignez chaque membre :

- **Issue #1 — Données et exploration (`01_donnees_exploration.ipynb`)**
  - Vérifier le téléchargement Fashion-MNIST, la normalisation $[-1, 1]$ et les figures linéaire vs cosinus.
  - Compléter `data/DATASHEET.md` si un prétraitement évolue.
- **Issue #2 — Baseline rapide 4 classes (`02_baseline_ddpm.ipynb`)**
  - Exécuter `configs/baseline_subset.yaml` sur Colab/Kaggle, relever la VRAM GPU et commiter les figures légères dans `results/`.
- **Issue #3 — Modèle complet U-Net + CFG + EMA (`03_modele_cfg_unet.ipynb`)**
  - Entraîner `configs/fashion_mnist_full.yaml`, enregistrer les courbes de perte & VRAM et les grilles d'exemples dans `results/`.
- **Issue #4 — Benchmark Vitesse / Qualité / Diversité (`04_evaluation_vitesse_qualite_diversite.ipynb`)**
  - Exécuter `src/evaluate.py`, exporter `results/tables/benchmark_fashion_mnist_full.csv` et analyser l'effet du nombre d'étapes DDIM et de la guidance $w$.
- **Issue #5 — Démo interactive et courte vidéo (`demo/` & `05_demo_interactive.ipynb`)**
  - Tester l'application Gradio sur le meilleur checkpoint et enregistrer la courte vidéo de démonstration (< 10 Mo).
- **Issue #6 — Rapport final et documentation (`report/` & `docs/`)**
  - Reporter les résultats finaux dans `report/rapport_final.md` et `README.md`, relire `docs/MODEL_CARD.md` et `docs/ETHICS.md`.
- **Issue #7 (Bonus) — Extension CIFAR-10 (`configs/cifar10_extension.yaml`)**
  - Si le budget GPU le permet, lancer une expérience couleur $32 \times 32$ et comparer les temps/VRAM.

---

## 2. Conventions de commits et de branches

```bash
# Créer une branche par tâche/issue
git checkout -b feat/issue-2-baseline-ddpm

# Commits atomiques et explicites
git commit -m "feat(train): log peak GPU VRAM per epoch and save curve (#2)"
git commit -m "docs(results): add baseline DDPM vs DDIM comparison figure (#2)"
```

Préfixes recommandés : `feat:`, `fix:`, `exp:` (résultats d'expériences), `docs:`, `refactor:`, `test:`.

## 3. Contrôle avant chaque `git push`

```bash
# Vérifier qu'aucun fichier volumineux (> 5 Mo) n'est suivi
git status
```
Ne jamais forcer l'ajout (`git add -f`) d'un fichier `.pt`, `.pth` ou du dossier `data/raw/`.
