# Résultats des expériences (`results/`)

Ce dossier rassemble les sorties légères et exploitables pour le rapport final (sans jamais y déposer de checkpoints lourds `.pt`) :

- `results/figures/` : courbes de perte et de mémoire GPU (`training_curves_*.png`), compromis vitesse / qualité / diversité (`tradeoff_speed_quality_diversity_*.png`), planches comparatives DDPM vs DDIM (`comparison_steps_*.png`), effet de la guidance (`comparison_guidance_*.png`) et trajectoires de débruitage (`denoising_trajectory_*.png`).
- `results/tables/` : tableaux CSV des benchmarks (`benchmark_*.csv`) et résumés JSON d'entraînement (`train_summary_*.json`).
- `results/samples/` : grilles d'images générées au fil des époques et grille finale.
