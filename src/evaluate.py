"""Benchmark complet DDPM vs DDIM et Classifier-Free Guidance (vitesse / qualité / diversité).

Usage :
    python -m src.evaluate --checkpoint checkpoints/fashion_mnist_full/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import get_dataloaders
from .metrics import (
    evaluate_generated_batch,
    extract_features_from_loader,
    train_or_load_eval_classifier,
)
from .train import build_model_and_diffusion
from .utils import (
    EMA,
    get_device,
    load_checkpoint,
    load_config,
    save_image_grid,
    set_seed,
    tensor_to_display_images,
)


def _generate_balanced_batch(
    diffusion,
    model,
    num_classes: int,
    samples_per_class: int,
    in_channels: int,
    image_size: int,
    method: str,
    num_steps: int,
    guidance_scale: float,
    eta: float,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, float, float, int]:
    """Génère un jeu équilibré sur toutes les classes et mesure la vitesse réelle."""
    all_labels = torch.arange(num_classes, device=device).repeat_interleave(samples_per_class)
    total = all_labels.shape[0]
    imgs_chunks: List[torch.Tensor] = []
    total_sec = 0.0
    total_nfe = 0

    for idx, start in enumerate(range(0, total, batch_size)):
        lbl_chunk = all_labels[start : start + batch_size]
        shape = (lbl_chunk.shape[0], in_channels, image_size, image_size)
        res = diffusion.sample(
            model=model,
            shape=shape,
            method=method,
            labels=lbl_chunk,
            guidance_scale=guidance_scale,
            num_steps=num_steps,
            eta=eta,
            seed=seed + idx,
        )
        imgs_chunks.append(res.images.cpu())
        total_sec += res.elapsed_sec
        total_nfe = res.nfe

    all_imgs = torch.cat(imgs_chunks, dim=0)
    ms_per_img = (total_sec / total) * 1000.0
    return all_imgs, all_labels.cpu(), total_sec, ms_per_img, total_nfe


def plot_tradeoff_figures(df: pd.DataFrame, save_path: Path, exp_name: str) -> Path:
    """Produit la figure synthétique Vitesse vs Qualité (FFD) vs Fidélité & Diversité."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # 1) Compromis Vitesse (ms/img) vs Qualité (FFD, plus bas = meilleur) à guidance fixe
    ref_w = 2.0 if 2.0 in df["guidance_scale"].values else df["guidance_scale"].median()
    sub_w = df[df["guidance_scale"] == ref_w]
    for method, grp in sub_w.groupby("method"):
        grp_sorted = grp.sort_values("num_steps")
        axes[0].plot(
            grp_sorted["ms_per_image"],
            grp_sorted["ffd"],
            marker="o",
            linewidth=2,
            label=f"{method.upper()}",
        )
        for _, row in grp_sorted.iterrows():
            axes[0].annotate(
                f"{int(row['num_steps'])} st",
                (row["ms_per_image"], row["ffd"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Temps moyen par image (ms, échelle log)")
    axes[0].set_ylabel("FFD / mini-FID (plus bas = meilleur)")
    axes[0].set_title(f"Vitesse vs Qualité (w={ref_w})")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2) Effet de la Guidance w sur Fidélité de classe vs Diversité (DDIM 50 étapes)
    ddim_rows = df[df["method"] == "ddim"]
    if not ddim_rows.empty:
        ref_step = 50 if 50 in ddim_rows["num_steps"].values else int(ddim_rows["num_steps"].median())
        sub_s = ddim_rows[ddim_rows["num_steps"] == ref_step].sort_values("guidance_scale")
        ax2 = axes[1]
        ax2_twin = ax2.twinx()
        l1 = ax2.plot(
            sub_s["guidance_scale"],
            sub_s["class_accuracy"] * 100.0,
            marker="o",
            color="#2563eb",
            linewidth=2,
            label="Fidélité classe (%)",
        )
        l2 = ax2_twin.plot(
            sub_s["guidance_scale"],
            sub_s["feature_diversity"],
            marker="s",
            linestyle="--",
            color="#dc2626",
            linewidth=2,
            label="Diversité intra-classe",
        )
        ax2.set_xlabel("Échelle de Guidance (w)")
        ax2.set_ylabel("Précision de classe (%)", color="#2563eb")
        ax2_twin.set_ylabel("Diversité features (L2)", color="#dc2626")
        ax2.set_title(f"Effet de la Guidance (DDIM {ref_step} étapes)")
        ax2.grid(True, alpha=0.3)
        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax2.legend(lines, labels, loc="best")

    # 3) Facteur d'accélération par rapport à DDPM
    ddpm_rows = sub_w[sub_w["method"] == "ddpm"]
    ddim_sub = sub_w[sub_w["method"] == "ddim"].sort_values("num_steps")
    if not ddpm_rows.empty and not ddim_sub.empty:
        ddpm_ms = float(ddpm_rows["ms_per_image"].max())
        speedups = ddpm_ms / ddim_sub["ms_per_image"]
        bars = axes[2].bar([f"{int(s)} ét." for s in ddim_sub["num_steps"]], speedups, color="#16a34a", alpha=0.85)
        for bar, val in zip(bars, speedups):
            axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"×{val:.1f}", ha="center", fontsize=9)
        axes[2].set_ylabel("Facteur d'accélération vs DDPM")
        axes[2].set_xlabel("Nombre d'étapes DDIM")
        axes[2].set_title("Accélération obtenue avec DDIM")
        axes[2].grid(True, axis="y", alpha=0.3)
    else:
        axes[2].axis("off")

    fig.suptitle(f"Compromis Vitesse / Qualité / Diversité — {exp_name}", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_visual_comparisons(
    diffusion,
    model,
    metadata: Dict[str, Any],
    figures_dir: Path,
    exp_name: str,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Path]:
    """Génère trois planches visuelles : étapes DDIM vs DDPM, échelle CFG w, et trajectoire."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    n_show = min(metadata["num_classes"], 5)
    labels = torch.arange(n_show, device=device)
    class_names = [metadata["class_names"][i] for i in range(n_show)]
    shape = (n_show, metadata["in_channels"], metadata["image_size"], metadata["image_size"])
    paths: Dict[str, Path] = {}

    # 1) Comparaison du nombre d'étapes (même bruit initial)
    configs_steps = [
        ("DDIM 10 ét.", "ddim", 10, 0.0),
        ("DDIM 20 ét.", "ddim", 20, 0.0),
        ("DDIM 50 ét.", "ddim", 50, 0.0),
        ("DDIM 100 ét.", "ddim", 100, 0.0),
        (f"DDPM {diffusion.timesteps} ét.", "ddpm", diffusion.timesteps, 1.0),
    ]
    fig, axes = plt.subplots(
        len(configs_steps), n_show, figsize=(n_show * 1.8, len(configs_steps) * 1.8), squeeze=False
    )
    for r, (name, method, steps, eta) in enumerate(configs_steps):
        res = diffusion.sample(
            model, shape, method=method, labels=labels, guidance_scale=2.0, num_steps=steps, eta=eta, seed=seed
        )
        imgs = tensor_to_display_images(res.images)
        for c in range(n_show):
            ax = axes[r, c]
            ax.axis("off")
            if imgs.shape[-1] == 1:
                ax.imshow(imgs[c, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(imgs[c])
            if r == 0:
                ax.set_title(class_names[c], fontsize=9)
            if c == 0:
                ax.text(
                    -0.12,
                    0.5,
                    f"{name}\n({res.elapsed_sec:.2f}s)",
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold",
                )
    plt.suptitle(f"Comparaison DDIM vs DDPM (même graine, w=2.0) — {exp_name}", fontsize=11)
    plt.tight_layout()
    p_steps = figures_dir / f"comparison_steps_{exp_name}.png"
    fig.savefig(p_steps, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["steps"] = p_steps

    # 2) Comparaison de la Guidance w
    w_values = [0.0, 1.0, 2.0, 3.0, 5.0]
    fig, axes = plt.subplots(
        len(w_values), n_show, figsize=(n_show * 1.8, len(w_values) * 1.8), squeeze=False
    )
    for r, w in enumerate(w_values):
        res = diffusion.sample_ddim(
            model, shape, labels=labels, guidance_scale=w, num_steps=50, eta=0.0, seed=seed
        )
        imgs = tensor_to_display_images(res.images)
        for c in range(n_show):
            ax = axes[r, c]
            ax.axis("off")
            if imgs.shape[-1] == 1:
                ax.imshow(imgs[c, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(imgs[c])
            if r == 0:
                ax.set_title(class_names[c], fontsize=9)
            if c == 0:
                ax.text(
                    -0.12,
                    0.5,
                    f"w = {w:.1f}",
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=9,
                    fontweight="bold",
                )
    plt.suptitle(f"Effet de la Classifier-Free Guidance (DDIM 50 étapes) — {exp_name}", fontsize=11)
    plt.tight_layout()
    p_cfg = figures_dir / f"comparison_guidance_{exp_name}.png"
    fig.savefig(p_cfg, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["guidance"] = p_cfg

    # 3) Trajectoire progressive de débruitage
    res_traj = diffusion.sample_ddim(
        model,
        shape,
        labels=labels,
        guidance_scale=2.5,
        num_steps=50,
        eta=0.0,
        return_trajectory=True,
        trajectory_frames=7,
        seed=seed,
    )
    n_frames = len(res_traj.trajectory)
    fig, axes = plt.subplots(
        n_show, n_frames, figsize=(n_frames * 1.6, n_show * 1.6), squeeze=False
    )
    for f_idx, (t_val, frame_tensor) in enumerate(res_traj.trajectory):
        imgs = tensor_to_display_images(frame_tensor)
        for r in range(n_show):
            ax = axes[r, f_idx]
            ax.axis("off")
            if imgs.shape[-1] == 1:
                ax.imshow(imgs[r, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(imgs[r])
            if r == 0:
                ax.set_title(f"t = {t_val}", fontsize=9)
            if f_idx == 0:
                ax.text(
                    -0.12,
                    0.5,
                    class_names[r],
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold",
                )
    plt.suptitle(f"Débruitage progressif (DDIM 50 étapes, w=2.5) — {exp_name}", fontsize=11)
    plt.tight_layout()
    p_traj = figures_dir / f"denoising_trajectory_{exp_name}.png"
    fig.savefig(p_traj, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["trajectory"] = p_traj

    return paths


def run_evaluation(
    checkpoint_path: str | Path,
    config_path: Optional[str | Path] = None,
    classifier_epochs: int = 6,
    samples_per_class_override: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Exécute la campagne complète d'évaluation et exporte tableaux CSV et figures."""
    device = get_device()
    ckpt = load_checkpoint(checkpoint_path, device=device)
    cfg = load_config(config_path) if config_path is not None else ckpt["config"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_loader, test_loader, metadata = get_dataloaders(cfg, download=True)
    model, diffusion = build_model_and_diffusion(cfg, metadata, device)

    if ckpt.get("ema_state_dict") is not None:
        ema = EMA(model)
        ema.load_state_dict(ckpt["ema_state_dict"])
        eval_model = ema.shadow.to(device).eval()
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        eval_model = model.eval()

    exp_name = cfg.get("experiment_name", "diffusion_exp")
    results_dir = Path(cfg["training"].get("results_dir", "results"))
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1) Classifieur CNN d'évaluation (cache local hors Git)
    clf_cache = Path("checkpoints") / f"eval_cnn_{metadata['dataset']}_{metadata['num_classes']}cls.pt"
    clf, clf_acc = train_or_load_eval_classifier(
        train_loader=train_loader,
        test_loader=test_loader,
        in_channels=metadata["in_channels"],
        num_classes=metadata["num_classes"],
        device=device,
        cache_path=clf_cache,
        epochs=classifier_epochs,
    )
    if verbose:
        print(f"Classifieur d'évaluation prêt (précision sur test réel : {clf_acc * 100:.2f}%)")

    real_feats, _ = extract_features_from_loader(clf, test_loader, device=device, max_samples=2000)

    # 2) Grille d'expériences DDPM / DDIM / CFG
    ecfg = cfg["evaluation"]
    samples_per_class = int(samples_per_class_override or ecfg.get("samples_per_class", 64))
    eval_bs = int(ecfg.get("eval_batch_size", 128))
    guidance_scales = [float(w) for w in ecfg.get("guidance_scales", [0.0, 1.0, 2.0, 3.0])]

    rows: List[Dict[str, Any]] = []
    ref_w = 2.0 if 2.0 in guidance_scales else guidance_scales[min(1, len(guidance_scales) - 1)]

    for m_entry in ecfg["methods"]:
        m_name = str(m_entry["name"])
        eta = float(m_entry.get("eta", 1.0 if m_name == "ddpm" else 0.0))
        for steps in m_entry["steps"]:
            # Pour éviter un coût explosif sur DDPM 1000 étapes, on balaye w surtout sur DDIM 50 étapes
            w_list = guidance_scales if (m_name == "ddim" and int(steps) == 50) else [ref_w]
            for w in w_list:
                gen_imgs, req_labels, total_sec, ms_per_img, nfe = _generate_balanced_batch(
                    diffusion=diffusion,
                    model=eval_model,
                    num_classes=metadata["num_classes"],
                    samples_per_class=samples_per_class,
                    in_channels=metadata["in_channels"],
                    image_size=metadata["image_size"],
                    method=m_name,
                    num_steps=int(steps),
                    guidance_scale=w,
                    eta=eta,
                    batch_size=eval_bs,
                    device=device,
                    seed=seed,
                )
                metrics = evaluate_generated_batch(clf, gen_imgs, req_labels, real_feats, device=device)
                row = {
                    "experiment": exp_name,
                    "method": m_name,
                    "num_steps": int(steps),
                    "eta": eta,
                    "guidance_scale": w,
                    "nfe": nfe,
                    "total_sec": round(total_sec, 3),
                    "ms_per_image": round(ms_per_img, 3),
                    "images_per_sec": round(1000.0 / max(ms_per_img, 1e-6), 2),
                    **metrics,
                }
                rows.append(row)
                if verbose:
                    print(
                        f"  {m_name:15s} | steps={int(steps):4d} | w={w:.1f} | "
                        f"{ms_per_img:6.2f} ms/img | FFD={metrics['ffd']:6.2f} | "
                        f"Acc={metrics['class_accuracy']*100:5.1f}% | Div={metrics['feature_diversity']:.3f}"
                    )

    df = pd.DataFrame(rows)
    csv_path = tables_dir / f"benchmark_{exp_name}.csv"
    df.to_csv(csv_path, index=False)

    tradeoff_path = plot_tradeoff_figures(df, figures_dir / f"tradeoff_speed_quality_diversity_{exp_name}.png", exp_name)
    vis_paths = plot_visual_comparisons(diffusion, eval_model, metadata, figures_dir, exp_name, device, seed=seed)

    # Grille finale d'exemples variés (DDIM 50 étapes, w=2.0)
    per_cls = 4
    sample_labels = torch.arange(metadata["num_classes"], device=device).repeat_interleave(per_cls)
    res_final = diffusion.sample_ddim(
        eval_model,
        shape=(sample_labels.shape[0], metadata["in_channels"], metadata["image_size"], metadata["image_size"]),
        labels=sample_labels,
        guidance_scale=2.0,
        num_steps=50,
        eta=0.0,
        seed=seed,
    )
    save_image_grid(
        res_final.images,
        results_dir / "samples" / f"final_grid_{exp_name}.png",
        nrow=per_cls * 2 if metadata["num_classes"] <= 5 else metadata["num_classes"],
        title=f"Exemples finaux ({exp_name}, DDIM 50 étapes, w=2.0, {res_final.elapsed_sec:.2f}s)",
        labels=[metadata["class_names"][int(c)] for c in sample_labels.cpu().tolist()],
    )

    if verbose:
        print(f"\nTableau CSV exporté : {csv_path}")
        print(f"Figure compromis : {tradeoff_path}")
        for k, v in vis_paths.items():
            print(f"Planche {k} : {v}")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluer et comparer DDPM, DDIM et CFG.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin du checkpoint (.pt).")
    parser.add_argument("--config", type=str, default=None, help="Config YAML optionnelle (sinon celle du checkpoint).")
    parser.add_argument("--clf-epochs", type=int, default=6, help="Époques d'entraînement du classifieur CNN d'évaluation.")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Nombre d'images générées par classe.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        classifier_epochs=args.clf_epochs,
        samples_per_class_override=args.samples_per_class,
    )
