"""Script et fonctions d'entraînement du modèle de diffusion U-Net compact.

Usage en ligne de commande :
    python -m src.train --config configs/baseline_subset.yaml
    python -m src.train --config configs/fashion_mnist_full.yaml --epochs 35
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm

from .data import get_dataloaders
from .diffusion import GaussianDiffusion
from .unet import CompactUNet
from .utils import (
    EMA,
    count_parameters,
    detect_runtime,
    format_gpu_memory,
    get_device,
    get_gpu_memory_stats,
    load_checkpoint,
    load_config,
    reset_gpu_peak_memory,
    save_checkpoint,
    save_image_grid,
    set_seed,
)


def build_model_and_diffusion(
    cfg: Dict[str, Any],
    metadata: Dict[str, Any],
    device: torch.device,
) -> tuple[CompactUNet, GaussianDiffusion]:
    """Instancie le U-Net compact et le processus de diffusion d'après la config."""
    mcfg = cfg["model"]
    dcfg = cfg["diffusion"]

    model = CompactUNet(
        in_channels=metadata["in_channels"],
        base_channels=int(mcfg["base_channels"]),
        channel_mults=tuple(mcfg["channel_mults"]),
        time_emb_dim=int(mcfg["time_emb_dim"]),
        num_classes=metadata["num_classes"],
        dropout=float(mcfg.get("dropout", 0.1)),
        use_attention_bottleneck=bool(mcfg.get("use_attention_bottleneck", True)),
    ).to(device)

    diffusion = GaussianDiffusion(
        timesteps=int(dcfg["timesteps"]),
        schedule=str(dcfg.get("schedule", "cosine")),
        beta_start=float(dcfg.get("beta_start", 1e-4)),
        beta_end=float(dcfg.get("beta_end", 0.02)),
    ).to(device)

    return model, diffusion


def plot_training_curves(history: Dict[str, List[float]], save_path: Path, exp_name: str) -> Path:
    """Sauvegarde les courbes de perte d'entraînement et de pic VRAM GPU."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=1.8, color="#2563eb")
    axes[0].set_title(f"Perte MSE de débruitage ({exp_name})")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte MSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["peak_vram_mb"], marker="s", linewidth=1.8, color="#dc2626")
    axes[1].set_title("Suivi du pic mémoire GPU (VRAM)")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Pic VRAM (Mo)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def train_diffusion(
    cfg: Dict[str, Any],
    resume_path: Optional[str | Path] = None,
    override_epochs: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Boucle d'entraînement complète avec AMP FP16, EMA et suivi mémoire GPU."""
    set_seed(int(cfg.get("seed", 42)))
    device = get_device()
    reset_gpu_peak_memory()

    train_loader, _, metadata = get_dataloaders(cfg, download=True)
    model, diffusion = build_model_and_diffusion(cfg, metadata, device)

    tcfg = cfg["training"]
    epochs = int(override_epochs if override_epochs is not None else tcfg["epochs"])
    lr = float(tcfg["lr"])
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"
    ema_decay = float(tcfg.get("ema_decay", 0.999))
    cfg_dropout = float(cfg["diffusion"].get("cfg_dropout_prob", 0.1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = EMA(model, decay=ema_decay)

    start_epoch = 1
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "epoch_sec": [],
        "peak_vram_mb": [],
    }

    if resume_path is not None and Path(resume_path).exists():
        ckpt = load_checkpoint(resume_path, device=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"])
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if ckpt.get("history"):
            history = ckpt["history"]

    exp_name = cfg.get("experiment_name", "diffusion_exp")
    ckpt_dir = Path(tcfg.get("checkpoint_dir", f"checkpoints/{exp_name}"))
    results_dir = Path(tcfg.get("results_dir", "results"))
    samples_dir = results_dir / "samples"
    figures_dir = results_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    num_params = count_parameters(model)
    if verbose:
        print(f"=== Expérience : {exp_name} ({detect_runtime()}) ===")
        print(f"Périphérique : {device} | AMP FP16 : {use_amp}")
        print(f"Dataset : {metadata['dataset']} | Train : {metadata['train_size']} images | Classes : {metadata['num_classes']}")
        print(f"Paramètres U-Net compact : {num_params:,} (~{num_params / 1e6:.2f}M)")
        print(f"Mémoire avant entraînement : {format_gpu_memory()}")

    best_loss = float("inf")
    best_ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"
    sample_every = int(tcfg.get("sample_every_epochs", 5))

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Époque {epoch}/{epochs}", disable=not verbose, leave=False)
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = diffusion.training_loss(model, imgs, labels=labels, cfg_dropout_prob=cfg_dropout)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            running_loss += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        ep_sec = time.perf_counter() - t_ep
        vram_stats = get_gpu_memory_stats()

        history["train_loss"].append(avg_loss)
        history["epoch_sec"].append(ep_sec)
        history["peak_vram_mb"].append(vram_stats["max_allocated_mb"])

        if verbose:
            print(
                f"[Époque {epoch:02d}/{epochs:02d}] "
                f"loss={avg_loss:.4f} | temps={ep_sec:.1f}s | {format_gpu_memory()}"
            )

        save_checkpoint(last_ckpt_path, model, ema, optimizer, epoch, cfg, metadata, history)
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(best_ckpt_path, model, ema, optimizer, epoch, cfg, metadata, history)

        if epoch == 1 or epoch % sample_every == 0 or epoch == epochs:
            n_cls = metadata["num_classes"]
            per_cls = 2 if n_cls > 5 else 4
            sample_labels = torch.arange(n_cls, device=device).repeat_interleave(per_cls)
            shape = (sample_labels.shape[0], metadata["in_channels"], metadata["image_size"], metadata["image_size"])
            res = diffusion.sample_ddim(
                ema.shadow,
                shape=shape,
                labels=sample_labels,
                guidance_scale=2.0,
                num_steps=50,
                eta=0.0,
                seed=int(cfg.get("seed", 42)),
            )
            label_texts = [metadata["class_names"][int(c)] for c in sample_labels.cpu().tolist()]
            save_image_grid(
                res.images,
                samples_dir / f"{exp_name}_epoch_{epoch:03d}.png",
                nrow=per_cls * min(n_cls, 4) if n_cls <= 4 else n_cls,
                title=f"{exp_name} — Époque {epoch} (DDIM 50 étapes, w=2.0, {res.elapsed_sec:.2f}s)",
                labels=label_texts,
            )

    curve_path = plot_training_curves(history, figures_dir / f"training_curves_{exp_name}.png", exp_name)

    summary = {
        "experiment_name": exp_name,
        "best_loss": round(best_loss, 5),
        "epochs_completed": epochs,
        "num_parameters": num_params,
        "total_train_sec": round(sum(history["epoch_sec"]), 2),
        "peak_vram_mb": max(history["peak_vram_mb"]) if history["peak_vram_mb"] else 0.0,
        "best_checkpoint": str(best_ckpt_path),
        "curve_path": str(curve_path),
        "metadata": metadata,
    }
    summary_path = results_dir / "tables" / f"train_summary_{exp_name}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"Entraînement terminé ! Meilleur checkpoint : {best_ckpt_path}")
        print(f"Résumé sauvegardé dans : {summary_path}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîner le modèle de diffusion compact.")
    parser.add_argument("--config", type=str, required=True, help="Chemin du fichier YAML de configuration.")
    parser.add_argument("--resume", type=str, default=None, help="Chemin d'un checkpoint pour reprendre.")
    parser.add_argument("--epochs", type=int, default=None, help="Surcharge le nombre d'époques.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    train_diffusion(config, resume_path=args.resume, override_epochs=args.epochs)
