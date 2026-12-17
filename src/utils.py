"""Utilitaires généraux : reproductibilité, suivi mémoire GPU, EMA, checkpoints et grilles d'images."""

from __future__ import annotations

import copy
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Charge un fichier de configuration YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Retourne CUDA si disponible, sinon MPS (Apple Silicon), sinon CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_runtime() -> str:
    """Détecte l'environnement d'exécution (Google Colab, Kaggle ou local)."""
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return "Google Colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "Kaggle"
    return "Local"


def reset_gpu_peak_memory() -> None:
    """Réinitialise le compteur de pic mémoire GPU (CUDA uniquement)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory_stats() -> Dict[str, float]:
    """Retourne les statistiques VRAM en Mo (suivi mémoire GPU recommandé par le sujet)."""
    if not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "total_mb": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "total_mb": round(props.total_memory / (1024 ** 2), 2),
    }


def format_gpu_memory() -> str:
    """Formate l'utilisation VRAM actuelle pour les logs."""
    if not torch.cuda.is_available():
        return "CPU uniquement (pas de GPU CUDA)"
    stats = get_gpu_memory_stats()
    gpu_name = torch.cuda.get_device_name(0)
    return (
        f"{gpu_name} | VRAM allouée: {stats['allocated_mb']:.1f} Mo | "
        f"Pic VRAM: {stats['max_allocated_mb']:.1f} / {stats['total_mb']:.0f} Mo"
    )


def count_parameters(model: nn.Module) -> int:
    """Compte le nombre de paramètres entraînables d'un modèle."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EMA:
    """Exponential Moving Average des poids d'un modèle pour stabiliser la génération."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow.state_dict()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = state["decay"]
        self.shadow.load_state_dict(state["shadow"])


def tensor_to_display_images(images: torch.Tensor) -> np.ndarray:
    """Convertit un batch (B, C, H, W) dans [-1, 1] en tableau numpy [0, 1] (B, H, W, C)."""
    imgs = images.detach().cpu().float()
    imgs = (imgs.clamp(-1.0, 1.0) + 1.0) / 2.0
    imgs = imgs.permute(0, 2, 3, 1).numpy()
    return imgs


def save_image_grid(
    images: torch.Tensor,
    save_path: str | Path,
    nrow: int = 8,
    title: Optional[str] = None,
    labels: Optional[list[str]] = None,
) -> Path:
    """Sauvegarde un batch d'images (B, C, H, W) dans [-1, 1] sous forme de grille PNG."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    imgs = tensor_to_display_images(images)
    n = imgs.shape[0]
    ncols = min(nrow, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.6))
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n:
            if imgs.shape[-1] == 1:
                ax.imshow(imgs[idx, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(imgs[idx])
            if labels is not None and idx < len(labels):
                ax.set_title(labels[idx], fontsize=8, pad=2)

    if title:
        fig.suptitle(title, fontsize=11, y=0.99)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: Optional[EMA],
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    cfg: Dict[str, Any],
    metadata: Dict[str, Any],
    history: Optional[Dict[str, Any]] = None,
) -> Path:
    """Sauvegarde un checkpoint complet (hors Git)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": cfg,
        "metadata": metadata,
        "history": history or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Charge un checkpoint PyTorch sur le périphérique cible."""
    map_loc = device if device is not None else get_device()
    return torch.load(path, map_location=map_loc, weights_only=False)
