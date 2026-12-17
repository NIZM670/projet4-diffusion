"""Métriques de qualité, fidélité de classe, diversité et vitesse pour la diffusion.

Utilise un petit classifieur CNN entraîné sur le même jeu de données (Fashion-MNIST ou
CIFAR-10) pour obtenir des représentations adaptées aux petites images 28x28 / 32x32 :
- Fréchet Feature Distance (FFD / mini-FID) : qualité globale et alignement distributionnel
- Précision de classe (Class Accuracy) : respect de la classe demandée (effet de la Guidance)
- Score type Inception (Classifier IS) : netteté et couverture des classes
- Diversité intra-classe (embeddings & pixels) : détection d'un éventuel effondrement de mode
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class EvalCNN(nn.Module):
    """Classifieur CNN compact produisant à la fois les logits et un embedding 128-D."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10, feat_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, feat_dim)
        self.head = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return F.relu(self.proj(h))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.forward_features(x)
        logits = self.head(feat)
        return logits, feat


def train_or_load_eval_classifier(
    train_loader: DataLoader,
    test_loader: DataLoader,
    in_channels: int,
    num_classes: int,
    device: torch.device,
    cache_path: Optional[str | Path] = None,
    epochs: int = 6,
    lr: float = 1e-3,
) -> Tuple[EvalCNN, float]:
    """Entraîne (ou recharge) le classifieur CNN d'évaluation."""
    clf = EvalCNN(in_channels=in_channels, num_classes=num_classes).to(device)
    cache = Path(cache_path) if cache_path is not None else None

    if cache is not None and cache.exists():
        state = torch.load(cache, map_location=device, weights_only=False)
        if (
            state.get("in_channels") == in_channels
            and state.get("num_classes") == num_classes
        ):
            clf.load_state_dict(state["state_dict"])
            clf.eval()
            return clf, float(state.get("test_acc", 0.0))

    optimizer = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(epochs):
        clf.train()
        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = clf(imgs)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

    clf.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits, _ = clf(imgs)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.numel())
    test_acc = correct / max(total, 1)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": clf.state_dict(),
                "in_channels": in_channels,
                "num_classes": num_classes,
                "test_acc": test_acc,
            },
            cache,
        )
    return clf, test_acc


@torch.no_grad()
def extract_features_from_loader(
    clf: EvalCNN,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrait les embeddings CNN et les images aplaties du jeu de test réel."""
    clf.eval()
    feats_list: List[np.ndarray] = []
    imgs_list: List[np.ndarray] = []
    seen = 0

    for imgs, _ in loader:
        imgs = imgs.to(device)
        _, feats = clf(imgs)
        feats_list.append(feats.cpu().numpy())
        imgs_list.append(imgs.cpu().numpy())
        seen += imgs.shape[0]
        if seen >= max_samples:
            break

    feats_arr = np.concatenate(feats_list, axis=0)[:max_samples]
    imgs_arr = np.concatenate(imgs_list, axis=0)[:max_samples]
    return feats_arr, imgs_arr


@torch.no_grad()
def extract_predictions_and_features(
    clf: EvalCNN,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcule probabilités de classe et embeddings CNN sur un tenseur d'images générées."""
    clf.eval()
    probs_list: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []

    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size].to(device)
        logits, feats = clf(batch)
        probs = F.softmax(logits, dim=1)
        probs_list.append(probs.cpu().numpy())
        feats_list.append(feats.cpu().numpy())

    return np.concatenate(probs_list, axis=0), np.concatenate(feats_list, axis=0)


def compute_frechet_distance(real_feats: np.ndarray, gen_feats: np.ndarray, eps: float = 1e-6) -> float:
    """Calcule la distance de Fréchet (FFD / mini-FID) entre deux nuages de features."""
    mu1 = np.mean(real_feats, axis=0)
    mu2 = np.mean(gen_feats, axis=0)
    sigma1 = np.cov(real_feats, rowvar=False) + np.eye(real_feats.shape[1]) * eps
    sigma2 = np.cov(gen_feats, rowvar=False) + np.eye(gen_feats.shape[1]) * eps

    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(sigma1 @ sigma2)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    ffd = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(ffd, 0.0)


def compute_classifier_inception_score(probs: np.ndarray, eps: float = 1e-10) -> float:
    """Calcule un score type Inception à partir des probabilités du classifieur."""
    p_yx = np.clip(probs, eps, 1.0)
    p_y = np.mean(p_yx, axis=0, keepdims=True)
    kl = np.sum(p_yx * (np.log(p_yx) - np.log(p_y)), axis=1)
    return float(np.exp(np.mean(kl)))


def compute_intra_class_diversity(
    features: np.ndarray,
    labels: np.ndarray,
    max_pairs_per_class: int = 128,
) -> float:
    """Distance L2 moyenne intra-classe dans l'espace des features (mesure de diversité)."""
    diversities: List[float] = []
    for cls in np.unique(labels):
        cls_feats = features[labels == cls]
        if cls_feats.shape[0] < 2:
            continue
        cls_feats = cls_feats[:max_pairs_per_class]
        diffs = cls_feats[:, None, :] - cls_feats[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        triu_vals = dists[np.triu_indices(cls_feats.shape[0], k=1)]
        if triu_vals.size > 0:
            diversities.append(float(np.mean(triu_vals)))
    return float(np.mean(diversities)) if diversities else 0.0


def compute_nearest_real_distance(gen_feats: np.ndarray, real_feats: np.ndarray, max_check: int = 256) -> float:
    """Distance moyenne vers le plus proche voisin réel (contrôle d'absence de mémorisation)."""
    g = gen_feats[:max_check]
    r = real_feats
    # ||g - r||^2 = ||g||^2 + ||r||^2 - 2 g.r
    g_sq = np.sum(g ** 2, axis=1, keepdims=True)
    r_sq = np.sum(r ** 2, axis=1, keepdims=True).T
    dist_sq = np.maximum(g_sq + r_sq - 2.0 * (g @ r.T), 0.0)
    min_dists = np.sqrt(np.min(dist_sq, axis=1))
    return float(np.mean(min_dists))


def evaluate_generated_batch(
    clf: EvalCNN,
    gen_images: torch.Tensor,
    requested_labels: torch.Tensor,
    real_feats: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Agrège toutes les métriques qualité / fidélité / diversité pour un lot généré."""
    probs, gen_feats = extract_predictions_and_features(clf, gen_images, device=device)
    req_np = requested_labels.detach().cpu().numpy()
    preds = np.argmax(probs, axis=1)

    class_acc = float(np.mean(preds == req_np))
    mean_conf = float(np.mean(probs[np.arange(len(req_np)), req_np]))
    ffd = compute_frechet_distance(real_feats, gen_feats)
    c_is = compute_classifier_inception_score(probs)
    feat_div = compute_intra_class_diversity(gen_feats, req_np)

    flat_pixels = gen_images.detach().cpu().float().flatten(1).numpy()
    pixel_div = compute_intra_class_diversity(flat_pixels, req_np)
    nn_dist = compute_nearest_real_distance(gen_feats, real_feats)

    return {
        "ffd": round(ffd, 3),
        "class_accuracy": round(class_acc, 4),
        "target_confidence": round(mean_conf, 4),
        "classifier_is": round(c_is, 3),
        "feature_diversity": round(feat_div, 4),
        "pixel_diversity": round(pixel_div, 4),
        "nn_dist_real": round(nn_dist, 4),
    }
