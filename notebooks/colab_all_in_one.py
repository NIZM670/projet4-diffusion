# ==============================================================================
# PROJET 4 — COMPRENDRE ET ACCÉLÉRER LA DIFFUSION (SCRIPT COLAB TOUT-EN-UN)
# Exécute sur GPU T4 : Exploration (01) -> Baseline 4 classes (02) ->
# Modèle complet Fashion-MNIST 10 classes (03) -> Benchmark DDPM/DDIM/CFG (04) ->
# Export résultats ZIP + Démo interactive Gradio optionnelle (05)
# ==============================================================================

import copy
import json
import math
import os
import random
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

# --------------------------- 1. Configuration ---------------------------------
SEED = 42
BASE_EPOCHS = 15          # Baseline rapide (4 classes, 16 000 images)
FULL_EPOCHS = 30          # Modèle complet (10 classes, 60 000 images)
SAMPLES_PER_CLASS = 64    # Images par classe pour le benchmark (640 images/config)
LAUNCH_GRADIO = False     # Passez à True pour ouvrir l'interface web Gradio à la fin

FASHION_CLASSES = [
    "T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine",
]

for d in ("results/figures", "results/tables", "results/samples", "checkpoints"):
    Path(d).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_vram_mb() -> Tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        round(torch.cuda.memory_allocated() / 1024**2, 1),
        round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    )


def to_disp(x: torch.Tensor) -> np.ndarray:
    return ((x.detach().cpu().float().clamp(-1, 1) + 1.0) / 2.0).permute(0, 2, 3, 1).numpy()


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print(f"Device: {device} | PyTorch: {torch.__version__} | AMP FP16: {use_amp}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# --------------------------- 2. Données ---------------------------------------
class FilteredDataset(Dataset):
    def __init__(self, base_ds, selected_classes=None, max_samples=None, seed=42):
        self.base_ds = base_ds
        targets = base_ds.targets.tolist() if isinstance(base_ds.targets, torch.Tensor) else list(base_ds.targets)
        if selected_classes is not None:
            sset = set(selected_classes)
            self.lmap = {o: n for n, o in enumerate(selected_classes)}
            idx = [i for i, y in enumerate(targets) if int(y) in sset]
        else:
            self.lmap = {i: i for i in range(10)}
            idx = list(range(len(base_ds)))
        if max_samples is not None and max_samples < len(idx):
            idx = np.random.default_rng(seed).choice(idx, size=max_samples, replace=False).tolist()
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base_ds[self.idx[i]]
        return img, self.lmap[int(y)]


tf_train = transforms.Compose([
    transforms.RandomHorizontalFlip(0.5),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
tf_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

raw_train = datasets.FashionMNIST("data/raw", train=True, download=True, transform=tf_train)
raw_test = datasets.FashionMNIST("data/raw", train=False, download=True, transform=tf_test)


# --------------------------- 3. U-Net Compact ---------------------------------
def _groups(c: int) -> int:
    for g in range(min(8, c), 0, -1):
        if c % g == 0:
            return g
    return 1


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -(math.log(10000.0) / max(half - 1, 1)))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(_groups(in_c), in_c)
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.cond = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_c * 2))
        self.n2 = nn.GroupNorm(_groups(out_c), out_c)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.cond(c).chunk(2, dim=1)
        h = self.n2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.c2(self.drop(F.silu(h))) + self.skip(x)


class SelfAttn2d(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = [t.permute(0, 1, 3, 2) for t in (qkv[:, 0], qkv[:, 1], qkv[:, 2])]
        out = F.scaled_dot_product_attention(q, k, v).permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class CompactUNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, mults=(1, 2, 2), emb_dim=192, num_classes=10, dropout=0.1):
        super().__init__()
        self.null_class_id = num_classes
        chs = [base_ch * m for m in mults]
        self.time_mlp = nn.Sequential(SinusoidalTimeEmb(base_ch), nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)
        self.init_conv = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        self.downs = nn.ModuleList([
            nn.ModuleList([ResBlock(chs[i], chs[i], emb_dim, dropout), ResBlock(chs[i], chs[i], emb_dim, dropout),
                           nn.Conv2d(chs[i], chs[i + 1], 4, stride=2, padding=1)])
            for i in range(len(chs) - 1)
        ])
        mid = chs[-1]
        self.mid1, self.mid_attn, self.mid2 = ResBlock(mid, mid, emb_dim, dropout), SelfAttn2d(mid), ResBlock(mid, mid, emb_dim, dropout)
        self.ups = nn.ModuleList([
            nn.ModuleList([nn.Conv2d(chs[i + 1], chs[i], 3, padding=1),
                           ResBlock(chs[i] * 2, chs[i], emb_dim, dropout), ResBlock(chs[i], chs[i], emb_dim, dropout)])
            for i in reversed(range(len(chs) - 1))
        ])
        self.out_norm = nn.GroupNorm(_groups(chs[0]), chs[0])
        self.out_conv = nn.Conv2d(chs[0], in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        if y is None:
            y = torch.full((x.shape[0],), self.null_class_id, device=x.device, dtype=torch.long)
        cond = self.time_mlp(t) + self.class_emb(y)
        h, skips = self.init_conv(x), []
        for b1, b2, down in self.downs:
            h = b2(b1(h, cond), cond)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, cond)), cond)
        for up_conv, b1, b2 in self.ups:
            h = up_conv(F.interpolate(h, scale_factor=2.0, mode="nearest"))
            s = skips.pop()
            if h.shape[-2:] != s.shape[-2:]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = b2(b1(torch.cat([h, s], dim=1), cond), cond)
        return self.out_conv(F.silu(self.out_norm(h)))


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


# --------------------------- 4. Diffusion DDPM / DDIM + CFG -------------------
@dataclass
class SampleOut:
    images: torch.Tensor
    elapsed_sec: float
    ms_per_image: float
    nfe: int
    trajectory: List[Tuple[int, torch.Tensor]] = field(default_factory=list)


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps: int = 1000, schedule: str = "cosine"):
        super().__init__()
        self.timesteps = timesteps
        if schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, timesteps)
        else:
            x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
            ab = torch.cos(((x / timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            ab = ab / ab[0]
            betas = torch.clip(1.0 - ab[1:] / ab[:-1], 1e-4, 0.999).float()
        alphas = 1.0 - betas
        ab = torch.cumprod(alphas, dim=0)
        ab_prev = F.pad(ab[:-1], (1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", ab)
        self.register_buffer("sqrt_ab", torch.sqrt(ab))
        self.register_buffer("sqrt_omab", torch.sqrt(1.0 - ab))
        self.register_buffer("sqrt_recip_a", torch.sqrt(1.0 / alphas))
        self.register_buffer("post_var", (betas * (1.0 - ab_prev) / (1.0 - ab)).clamp(min=1e-20))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        return self.sqrt_ab[t][:, None, None, None] * x0 + self.sqrt_omab[t][:, None, None, None] * noise

    def loss(self, model: nn.Module, x0: torch.Tensor, y: torch.Tensor, cfg_drop: float = 0.1) -> torch.Tensor:
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        y_in = y.clone()
        y_in[torch.rand(x0.shape[0], device=x0.device) < cfg_drop] = model.null_class_id
        return F.mse_loss(model(xt, t, y_in), noise)

    def _eps_cfg(self, model, x, t, y, w: float) -> Tuple[torch.Tensor, int]:
        if y is None or w == 0.0:
            return model(x, t, torch.full((x.shape[0],), model.null_class_id, device=x.device, dtype=torch.long)), 1
        if w == 1.0:
            return model(x, t, y), 1
        y_null = torch.full_like(y, model.null_class_id)
        e_c, e_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null])).chunk(2)
        return e_u + w * (e_c - e_u), 2

    @torch.no_grad()
    def sample(self, model, shape, labels=None, method="ddim", steps=50, w=2.0, eta=0.0, traj=False, seed=42) -> SampleOut:
        dev = self.betas.device
        model.eval()
        gen = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(shape, device=dev, generator=gen)
        trajectory, total_nfe = [], 0
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if method == "ddpm" and steps >= self.timesteps:
            for s in reversed(range(self.timesteps)):
                tb = torch.full((shape[0],), s, device=dev, dtype=torch.long)
                eps, nfe = self._eps_cfg(model, x, tb, labels, w)
                total_nfe += nfe
                mean = self.sqrt_recip_a[s] * (x - (self.betas[s] / self.sqrt_omab[s]) * eps)
                x = mean + torch.sqrt(self.post_var[s]) * torch.randn(shape, device=dev, generator=gen) if s > 0 else mean
        else:
            raw = torch.linspace(self.timesteps - 1, 0, steps=max(1, min(steps, self.timesteps))).round().long().tolist()
            seq = []
            for s in raw:
                if not seq or s < seq[-1]:
                    seq.append(s)
            if seq[-1] != 0:
                seq.append(0)
            cap = set(torch.linspace(0, len(seq) - 1, steps=min(7, len(seq))).round().long().tolist())
            for i, tc in enumerate(seq):
                tp = seq[i + 1] if i + 1 < len(seq) else -1
                tb = torch.full((shape[0],), tc, device=dev, dtype=torch.long)
                eps, nfe = self._eps_cfg(model, x, tb, labels, w)
                total_nfe += nfe
                ab_t = self.alphas_cumprod[tc]
                ab_p = self.alphas_cumprod[tp] if tp >= 0 else torch.tensor(1.0, device=dev)
                x0_p = ((x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)).clamp(-1.0, 1.0)
                if tp < 0:
                    x = x0_p
                else:
                    sig = eta * torch.sqrt(((1.0 - ab_p) / (1.0 - ab_t)) * (1.0 - ab_t / ab_p)).clamp(min=0.0)
                    dir_xt = torch.sqrt((1.0 - ab_p - sig**2).clamp(min=0.0)) * eps
                    x = torch.sqrt(ab_p) * x0_p + dir_xt + (sig * torch.randn(shape, device=dev, generator=gen) if eta > 0 else 0.0)
                if traj and i in cap:
                    trajectory.append((tc, x.detach().cpu().clone()))

        if dev.type == "cuda":
            torch.cuda.synchronize()
        el = time.perf_counter() - t0
        return SampleOut(x.clamp(-1.0, 1.0), el, (el / shape[0]) * 1000.0, total_nfe, trajectory)


# --------------------------- 5. Étape 01 : Exploration ------------------------
diff_lin = GaussianDiffusion(1000, "linear")
diff_cos = GaussianDiffusion(1000, "cosine")
fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
seen = {}
for img, y in raw_train:
    if y not in seen:
        seen[y] = img
    if len(seen) == 10:
        break
for c, ax in enumerate(axes.flat):
    ax.imshow(to_disp(seen[c].unsqueeze(0))[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{c} : {FASHION_CLASSES[c]}", fontsize=9); ax.axis("off")
plt.suptitle("Fashion-MNIST — 10 classes"); plt.tight_layout()
plt.savefig("results/figures/01_fashion_mnist_classes.png", dpi=150, bbox_inches="tight"); plt.close(fig)

fig = plt.figure(figsize=(8, 4))
plt.plot(diff_lin.alphas_cumprod.numpy(), label="Linéaire", lw=2)
plt.plot(diff_cos.alphas_cumprod.numpy(), label="Cosinus", lw=2)
plt.xlabel("t"); plt.ylabel("alpha_bar_t"); plt.title("Schedule linéaire vs cosinus")
plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("results/figures/01_schedule_linear_vs_cosine.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("[OK] Étape 01 terminée.")


# --------------------------- 6. Fonction d'entraînement -----------------------
def train_run(name, train_ds, num_classes, base_ch, emb_dim, timesteps, schedule, epochs, lr, ema_decay):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=use_amp, drop_last=True)
    model = CompactUNet(1, base_ch, (1, 2, 2), emb_dim, num_classes).to(device)
    diff = GaussianDiffusion(timesteps, schedule).to(device)
    ema = EMA(model, decay=ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hist = {"loss": [], "vram": [], "sec": []}
    print(f"\n=== Entraînement {name} | {len(train_ds)} imgs | {num_classes} classes | {n_params/1e6:.2f}M params ===")

    for ep in range(1, epochs + 1):
        model.train()
        t0, tot_l, nb = time.perf_counter(), 0.0, 0
        for imgs, y in loader:
            imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                l = diff.loss(model, imgs, y, cfg_drop=0.1)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); ema.update(model)
            tot_l += float(l.item()); nb += 1
        sched.step()
        avg_l = tot_l / nb
        sec = time.perf_counter() - t0
        alloc, peak = get_vram_mb()
        hist["loss"].append(avg_l); hist["vram"].append(peak); hist["sec"].append(sec)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{name}] Époque {ep:02d}/{epochs} | loss={avg_l:.4f} | {sec:.1f}s | VRAM={alloc}/{peak} Mo")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(range(1, epochs + 1), hist["loss"], marker="o"); ax[0].set_title(f"Perte MSE ({name})"); ax[0].grid(True, alpha=0.3)
    ax[1].plot(range(1, epochs + 1), hist["vram"], marker="s", color="crimson"); ax[1].set_title("Pic VRAM (Mo)"); ax[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(f"results/figures/training_curves_{name}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    summary = {"name": name, "params": n_params, "best_loss": round(min(hist["loss"]), 5),
               "total_sec": round(sum(hist["sec"]), 1), "peak_vram_mb": max(hist["vram"])}
    Path(f"results/tables/train_summary_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"model": ema.shadow.state_dict(), "summary": summary}, f"checkpoints/{name}_ema.pt")
    return ema.shadow, diff, summary


# --------------------------- 7. Étape 02 & 03 : Baseline + Complet ------------
base_classes = [0, 1, 7, 8]
ds_base = FilteredDataset(raw_train, selected_classes=base_classes, max_samples=16000, seed=SEED)
m_base, d_base, sum_base = train_run("baseline_fashion_subset", ds_base, 4, 48, 128, 500, "linear", BASE_EPOCHS, 3e-4, 0.995)
print("SUMMARY_BASE_JSON:", json.dumps(sum_base))

m_full, d_full, sum_full = train_run("fashion_mnist_full", raw_train, 10, 64, 192, 1000, "cosine", FULL_EPOCHS, 2e-4, 0.999)
print("SUMMARY_FULL_JSON:", json.dumps(sum_full))


# --------------------------- 8. Étape 04 : Évaluation Vitesse/Qualité/Diversité
class EvalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, 128)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        f = F.relu(self.proj(self.net(x).flatten(1)))
        return self.head(f), f


clf = EvalCNN().to(device)
clf_opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
tr_l = DataLoader(raw_train, batch_size=256, shuffle=True, num_workers=2)
te_l = DataLoader(raw_test, batch_size=256, shuffle=False, num_workers=2)
for _ in range(6):
    clf.train()
    for x, y in tr_l:
        x, y = x.to(device), y.to(device)
        clf_opt.zero_grad(set_to_none=True)
        F.cross_entropy(clf(x)[0], y).backward()
        clf_opt.step()
clf.eval()
corr, tot, real_feats = 0, 0, []
with torch.no_grad():
    for x, y in te_l:
        logits, f = clf(x.to(device))
        corr += int((logits.argmax(1).cpu() == y).sum().item()); tot += y.numel()
        if sum(len(a) for a in real_feats) < 2000:
            real_feats.append(f.cpu().numpy())
real_feats = np.concatenate(real_feats, axis=0)[:2000]
print(f"\nClassifieur CNN d'évaluation prêt (précision test réel = {100*corr/tot:.2f}%)")


def eval_metrics(imgs: torch.Tensor, req_y: torch.Tensor) -> Dict[str, float]:
    probs, feats = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 256):
            l, f = clf(imgs[i:i + 256].to(device))
            probs.append(F.softmax(l, 1).cpu().numpy())
            feats.append(f.cpu().numpy())
    probs, feats = np.concatenate(probs), np.concatenate(feats)
    y_np = req_y.numpy()
    acc = float(np.mean(probs.argmax(1) == y_np))
    conf = float(np.mean(probs[np.arange(len(y_np)), y_np]))
    mu1, mu2 = real_feats.mean(0), feats.mean(0)
    s1 = np.cov(real_feats, rowvar=False) + np.eye(128) * 1e-6
    s2 = np.cov(feats, rowvar=False) + np.eye(128) * 1e-6
    cm = scipy.linalg.sqrtm(s1 @ s2)
    cm = cm.real if np.iscomplexobj(cm) else cm
    ffd = max(float((mu1 - mu2) @ (mu1 - mu2) + np.trace(s1 + s2 - 2.0 * cm)), 0.0)
    p_yx = np.clip(probs, 1e-10, 1.0)
    c_is = float(np.exp(np.mean(np.sum(p_yx * (np.log(p_yx) - np.log(p_yx.mean(0, keepdims=True))), 1))))
    divs = []
    for c in range(10):
        cf = feats[y_np == c][:64]
        if len(cf) >= 2:
            d = np.linalg.norm(cf[:, None, :] - cf[None, :, :], axis=-1)
            divs.append(float(d[np.triu_indices(len(cf), 1)].mean()))
    g = feats[:256]
    dist_sq = np.maximum(np.sum(g**2, 1, keepdims=True) + np.sum(real_feats**2, 1, keepdims=True).T - 2 * (g @ real_feats.T), 0.0)
    nn_dist = float(np.sqrt(dist_sq.min(1)).mean())
    return {"ffd": round(ffd, 3), "class_accuracy": round(acc, 4), "target_confidence": round(conf, 4),
            "classifier_is": round(c_is, 3), "feature_diversity": round(float(np.mean(divs)), 4), "nn_dist_real": round(nn_dist, 4)}


grid = [
    ("ddpm", 1000, 1.0, 2.0),
    ("ddim", 200, 0.0, 2.0),
    ("ddim", 100, 0.0, 2.0),
    ("ddim", 50, 0.0, 0.0),
    ("ddim", 50, 0.0, 1.0),
    ("ddim", 50, 0.0, 2.0),
    ("ddim", 50, 0.0, 3.0),
    ("ddim", 50, 0.0, 5.0),
    ("ddim", 20, 0.0, 2.0),
    ("ddim", 10, 0.0, 2.0),
    ("ddim_stochastic", 50, 0.5, 2.0),
    ("ddim_stochastic", 20, 0.5, 2.0),
]

rows = []
for method, steps, eta, w in grid:
    all_y = torch.arange(10, device=device).repeat_interleave(SAMPLES_PER_CLASS)
    chunks, tot_s, nfe = [], 0.0, 0
    for idx, st in enumerate(range(0, len(all_y), 128)):
        yb = all_y[st:st + 128]
        out = d_full.sample(m_full, (len(yb), 1, 28, 28), yb, "ddpm" if method == "ddpm" else "ddim", steps, w, eta, False, SEED + idx)
        chunks.append(out.images.cpu()); tot_s += out.elapsed_sec; nfe = out.nfe
    gen_imgs = torch.cat(chunks)
    ms_img = (tot_s / len(all_y)) * 1000.0
    m = eval_metrics(gen_imgs, all_y.cpu())
    rows.append({"method": method, "num_steps": steps, "eta": eta, "guidance_scale": w, "nfe": nfe,
                 "total_sec": round(tot_s, 3), "ms_per_image": round(ms_img, 3),
                 "images_per_sec": round(1000.0 / ms_img, 2), **m})
    print(f"  {method:15s} | steps={steps:4d} | w={w:.1f} | {ms_img:6.2f} ms/img | FFD={m['ffd']:6.2f} | Acc={m['class_accuracy']*100:5.1f}% | Div={m['feature_diversity']:.3f}")

df = pd.DataFrame(rows)
df.to_csv("results/tables/benchmark_fashion_mnist_full.csv", index=False)
print("\n=== BENCHMARK_CSV_START ===")
print(df.to_csv(index=False))
print("=== BENCHMARK_CSV_END ===")

# Planches comparatives & courbes de compromis
sub_w = df[df["guidance_scale"] == 2.0]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for meth, grp in sub_w.groupby("method"):
    gs = grp.sort_values("num_steps")
    axes[0].plot(gs["ms_per_image"], gs["ffd"], marker="o", lw=2, label=meth.upper())
axes[0].set_xscale("log"); axes[0].set_xlabel("ms / image (log)"); axes[0].set_ylabel("FFD (↓)"); axes[0].set_title("Vitesse vs Qualité (w=2.0)"); axes[0].grid(True, alpha=0.3); axes[0].legend()

sub_cfg = df[(df["method"] == "ddim") & (df["num_steps"] == 50)].sort_values("guidance_scale")
ax2 = axes[1]; ax2t = ax2.twinx()
ax2.plot(sub_cfg["guidance_scale"], sub_cfg["class_accuracy"] * 100, "bo-", lw=2, label="Fidélité (%)")
ax2t.plot(sub_cfg["guidance_scale"], sub_cfg["feature_diversity"], "rs--", lw=2, label="Diversité")
ax2.set_xlabel("Guidance w"); ax2.set_ylabel("Fidélité classe (%)", color="b"); ax2t.set_ylabel("Diversité", color="r"); ax2.set_title("Effet CFG (DDIM 50 ét.)"); ax2.grid(True, alpha=0.3)

ddpm_ms = float(sub_w[sub_w["method"] == "ddpm"]["ms_per_image"].iloc[0])
ddim_sub = sub_w[sub_w["method"] == "ddim"].sort_values("num_steps")
axes[2].bar([f"{int(s)} ét." for s in ddim_sub["num_steps"]], ddpm_ms / ddim_sub["ms_per_image"], color="#16a34a")
axes[2].set_ylabel("Accélération vs DDPM"); axes[2].set_title("Facteur d'accélération DDIM"); axes[2].grid(True, axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("results/figures/tradeoff_speed_quality_diversity_fashion_mnist_full.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# Grille finale 10 classes x 4 exemples
y_grid = torch.arange(10, device=device).repeat_interleave(4)
out_grid = d_full.sample(m_full, (40, 1, 28, 28), y_grid, "ddim", 50, 2.0, 0.0, False, SEED)
fig, axes = plt.subplots(4, 10, figsize=(13, 5.5))
imgs_g = to_disp(out_grid.images)
for c in range(10):
    for r in range(4):
        ax = axes[r, c]
        ax.imshow(imgs_g[c * 4 + r, :, :, 0], cmap="gray", vmin=0, vmax=1); ax.axis("off")
        if r == 0: ax.set_title(FASHION_CLASSES[c], fontsize=8)
plt.suptitle(f"Fashion-MNIST — DDIM 50 étapes, w=2.0 ({out_grid.elapsed_sec:.2f}s)"); plt.tight_layout()
plt.savefig("results/samples/final_grid_fashion_mnist_full.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# Export ZIP des résultats
zip_path = Path("projet4_results.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(Path("results").rglob("*")):
        if p.is_file():
            zf.write(p, arcname=str(p))
print(f"\n[OK] Archive créée : {zip_path} ({zip_path.stat().st_size / 1024:.1f} Ko)")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    pass

if LAUNCH_GRADIO:
    os.system("pip -q install gradio")
    import gradio as gr
    from PIL import Image
    def run_ui(cls_name, method, steps, w, seed):
        cid = FASHION_CLASSES.index(cls_name)
        res = d_full.sample(m_full, (4, 1, 28, 28), torch.full((4,), cid, device=device), method.lower(), int(steps), float(w), 0.0 if method == "DDIM" else 1.0, False, int(seed))
        arr = (np.concatenate([to_disp(res.images)[i, :, :, 0] for i in range(4)], axis=1) * 255).astype(np.uint8)
        return Image.fromarray(arr).resize((arr.shape[1] * 6, arr.shape[0] * 6), Image.NEAREST), f"{res.elapsed_sec*1000:.1f} ms ({res.ms_per_image:.1f} ms/img)"
    gr.Interface(run_ui, [gr.Dropdown(FASHION_CLASSES, value="Basket"), gr.Radio(["DDIM", "DDPM"], value="DDIM"),
                          gr.Slider(5, 1000, 50, step=5), gr.Slider(0.0, 5.0, 2.5, step=0.5), gr.Number(42)],
                 [gr.Image(type="pil"), gr.Textbox(label="Temps")]).launch(share=True)
