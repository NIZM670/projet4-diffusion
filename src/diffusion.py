"""Processus de diffusion gaussien : bruitage avant, DDPM, DDIM accéléré et Classifier-Free Guidance."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SamplingResult:
    """Résultat complet d'une génération, incluant les métriques de temps et la trajectoire."""

    images: torch.Tensor
    elapsed_sec: float
    ms_per_image: float
    method: str
    num_steps: int
    guidance_scale: float
    eta: float
    nfe: int
    trajectory: List[Tuple[int, torch.Tensor]] = field(default_factory=list)


def make_beta_schedule(
    timesteps: int,
    schedule: str = "cosine",
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """Génère le planning de variance beta_t (linéaire ou cosinus)."""
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
    if schedule == "cosine":
        # Nichol & Dhariwal (2021) : meilleure préservation des détails sur petites images
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.999).float()
    raise ValueError(f"Schedule inconnu : {schedule} (attendu: 'linear' ou 'cosine')")


class GaussianDiffusion(nn.Module):
    """Implémente le bruitage avant q(x_t|x_0) et les échantillonneurs DDPM / DDIM + CFG."""

    def __init__(
        self,
        timesteps: int = 1000,
        schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.schedule = schedule

        betas = make_beta_schedule(timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        out = coeff.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Processus avant : ajoute directement le bruit gaussien au pas t."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_omab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ab * x_start + sqrt_omab * noise

    def training_loss(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        cfg_dropout_prob: float = 0.1,
    ) -> torch.Tensor:
        """Calcule la perte MSE sur le bruit prédit avec dropout de classe pour CFG."""
        batch_size = x_start.shape[0]
        device = x_start.device
        t = torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise=noise)

        if labels is not None and cfg_dropout_prob > 0.0:
            drop_mask = torch.rand(batch_size, device=device) < cfg_dropout_prob
            null_id = getattr(model, "null_class_id", None)
            if null_id is not None:
                labels = labels.clone()
                labels[drop_mask] = null_id

        pred_noise = model(x_t, t, labels)
        return F.mse_loss(pred_noise, noise)

    def _predict_noise_cfg(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        labels: Optional[torch.Tensor],
        guidance_scale: float,
    ) -> Tuple[torch.Tensor, int]:
        """Prédit le bruit avec Classifier-Free Guidance.

        - guidance_scale == 0.0 ou labels is None : génération inconditionnelle (1 passe).
        - guidance_scale == 1.0 : génération conditionnelle standard (1 passe).
        - guidance_scale > 1.0  : eps = eps_uncond + w * (eps_cond - eps_uncond) (2 passes regroupées).
        """
        null_id = getattr(model, "null_class_id", None)

        if labels is None or guidance_scale == 0.0:
            null_labels = None
            if null_id is not None:
                null_labels = torch.full((x.shape[0],), null_id, device=x.device, dtype=torch.long)
            return model(x, t, null_labels), 1

        if guidance_scale == 1.0 or null_id is None:
            return model(x, t, labels), 1

        null_labels = torch.full_like(labels, null_id)
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_in = torch.cat([labels, null_labels], dim=0)

        eps_cond, eps_uncond = model(x_in, t_in, y_in).chunk(2, dim=0)
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        return eps, 2

    def _make_generator(self, device: torch.device, seed: Optional[int]) -> Optional[torch.Generator]:
        if seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        return gen

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        labels: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        num_steps: Optional[int] = None,
        return_trajectory: bool = False,
        trajectory_frames: int = 8,
        seed: Optional[int] = None,
    ) -> SamplingResult:
        """Échantillonnage DDPM stochastique (complet si num_steps=T, sinon strided DDPM via eta=1.0)."""
        if num_steps is not None and num_steps < self.timesteps:
            res = self.sample_ddim(
                model=model,
                shape=shape,
                labels=labels,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                eta=1.0,
                return_trajectory=return_trajectory,
                trajectory_frames=trajectory_frames,
                seed=seed,
            )
            res.method = "ddpm"
            return res

        device = self.betas.device
        model.eval()
        gen = self._make_generator(device, seed)
        x = torch.randn(shape, device=device, generator=gen)

        capture_indices = set(
            torch.linspace(0, self.timesteps - 1, steps=min(trajectory_frames, self.timesteps))
            .long()
            .tolist()
        )
        trajectory: List[Tuple[int, torch.Tensor]] = []
        total_nfe = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for step in reversed(range(self.timesteps)):
            t_batch = torch.full((shape[0],), step, device=device, dtype=torch.long)
            eps, nfe = self._predict_noise_cfg(model, x, t_batch, labels, guidance_scale)
            total_nfe += nfe

            beta_t = self.betas[step]
            sqrt_one_minus_ab = self.sqrt_one_minus_alphas_cumprod[step]
            sqrt_recip_alpha = self.sqrt_recip_alphas[step]

            mean = sqrt_recip_alpha * (x - (beta_t / sqrt_one_minus_ab) * eps)

            if step > 0:
                noise = torch.randn(shape, device=device, generator=gen)
                sigma = torch.sqrt(self.posterior_variance[step])
                x = mean + sigma * noise
            else:
                x = mean

            if return_trajectory and step in capture_indices:
                trajectory.append((step, x.detach().cpu().clone()))

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        x = x.clamp(-1.0, 1.0)

        return SamplingResult(
            images=x,
            elapsed_sec=elapsed,
            ms_per_image=(elapsed / shape[0]) * 1000.0,
            method="ddpm",
            num_steps=self.timesteps,
            guidance_scale=guidance_scale,
            eta=1.0,
            nfe=total_nfe,
            trajectory=trajectory,
        )

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        labels: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        num_steps: int = 50,
        eta: float = 0.0,
        return_trajectory: bool = False,
        trajectory_frames: int = 8,
        seed: Optional[int] = None,
    ) -> SamplingResult:
        """Échantillonnage accéléré DDIM (Song et al., 2020).

        - eta = 0.0 : trajectoire déterministe rapide (génération en 10 à 50 étapes).
        - eta = 1.0 : équivalent à un DDPM stochastique sous-échantillonné.
        """
        device = self.betas.device
        model.eval()
        num_steps = max(1, min(int(num_steps), self.timesteps))
        gen = self._make_generator(device, seed)
        x = torch.randn(shape, device=device, generator=gen)

        # Sous-séquence strictement décroissante d'instants de T-1 vers 0
        raw_steps = torch.linspace(self.timesteps - 1, 0, steps=num_steps).round().long().tolist()
        step_seq: List[int] = []
        for s in raw_steps:
            if not step_seq or s < step_seq[-1]:
                step_seq.append(s)
        if step_seq[-1] != 0:
            step_seq.append(0)

        capture_pos = set(
            torch.linspace(0, len(step_seq) - 1, steps=min(trajectory_frames, len(step_seq)))
            .round()
            .long()
            .tolist()
        )
        trajectory: List[Tuple[int, torch.Tensor]] = []
        total_nfe = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for idx, t_cur in enumerate(step_seq):
            t_prev = step_seq[idx + 1] if idx + 1 < len(step_seq) else -1
            t_batch = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)

            eps, nfe = self._predict_noise_cfg(model, x, t_batch, labels, guidance_scale)
            total_nfe += nfe

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_t.dtype)
            )

            # Prédiction de l'image débruitée x_0
            x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            if t_prev < 0:
                x = x0_pred
            else:
                sigma_t = eta * torch.sqrt(
                    ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                    * (1.0 - alpha_bar_t / alpha_bar_prev)
                ).clamp(min=0.0)
                dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_t ** 2).clamp(min=0.0)) * eps
                if eta > 0.0:
                    noise = torch.randn(shape, device=device, generator=gen)
                    x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma_t * noise
                else:
                    x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

            if return_trajectory and idx in capture_pos:
                trajectory.append((t_cur, x.detach().cpu().clone()))

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        x = x.clamp(-1.0, 1.0)

        return SamplingResult(
            images=x,
            elapsed_sec=elapsed,
            ms_per_image=(elapsed / shape[0]) * 1000.0,
            method="ddim",
            num_steps=len(step_seq),
            guidance_scale=guidance_scale,
            eta=eta,
            nfe=total_nfe,
            trajectory=trajectory,
        )

    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        method: str = "ddim",
        labels: Optional[torch.Tensor] = None,
        guidance_scale: float = 2.0,
        num_steps: Optional[int] = 50,
        eta: float = 0.0,
        return_trajectory: bool = False,
        trajectory_frames: int = 8,
        seed: Optional[int] = None,
    ) -> SamplingResult:
        """Interface unifiée pour générer avec DDPM ou DDIM."""
        method_norm = method.lower()
        if method_norm == "ddpm":
            return self.sample_ddpm(
                model=model,
                shape=shape,
                labels=labels,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                return_trajectory=return_trajectory,
                trajectory_frames=trajectory_frames,
                seed=seed,
            )
        if method_norm.startswith("ddim"):
            return self.sample_ddim(
                model=model,
                shape=shape,
                labels=labels,
                guidance_scale=guidance_scale,
                num_steps=num_steps or 50,
                eta=eta,
                return_trajectory=return_trajectory,
                trajectory_frames=trajectory_frames,
                seed=seed,
            )
        raise ValueError(f"Méthode d'échantillonnage inconnue : {method}")
