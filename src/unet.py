"""U-Net compact conditionnel (pas de temps + classe avec token nul pour CFG).

Conçu pour les petites images (Fashion-MNIST 28x28 et CIFAR-10 32x32) avec un budget
mémoire GPU réduit (< 1 Go VRAM en entraînement mixte FP16 sur Colab T4).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_num_groups(channels: int, max_groups: int = 8) -> int:
    """Trouve le plus grand diviseur de `channels` inférieur ou égal à `max_groups`."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Encodage sinusoïdal du pas de temps t (style Transformer / DDPM)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freq_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -freq_scale)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Bloc résiduel compact avec modulation FiLM (scale & shift) sur le conditionnement."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_valid_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch * 2),
        )

        self.norm2 = nn.GroupNorm(_valid_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.shortcut(x)


class SelfAttention2d(nn.Module):
    """Auto-attention multi-têtes légère appliquée au goulot d'étranglement (7x7 ou 8x8)."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        while channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(_valid_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.norm(x)
        qkv = self.qkv(normed).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # (B, heads, HW, head_dim)
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(attn_out)


class Downsample(nn.Module):
    """Réduction spatiale par facteur 2 via convolution stride=2."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Agrandissement spatial par facteur 2 (nearest + conv3x3 pour éviter les damiers)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class CompactUNet(nn.Module):
    """U-Net compact conditionnel sur le temps t et la classe y (avec classe nulle pour CFG).

    Pour une entrée 28x28 avec `channel_mults=(1, 2, 2)`:
      28x28 -> 14x14 -> 7x7 (goulot + attention) -> 14x14 -> 28x28.
    Pour une entrée 32x32 (CIFAR-10):
      32x32 -> 16x16 -> 8x8 (goulot + attention) -> 16x16 -> 32x32.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 2),
        time_emb_dim: int = 192,
        num_classes: int = 10,
        dropout: float = 0.1,
        use_attention_bottleneck: bool = True,
    ) -> None:
        super().__init__()
        if len(channel_mults) < 2:
            raise ValueError("channel_mults doit contenir au moins 2 niveaux (ex: [1, 2, 2]).")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.null_class_id = num_classes  # Dernier index réservé à la génération inconditionnelle (CFG)

        channels = [base_channels * m for m in channel_mults]

        # Encodage temporel
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Encodage de classe (+1 pour le token nul utilisé par Classifier-Free Guidance)
        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)

        self.init_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        # Encodeur (len(channels) - 1 réductions spatiales)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(len(channels) - 1):
            c_cur = channels[i]
            c_next = channels[i + 1]
            self.down_blocks.append(
                nn.ModuleList([
                    ResBlock(c_cur, c_cur, time_emb_dim, dropout=dropout),
                    ResBlock(c_cur, c_cur, time_emb_dim, dropout=dropout),
                ])
            )
            self.downsamples.append(Downsample(c_cur, c_next))

        # Goulot d'étranglement
        mid_ch = channels[-1]
        self.mid_block1 = ResBlock(mid_ch, mid_ch, time_emb_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(mid_ch) if use_attention_bottleneck else nn.Identity()
        self.mid_block2 = ResBlock(mid_ch, mid_ch, time_emb_dim, dropout=dropout)

        # Décodeur symétrique avec connexions résiduelles (skip connections)
        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for i in reversed(range(len(channels) - 1)):
            c_in = channels[i + 1]
            c_out = channels[i]
            self.upsamples.append(Upsample(c_in, c_out))
            self.up_blocks.append(
                nn.ModuleList([
                    ResBlock(c_out * 2, c_out, time_emb_dim, dropout=dropout),
                    ResBlock(c_out, c_out, time_emb_dim, dropout=dropout),
                ])
            )

        self.final_norm = nn.GroupNorm(_valid_num_groups(channels[0]), channels[0])
        self.final_conv = nn.Conv2d(channels[0], in_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if labels is None:
            labels = torch.full((x.shape[0],), self.null_class_id, device=x.device, dtype=torch.long)

        cond = self.time_mlp(t) + self.class_emb(labels)

        h = self.init_conv(x)
        skips = []

        for (block1, block2), down in zip(self.down_blocks, self.downsamples):
            h = block1(h, cond)
            h = block2(h, cond)
            skips.append(h)
            h = down(h)

        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        for up, (block1, block2) in zip(self.upsamples, self.up_blocks):
            h = up(h)
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = block1(h, cond)
            h = block2(h, cond)

        return self.final_conv(F.silu(self.final_norm(h)))
