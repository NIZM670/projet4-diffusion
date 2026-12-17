"""Application interactive Gradio — Projet 4 : Comprendre et accélérer la diffusion.

Permet de choisir :
- la classe souhaitée (Fashion-MNIST ou CIFAR-10 selon le checkpoint),
- la méthode d'échantillonnage (DDIM accéléré vs DDPM classique),
- le nombre d'étapes de débruitage,
- l'échelle de Classifier-Free Guidance (w),
- le nombre d'images et la graine aléatoire,
et affiche les images générées, la trajectoire progressive de débruitage et le temps exact.

Usage :
    python demo/app.py --checkpoint checkpoints/fashion_mnist_full/best.pt
    python demo/app.py --checkpoint checkpoints/fashion_mnist_full/best.pt --share
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np
from PIL import Image
import torch

# Assure l'import de src/ même si le script est lancé depuis demo/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import FASHION_MNIST_CLASSES
from src.diffusion import GaussianDiffusion
from src.train import build_model_and_diffusion
from src.unet import CompactUNet
from src.utils import EMA, get_device, load_checkpoint, tensor_to_display_images


def _tensor_grid_to_pil(images: torch.Tensor, upscale: int = 6) -> Image.Image:
    """Convertit un batch (B, C, H, W) dans [-1, 1] en image PIL horizontale agrandie."""
    imgs = tensor_to_display_images(images)  # (B, H, W, C) dans [0, 1]
    b, h, w, c = imgs.shape
    pad = 2
    canvas_w = b * w + (b - 1) * pad
    canvas = np.ones((h, canvas_w, c), dtype=np.float32) * 0.92
    for i in range(b):
        x0 = i * (w + pad)
        canvas[:, x0 : x0 + w, :] = imgs[i]
    arr = (np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8)
    if c == 1:
        pil_img = Image.fromarray(arr[:, :, 0], mode="L")
    else:
        pil_img = Image.fromarray(arr, mode="RGB")
    return pil_img.resize((pil_img.width * upscale, pil_img.height * upscale), resample=Image.NEAREST)


def _trajectory_to_pil(trajectory: list[tuple[int, torch.Tensor]], upscale: int = 5) -> Optional[Image.Image]:
    """Assemble la trajectoire de débruitage de la première image en une frise horizontale."""
    if not trajectory:
        return None
    frames = torch.cat([frame[:1] for _, frame in trajectory], dim=0)
    return _tensor_grid_to_pil(frames, upscale=upscale)


def _find_default_checkpoint() -> Optional[Path]:
    candidates = [
        REPO_ROOT / "checkpoints" / "fashion_mnist_full" / "best.pt",
        REPO_ROOT / "checkpoints" / "baseline_fashion_subset" / "best.pt",
        REPO_ROOT / "checkpoints" / "cifar10_extension" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def build_demo(checkpoint_path: Optional[str] = None) -> gr.Blocks:
    """Construit l'interface Gradio (compatible local, Google Colab et Kaggle)."""
    device = get_device()
    ckpt_file = Path(checkpoint_path) if checkpoint_path else _find_default_checkpoint()

    if ckpt_file is not None and ckpt_file.exists():
        ckpt = load_checkpoint(ckpt_file, device=device)
        metadata = ckpt["metadata"]
        model, diffusion = build_model_and_diffusion(ckpt["config"], metadata, device)
        if ckpt.get("ema_state_dict") is not None:
            ema = EMA(model)
            ema.load_state_dict(ckpt["ema_state_dict"])
            gen_model = ema.shadow.to(device).eval()
        else:
            model.load_state_dict(ckpt["model_state_dict"])
            gen_model = model.eval()
        status_banner = (
            f"Modèle chargé : `{ckpt_file.name}` ({metadata['dataset']}, "
            f"{metadata['num_classes']} classes, époque {ckpt.get('epoch', '?')}) sur `{device}`."
        )
    else:
        # Mode aperçu sans checkpoint entraîné (poids aléatoires non entraînés)
        metadata = {
            "dataset": "fashion_mnist",
            "in_channels": 1,
            "image_size": 28,
            "num_classes": len(FASHION_MNIST_CLASSES),
            "class_names": list(FASHION_MNIST_CLASSES),
        }
        gen_model = CompactUNet(
            in_channels=1, base_channels=48, channel_mults=(1, 2, 2), time_emb_dim=128, num_classes=10
        ).to(device).eval()
        diffusion = GaussianDiffusion(timesteps=500, schedule="cosine").to(device)
        status_banner = (
            "**Attention : aucun checkpoint entraîné détecté.** "
            "L'interface tourne en mode aperçu (poids non entraînés). "
            "Exécutez `notebooks/02_baseline_ddpm.ipynb` ou `notebooks/03_modele_cfg_unet.ipynb` "
            "puis relancez avec `--checkpoint checkpoints/.../best.pt`."
        )

    class_choices = [f"{i} — {name}" for i, name in enumerate(metadata["class_names"])]

    def generate(
        class_choice: str,
        method: str,
        num_steps: int,
        guidance_scale: float,
        eta: float,
        num_images: int,
        seed: int,
    ):
        cls_id = int(class_choice.split("—")[0].strip())
        labels = torch.full((int(num_images),), cls_id, device=device, dtype=torch.long)
        shape = (int(num_images), metadata["in_channels"], metadata["image_size"], metadata["image_size"])

        eff_method = "ddim" if method.startswith("DDIM") else "ddpm"
        eff_eta = float(eta) if eff_method == "ddim" else 1.0

        res = diffusion.sample(
            model=gen_model,
            shape=shape,
            method=eff_method,
            labels=labels,
            guidance_scale=float(guidance_scale),
            num_steps=int(num_steps),
            eta=eff_eta,
            return_trajectory=True,
            trajectory_frames=7,
            seed=int(seed),
        )

        grid_img = _tensor_grid_to_pil(res.images, upscale=6)
        traj_img = _trajectory_to_pil(res.trajectory, upscale=5)

        metrics_md = (
            f"### Mesures de génération\n"
            f"- **Classe demandée** : `{metadata['class_names'][cls_id]}`\n"
            f"- **Méthode** : `{res.method.upper()}` (`eta={res.eta:.2f}`)\n"
            f"- **Nombre d'étapes** : `{res.num_steps}` (NFE = `{res.nfe}`)\n"
            f"- **Guidance (CFG)** : `w = {res.guidance_scale:.1f}`\n"
            f"- **Temps total** : **{res.elapsed_sec * 1000:.1f} ms** ({res.elapsed_sec:.3f} s)\n"
            f"- **Temps par image** : **{res.ms_per_image:.1f} ms / image**"
        )
        return grid_img, traj_img, metrics_md

    with gr.Blocks(title="Projet 4 — Comprendre et accélérer la diffusion") as demo:
        gr.Markdown(
            "# Projet 4 — Comprendre et accélérer la diffusion\n"
            "Choisissez une classe, un échantillonneur (**DDPM** vs **DDIM**), le nombre d'étapes et "
            "la force de **Guidance (CFG)** pour observer le compromis **vitesse / qualité / diversité**.\n\n"
            + status_banner
        )
        with gr.Row():
            with gr.Column(scale=1):
                class_dd = gr.Dropdown(choices=class_choices, value=class_choices[0], label="Classe à générer")
                method_radio = gr.Radio(
                    choices=["DDIM (accéléré)", "DDPM (classique)"],
                    value="DDIM (accéléré)",
                    label="Méthode de débruitage",
                )
                steps_slider = gr.Slider(
                    minimum=5,
                    maximum=diffusion.timesteps,
                    step=5,
                    value=min(50, diffusion.timesteps),
                    label="Nombre d'étapes de débruitage",
                )
                cfg_slider = gr.Slider(
                    minimum=0.0,
                    maximum=6.0,
                    step=0.5,
                    value=2.5,
                    label="Guidance w (0 = inconditionnel, 1 = standard, >1 = CFG renforcé)",
                )
                eta_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.1,
                    value=0.0,
                    label="Stochasticité DDIM (eta : 0 = déterministe, 1 = stochastique)",
                )
                num_imgs_slider = gr.Slider(minimum=1, maximum=8, step=1, value=4, label="Nombre d'images")
                seed_input = gr.Number(value=42, precision=0, label="Graine aléatoire (reproductibilité)")
                run_btn = gr.Button("Générer", variant="primary")

            with gr.Column(scale=2):
                out_grid = gr.Image(label="Images générées", type="pil")
                out_traj = gr.Image(label="Trajectoire progressive de débruitage (exemple 1 : bruit -> image)", type="pil")
                out_metrics = gr.Markdown()

        run_btn.click(
            fn=generate,
            inputs=[class_dd, method_radio, steps_slider, cfg_slider, eta_slider, num_imgs_slider, seed_input],
            outputs=[out_grid, out_traj, out_metrics],
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lancer la démo Gradio du Projet 4.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin du checkpoint entraîné (.pt).")
    parser.add_argument("--share", action="store_true", help="Créer un lien public Gradio (pratique sur Colab).")
    parser.add_argument("--port", type=int, default=7860, help="Port local.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = build_demo(checkpoint_path=args.checkpoint)
    app.launch(server_port=args.port, share=args.share)
