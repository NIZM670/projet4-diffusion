"""Tests unitaires rapides (smoke tests) pour vérifier l'intégrité du projet.

Peuvent être exécutés sur CPU en quelques secondes (dès que PyTorch est installé, par ex. sur Colab) :
    pytest -v
"""

from pathlib import Path
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_yaml_configs_are_valid():
    config_files = [
        REPO_ROOT / "configs" / "baseline_subset.yaml",
        REPO_ROOT / "configs" / "fashion_mnist_full.yaml",
        REPO_ROOT / "configs" / "cifar10_extension.yaml",
    ]
    for cfg_path in config_files:
        assert cfg_path.exists(), f"Configuration manquante : {cfg_path}"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for section in ("data", "model", "diffusion", "training", "evaluation"):
            assert section in cfg, f"Section '{section}' absente de {cfg_path.name}"


def test_unet_and_diffusion_shapes():
    import pytest
    torch = pytest.importorskip("torch")

    from src.unet import CompactUNet
    from src.diffusion import GaussianDiffusion

    # Test Fashion-MNIST (28x28, 1 canal) et CIFAR-10 (32x32, 3 canaux)
    for in_ch, img_size, n_cls in [(1, 28, 4), (1, 28, 10), (3, 32, 10)]:
        model = CompactUNet(
            in_channels=in_ch,
            base_channels=16,
            channel_mults=(1, 2, 2),
            time_emb_dim=32,
            num_classes=n_cls,
            dropout=0.0,
            use_attention_bottleneck=True,
        )
        diff = GaussianDiffusion(timesteps=20, schedule="cosine")

        x = torch.randn(2, in_ch, img_size, img_size)
        y = torch.tensor([0, 1], dtype=torch.long)

        loss = diff.training_loss(model, x, labels=y, cfg_dropout_prob=0.1)
        assert loss.ndim == 0 and torch.isfinite(loss)

        res_ddim = diff.sample_ddim(
            model,
            shape=(2, in_ch, img_size, img_size),
            labels=y,
            guidance_scale=2.0,
            num_steps=5,
            eta=0.0,
            return_trajectory=True,
            trajectory_frames=3,
            seed=42,
        )
        assert res_ddim.images.shape == (2, in_ch, img_size, img_size)
        assert len(res_ddim.trajectory) > 0
        assert res_ddim.nfe == 10  # 5 étapes * 2 passes CFG

        res_ddpm = diff.sample_ddpm(
            model,
            shape=(2, in_ch, img_size, img_size),
            labels=y,
            guidance_scale=1.0,
            num_steps=4,
            seed=42,
        )
        assert res_ddpm.images.shape == (2, in_ch, img_size, img_size)
        assert res_ddpm.nfe == 4


def test_eval_metrics_pipeline():
    import pytest
    torch = pytest.importorskip("torch")
    import numpy as np
    from src.metrics import EvalCNN, evaluate_generated_batch

    clf = EvalCNN(in_channels=1, num_classes=4).eval()
    imgs = torch.randn(16, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    real_feats = np.random.randn(32, 128).astype(np.float32)

    out = evaluate_generated_batch(clf, imgs, labels, real_feats, device=torch.device("cpu"))
    for key in ("ffd", "class_accuracy", "classifier_is", "feature_diversity", "pixel_diversity", "nn_dist_real"):
        assert key in out and np.isfinite(out[key])
