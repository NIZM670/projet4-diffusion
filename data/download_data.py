"""Script autonome de téléchargement des données (hors suivi Git).

Usage :
    python data/download_data.py --dataset fashion_mnist
    python data/download_data.py --dataset cifar10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from torchvision import datasets


def download_dataset(dataset: str, data_dir: str = "data/raw") -> None:
    target = Path(data_dir)
    target.mkdir(parents=True, exist_ok=True)
    name = dataset.lower()

    if name == "fashion_mnist":
        print(f"Téléchargement de Fashion-MNIST dans {target} ...")
        datasets.FashionMNIST(root=str(target), train=True, download=True)
        datasets.FashionMNIST(root=str(target), train=False, download=True)
        print("Fashion-MNIST prêt (60 000 train / 10 000 test, 28x28 niveaux de gris).")
    elif name == "cifar10":
        print(f"Téléchargement de CIFAR-10 dans {target} ...")
        datasets.CIFAR10(root=str(target), train=True, download=True)
        datasets.CIFAR10(root=str(target), train=False, download=True)
        print("CIFAR-10 prêt (50 000 train / 10 000 test, 32x32 RGB).")
    else:
        raise ValueError(f"Jeu de données non supporté : {dataset}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Télécharger Fashion-MNIST ou CIFAR-10.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashion_mnist",
        choices=["fashion_mnist", "cifar10"],
        help="Jeu de données à télécharger.",
    )
    parser.add_argument("--data-dir", type=str, default="data/raw", help="Dossier destination (ignoré par Git).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_dataset(args.dataset, args.data_dir)
