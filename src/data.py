"""Chargement et prétraitement des jeux de données (Fashion-MNIST et extension CIFAR-10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


FASHION_MNIST_CLASSES: List[str] = [
    "T-shirt/haut",
    "Pantalon",
    "Pull",
    "Robe",
    "Manteau",
    "Sandale",
    "Chemise",
    "Basket",
    "Sac",
    "Bottine",
]

CIFAR10_CLASSES: List[str] = [
    "Avion",
    "Automobile",
    "Oiseau",
    "Chat",
    "Cerf",
    "Chien",
    "Grenouille",
    "Cheval",
    "Bateau",
    "Camion",
]


class FilteredRemappedDataset(Dataset):
    """Filtre un dataset par sous-ensemble de classes et/ou taille maximale.

    Les étiquettes retenues sont remappées en entiers contigus [0 .. K-1] afin de
    fonctionner directement avec le U-Net conditionnel et le classifieur d'évaluation.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        selected_classes: Optional[List[int]] = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.base_dataset = base_dataset
        targets = self._extract_targets(base_dataset)

        if selected_classes is not None:
            selected_set = set(selected_classes)
            self.label_map = {orig: new for new, orig in enumerate(selected_classes)}
            indices = [i for i, y in enumerate(targets) if int(y) in selected_set]
        else:
            unique_classes = sorted(set(int(y) for y in targets))
            self.label_map = {orig: orig for orig in unique_classes}
            indices = list(range(len(base_dataset)))

        if max_samples is not None and max_samples < len(indices):
            rng = np.random.default_rng(seed)
            indices = rng.choice(indices, size=max_samples, replace=False).tolist()

        self.indices = indices

    @staticmethod
    def _extract_targets(ds: Dataset) -> List[int]:
        if hasattr(ds, "targets"):
            t = ds.targets
            if isinstance(t, torch.Tensor):
                return t.tolist()
            return list(t)
        return [int(ds[i][1]) for i in range(len(ds))]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, orig_label = self.base_dataset[self.indices[idx]]
        return img, self.label_map[int(orig_label)]


def build_transforms(dataset_name: str, image_size: int, is_train: bool) -> transforms.Compose:
    """Construit le pipeline de normalisation vers [-1, 1]."""
    ops: List[Any] = []
    if dataset_name == "fashion_mnist":
        if image_size != 28:
            ops.append(transforms.Resize((image_size, image_size)))
        if is_train:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # [0, 1] -> [-1, 1]
        ])
    elif dataset_name == "cifar10":
        if image_size != 32:
            ops.append(transforms.Resize((image_size, image_size)))
        if is_train:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    else:
        raise ValueError(f"Jeu de données non supporté : {dataset_name}")
    return transforms.Compose(ops)


def get_datasets(cfg: Dict[str, Any], download: bool = True) -> Tuple[Dataset, Dataset, Dict[str, Any]]:
    """Charge train/test selon la configuration YAML et retourne les métadonnées."""
    dcfg = cfg["data"]
    dataset_name = dcfg["dataset"].lower()
    data_dir = Path(dcfg.get("data_dir", "data/raw"))
    data_dir.mkdir(parents=True, exist_ok=True)
    image_size = int(dcfg.get("image_size", 28 if dataset_name == "fashion_mnist" else 32))
    selected_classes = dcfg.get("selected_classes")
    seed = int(cfg.get("seed", 42))

    train_tf = build_transforms(dataset_name, image_size, is_train=True)
    test_tf = build_transforms(dataset_name, image_size, is_train=False)

    if dataset_name == "fashion_mnist":
        raw_train = datasets.FashionMNIST(root=str(data_dir), train=True, download=download, transform=train_tf)
        raw_test = datasets.FashionMNIST(root=str(data_dir), train=False, download=download, transform=test_tf)
        all_class_names = FASHION_MNIST_CLASSES
        in_channels = 1
    elif dataset_name == "cifar10":
        raw_train = datasets.CIFAR10(root=str(data_dir), train=True, download=download, transform=train_tf)
        raw_test = datasets.CIFAR10(root=str(data_dir), train=False, download=download, transform=test_tf)
        all_class_names = CIFAR10_CLASSES
        in_channels = 3
    else:
        raise ValueError(f"Jeu de données inconnu : {dataset_name}")

    train_ds = FilteredRemappedDataset(
        raw_train,
        selected_classes=selected_classes,
        max_samples=dcfg.get("max_train_samples"),
        seed=seed,
    )
    test_ds = FilteredRemappedDataset(
        raw_test,
        selected_classes=selected_classes,
        max_samples=dcfg.get("max_test_samples"),
        seed=seed + 1,
    )

    if selected_classes is not None:
        class_names = [all_class_names[c] for c in selected_classes]
    else:
        class_names = list(all_class_names)

    metadata = {
        "dataset": dataset_name,
        "in_channels": in_channels,
        "image_size": image_size,
        "num_classes": len(class_names),
        "class_names": class_names,
        "selected_classes": selected_classes,
        "train_size": len(train_ds),
        "test_size": len(test_ds),
    }
    return train_ds, test_ds, metadata


def get_dataloaders(
    cfg: Dict[str, Any],
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Retourne les DataLoaders train et test prêts pour GPU (Colab / Kaggle / local)."""
    train_ds, test_ds, metadata = get_datasets(cfg, download=download)
    dcfg = cfg["data"]
    batch_size = int(dcfg.get("batch_size", 128))
    num_workers = int(dcfg.get("num_workers", 2))
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader, metadata
