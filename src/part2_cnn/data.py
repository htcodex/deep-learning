"""
Partie II - Préparation des données images.

Dataset principal : Fashion-MNIST (10 classes de vêtements, 28x28 niveaux de gris).
    - Plus difficile que MNIST -> creuse mieux l'écart MLP vs CNN.
    - Téléchargé via torchvision.

Robustesse : si le téléchargement échoue (pas de réseau), on bascule sur un jeu
synthétique structuré (motifs dépendants de la classe) afin que tout le pipeline
reste exécutable et démontrable hors ligne.

On peut limiter la taille (`subset`) pour accélérer les expériences sur CPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

FASHION_CLASSES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
                   "Sandale", "Chemise", "Basket", "Sac", "Bottine"]


@dataclass
class ImageData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: list
    in_channels: int
    img_size: int
    source: str  # "fashion-mnist" ou "synthetic"


def _synthetic_dataset(n_per_class: int = 300, img_size: int = 28, seed: int = 0):
    """Jeu synthétique : chaque classe = une orientation de bande + bruit."""
    g = torch.Generator().manual_seed(seed)
    n_classes = 10
    X, y = [], []
    for c in range(n_classes):
        for _ in range(n_per_class):
            img = 0.1 * torch.rand(img_size, img_size, generator=g)
            band = (c % 5) * 5 + 3
            if c < 5:                       # bandes horizontales
                img[band:band + 4, :] += 0.8
            else:                            # bandes verticales
                img[:, band:band + 4] += 0.8
            X.append(img.unsqueeze(0))
            y.append(c)
    X = torch.stack(X)
    y = torch.tensor(y, dtype=torch.long)
    perm = torch.randperm(len(y), generator=g)
    return X[perm], y[perm]


def load_images(dataset: str = "fashion", batch_size: int = 128,
                subset: int | None = 8000, seed: int = 42) -> ImageData:
    """
    Charge les images. `subset` limite le nombre d'exemples d'apprentissage
    (None = tout). Retourne des DataLoaders train/val/test.
    """
    torch.manual_seed(seed)
    try:
        import os

        from torchvision import datasets, transforms
        root = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "data", "torchvision")
        tfm = transforms.Compose([transforms.ToTensor()])  # [0,1], shape (1,28,28)
        DS = datasets.FashionMNIST if dataset == "fashion" else datasets.MNIST
        full_train = DS(root=root, train=True, download=True, transform=tfm)
        test_set = DS(root=root, train=False, download=True, transform=tfm)
        class_names = FASHION_CLASSES if dataset == "fashion" else \
            [str(i) for i in range(10)]

        # split train/val + sous-échantillonnage optionnel
        n_total = len(full_train)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=g)
        if subset is not None:
            perm = perm[:subset]
        n_val = max(1, int(0.15 * len(perm)))
        val_idx = perm[:n_val].tolist()
        train_idx = perm[n_val:].tolist()
        train_loader = DataLoader(Subset(full_train, train_idx),
                                  batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(Subset(full_train, val_idx), batch_size=batch_size)
        test_loader = DataLoader(test_set, batch_size=batch_size)
        return ImageData(train_loader, val_loader, test_loader, class_names,
                         in_channels=1, img_size=28, source=f"{dataset}-mnist")

    except Exception as exc:  # pragma: no cover - filet de sécurité hors ligne
        print(f"[data] téléchargement indisponible ({exc.__class__.__name__}: {exc}).")
        print("[data] bascule sur un jeu synthétique structuré.")
        Xtr, ytr = _synthetic_dataset(n_per_class=300, seed=seed)
        Xva, yva = _synthetic_dataset(n_per_class=60, seed=seed + 1)
        Xte, yte = _synthetic_dataset(n_per_class=80, seed=seed + 2)
        train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size,
                                  shuffle=True)
        val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size)
        test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size)
        return ImageData(train_loader, val_loader, test_loader,
                         [f"classe {i}" for i in range(10)],
                         in_channels=1, img_size=28, source="synthetic")


if __name__ == "__main__":
    d = load_images(subset=2000)
    xb, yb = next(iter(d.train_loader))
    print("source :", d.source, "| batch X :", tuple(xb.shape), "| y :", tuple(yb.shape))
