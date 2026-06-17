"""
Partie II - Visualisation et interprétation des représentations internes.

Fournit :
    - l'affichage d'un échantillon d'images du dataset ;
    - la visualisation des cartes de caractéristiques (feature maps) produites
      par la première couche convolutive d'un CNN entraîné ;
    - la visualisation des filtres appris.

Ces visualisations alimentent l'interprétation demandée en partie II.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import torch


def show_samples(loader, class_names, save_path, n=10):
    X, y = next(iter(loader))
    n = min(n, X.size(0))
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.8))
    for i in range(n):
        axes[i].imshow(X[i, 0].numpy(), cmap="gray")
        axes[i].set_title(class_names[y[i].item()], fontsize=7)
        axes[i].axis("off")
    fig.suptitle("Partie II - Échantillon d'images", y=1.05)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] échantillon -> {save_path}")


@torch.no_grad()
def show_feature_maps(model, loader, device, save_path, max_maps=8):
    """Affiche l'image d'entrée et les cartes d'activation de la 1ère conv."""
    model.eval()
    X, y = next(iter(loader))
    img = X[:1].to(device)
    fmaps = model.feature_maps(img).cpu()[0]          # (C, H, W)
    c = min(max_maps, fmaps.size(0))

    fig, axes = plt.subplots(1, c + 1, figsize=(1.6 * (c + 1), 2))
    axes[0].imshow(X[0, 0].numpy(), cmap="gray")
    axes[0].set_title("entrée", fontsize=8)
    axes[0].axis("off")
    for i in range(c):
        axes[i + 1].imshow(fmaps[i].numpy(), cmap="viridis")
        axes[i + 1].set_title(f"filtre {i}", fontsize=8)
        axes[i + 1].axis("off")
    fig.suptitle("Partie II - Cartes de caractéristiques (1re convolution)", y=1.08)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] cartes de caractéristiques -> {save_path}")


@torch.no_grad()
def show_filters(model, save_path, max_filters=8):
    """Affiche les noyaux appris de la première couche convolutive."""
    first_conv = model.features[0]
    W = first_conv.weight.detach().cpu()              # (Cout, Cin, kh, kw)
    c = min(max_filters, W.size(0))
    fig, axes = plt.subplots(1, c, figsize=(1.4 * c, 1.8))
    for i in range(c):
        axes[i].imshow(W[i, 0].numpy(), cmap="gray")
        axes[i].set_title(f"K{i}", fontsize=8)
        axes[i].axis("off")
    fig.suptitle("Partie II - Filtres appris (1re convolution)", y=1.1)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] filtres appris -> {save_path}")
