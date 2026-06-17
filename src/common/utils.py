"""
Utilitaires communs aux trois parties du projet.

Regroupe :
    - la gestion reproductible de l'aléatoire (set_seed) ;
    - la sélection du device CPU/GPU (try_gpu) conforme à la fiche MLP ;
    - des aides de tracé (matplotlib) ;
    - quelques fonctions de mesure du temps.

Ces fonctions sont volontairement simples et commentées pour servir de
support pédagogique au rapport.
"""
from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Reproductibilité
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour rendre les expériences reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Comportement déterministe des conv (au prix d'un léger surcoût)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------- #
# Gestion du device (cf. fiche de synthèse MLP, section 8)
# --------------------------------------------------------------------------- #
def cpu() -> torch.device:
    return torch.device("cpu")


def gpu(i: int = 0) -> torch.device:
    return torch.device(f"cuda:{i}")


def num_gpus() -> int:
    return torch.cuda.device_count()


def try_gpu(i: int = 0) -> torch.device:
    """Renvoie le i-ème GPU s'il existe, sinon le CPU."""
    if num_gpus() >= i + 1:
        return gpu(i)
    return cpu()


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"GPU ({torch.cuda.get_device_name(device.index or 0)})"
    return "CPU"


# --------------------------------------------------------------------------- #
# Chronométrage
# --------------------------------------------------------------------------- #
@contextmanager
def timer(label: str = "bloc"):
    """Mesure le temps d'exécution d'un bloc de code."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"[temps] {label}: {elapsed:.2f} s")


def count_parameters(model: torch.nn.Module) -> int:
    """Nombre de paramètres entraînables d'un modèle."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Tracés
# --------------------------------------------------------------------------- #
def plot_curves(history: dict, keys, title: str, ylabel: str, save_path: str,
                xlabel: str = "Époque"):
    """Trace une ou plusieurs courbes contenues dans un dictionnaire `history`."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4.5))
    for key in keys:
        if key in history and len(history[key]) > 0:
            plt.plot(range(1, len(history[key]) + 1), history[key], marker="o",
                     markersize=3, label=key)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[figure] sauvegardée -> {save_path}")


def savefig(fig, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"[figure] sauvegardée -> {save_path}")
    import matplotlib.pyplot as plt
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Petites aides
# --------------------------------------------------------------------------- #
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
