"""
Métriques de classification communes (parties I et II).

S'appuie sur scikit-learn pour accuracy, precision, recall, F1 et matrice de
confusion, puis fournit une fonction de tracé de la matrice de confusion.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Renvoie (y_true, y_pred) pour tout un DataLoader, en mode évaluation."""
    model.eval()
    y_true, y_pred = [], []
    for X, y in loader:
        X = X.to(device)
        logits = model(X)
        pred = logits.argmax(dim=1).cpu()
        y_true.append(y)
        y_pred.append(pred)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def classification_report_dict(y_true, y_pred, average: str = "macro") -> dict:
    """Calcule les métriques principales sous forme de dictionnaire."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average,
                                           zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average,
                                     zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }


def plot_confusion(y_true, y_pred, class_names, title: str, save_path: str):
    """Trace et sauvegarde la matrice de confusion."""
    import os

    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 2,
                                    1.1 * len(class_names) + 1.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    print(f"[figure] matrice de confusion -> {save_path}")
    return cm
