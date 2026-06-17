"""
Partie I - Préparation des données tabulaires.

Dataset : Breast Cancer Wisconsin (Diagnostic).
    - 569 exemples, 30 variables numériques, 2 classes (malin / bénin).
    - Disponible directement via scikit-learn (aucun téléchargement réseau),
      ce qui rend la partie I entièrement reproductible hors ligne.

Pipeline (cf. consigne « nettoyage, encodage, normalisation, séparation ») :
    1. Chargement.
    2. Vérification des valeurs manquantes (nettoyage).
    3. Séparation stratifiée apprentissage / validation / test (60/20/20).
    4. Standardisation (z-score) ajustée UNIQUEMENT sur l'apprentissage
       pour éviter toute fuite d'information (data leakage).
    5. Conversion en tenseurs PyTorch + DataLoader.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TabularData:
    """Conteneur des jeux de données prêts à l'emploi."""
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    n_features: int
    n_classes: int
    feature_names: list
    class_names: list
    # tenseurs bruts (utiles pour métriques globales)
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor


def load_tabular(batch_size: int = 32, seed: int = 42) -> TabularData:
    raw = load_breast_cancer()
    X = raw.data.astype(np.float32)            # (569, 30)
    y = raw.target.astype(np.int64)            # 0 = malin, 1 = bénin

    # 2. Nettoyage : ce dataset ne contient pas de NaN, on le vérifie explicitement.
    assert not np.isnan(X).any(), "Valeurs manquantes détectées dans les variables."

    # 3. Séparation stratifiée 60 / 20 / 20.
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    # 4. Standardisation ajustée sur l'apprentissage uniquement.
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # 5. Tenseurs + DataLoader.
    to_t = lambda a, dt: torch.tensor(a, dtype=dt)
    Xtr, ytr = to_t(X_train, torch.float32), to_t(y_train, torch.long)
    Xva, yva = to_t(X_val, torch.float32), to_t(y_val, torch.long)
    Xte, yte = to_t(X_test, torch.float32), to_t(y_test, torch.long)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size,
                              shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size)

    return TabularData(
        train_loader, val_loader, test_loader,
        n_features=X.shape[1], n_classes=2,
        feature_names=list(raw.feature_names), class_names=list(raw.target_names),
        X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte,
    )


if __name__ == "__main__":
    d = load_tabular()
    print("features :", d.n_features, "| classes :", d.class_names)
    print("train/val/test :", len(d.y_train), len(d.y_val), len(d.y_test))
