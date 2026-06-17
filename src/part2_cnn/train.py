"""
Partie II - Entraînement / évaluation des modèles images.

Identique dans l'esprit à la boucle de la partie I (forward, perte, backward,
step) mais instrumenté pour mesurer le temps d'entraînement (coût de calcul),
utile à la comparaison MLP vs CNN et entre variantes architecturales.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    train_time: float = 0.0


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total_loss += criterion(logits, y).item() * X.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += X.size(0)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, device, epochs=8, lr=1e-3,
                verbose=True):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = History()
    best_val, best_state = -1.0, None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * X.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += X.size(0)

        tr_loss, tr_acc = run_loss / n, correct / n
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.train_acc.append(tr_acc)
        history.val_acc.append(va_acc)
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if verbose:
            print(f"  époque {epoch:2d} | perte tr {tr_loss:.4f} acc {tr_acc:.3f} "
                  f"| val acc {va_acc:.3f}")
    history.train_time = time.perf_counter() - t0
    return history, best_state, best_val
