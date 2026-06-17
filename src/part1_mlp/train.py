"""
Partie I - Boucle d'entraînement et d'évaluation du MLP.

Illustre concrètement les concepts de la fiche :
    - propagation avant (forward) ;
    - calcul de la perte (CrossEntropyLoss) ;
    - rétropropagation (loss.backward()) ;
    - mise à jour des paramètres (optimizer.step()) ;
    - cohérence modèle/données sur le même device.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Perte et exactitude moyennes sur un loader (mode eval, sans gradient)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += X.size(0)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, device,
                epochs: int = 60, lr: float = 1e-3, weight_decay: float = 1e-4,
                verbose: bool = True):
    """
    Entraîne un modèle de classification et renvoie (history, best_state).

    Conserve l'état (state_dict) de la meilleure époque selon l'exactitude
    de validation -> servira pour la sauvegarde du « meilleur modèle ».
    """
    model.to(device)                                   # modèle sur le device
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)

    history = History()
    best_val_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)         # données sur le même device
            optimizer.zero_grad()                     # remise à zéro des gradients
            logits = model(X)                         # propagation avant
            loss = criterion(logits, y)               # perte
            loss.backward()                           # rétropropagation
            optimizer.step()                          # mise à jour des paramètres

            run_loss += loss.item() * X.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += X.size(0)

        tr_loss, tr_acc = run_loss / n, correct / n
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.train_acc.append(tr_acc)
        history.val_acc.append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  époque {epoch:3d} | perte tr {tr_loss:.4f} acc {tr_acc:.3f} "
                  f"| perte val {va_loss:.4f} acc {va_acc:.3f}")

    return history, best_state, best_val_acc
