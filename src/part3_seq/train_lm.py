"""
Partie III - Entraînement des modèles de langage récurrents.

Démontre :
    - l'apprentissage par BPTT (rétropropagation à travers le temps) ;
    - l'effet du gradient clipping (clip_grad_norm_) sur la stabilité ;
    - la perplexité comme métrique d'évaluation.

On enregistre, à chaque pas, la norme du gradient avant clipping pour
illustrer expérimentalement le phénomène d'explosion / sa maîtrise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from part3_seq.metrics import perplexity_from_loss


@dataclass
class LMHistory:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_ppl: list = field(default_factory=list)
    grad_norms: list = field(default_factory=list)   # norme avant clipping


@torch.no_grad()
def evaluate_lm(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        logits, _ = model(X)
        loss = criterion(logits.reshape(-1, logits.size(-1)), Y.reshape(-1))
        total += loss.item() * Y.numel()
        n += Y.numel()
    mean = total / n
    return mean, perplexity_from_loss(mean)


def train_lm(model, train_loader, val_loader, device, epochs: int = 15,
             lr: float = 3e-3, clip: float | None = 1.0, verbose: bool = True):
    """
    Entraîne un LM. `clip` = seuil de clipping (None pour désactiver).
    Renvoie (history, best_val_ppl).
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = LMHistory()
    best_ppl = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            logits, _ = model(X)
            loss = criterion(logits.reshape(-1, logits.size(-1)), Y.reshape(-1))
            loss.backward()

            # norme du gradient AVANT clipping (pour l'analyse)
            total_norm = torch.sqrt(sum(
                p.grad.detach().pow(2).sum() for p in model.parameters()
                if p.grad is not None))
            history.grad_norms.append(float(total_norm))

            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            optimizer.step()
            run += loss.item() * Y.numel()
            n += Y.numel()

        tr_loss = run / n
        va_loss, va_ppl = evaluate_lm(model, val_loader, criterion, device)
        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.val_ppl.append(va_ppl)
        best_ppl = min(best_ppl, va_ppl)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"    époque {epoch:2d} | perte tr {tr_loss:.3f} "
                  f"| val ppl {va_ppl:.2f}")
    return history, best_ppl
