"""
Partie III - Entraînement du système Seq2Seq.

Boucle classique avec teacher forcing + perte masquée + gradient clipping
(cf. squelette de la synthèse, section 14).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from part3_seq.metrics import perplexity_from_loss
from part3_seq.seq2seq import masked_cross_entropy


@dataclass
class S2SHistory:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_ppl: list = field(default_factory=list)


@torch.no_grad()
def evaluate_seq2seq(model, loader, pad_idx, device):
    model.eval()
    total, n = 0.0, 0
    for src, src_len, tin, tout in loader:
        src, tin, tout = src.to(device), tin.to(device), tout.to(device)
        logits = model(src, tin)
        loss = masked_cross_entropy(logits, tout, pad_idx)
        n_tok = (tout != pad_idx).sum().item()
        total += loss.item() * n_tok
        n += n_tok
    mean = total / max(n, 1)
    return mean, perplexity_from_loss(mean)


def train_seq2seq(model, train_loader, val_loader, pad_idx, device,
                  epochs: int = 40, lr: float = 2e-3, clip: float = 1.0,
                  verbose: bool = True):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = S2SHistory()
    best_ppl, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for src, src_len, tin, tout in train_loader:
            src, tin, tout = src.to(device), tin.to(device), tout.to(device)
            optimizer.zero_grad()
            logits = model(src, tin)                 # teacher forcing
            loss = masked_cross_entropy(logits, tout, pad_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            n_tok = (tout != pad_idx).sum().item()
            run += loss.item() * n_tok
            n += n_tok

        tr_loss = run / max(n, 1)
        va_loss, va_ppl = evaluate_seq2seq(model, val_loader, pad_idx, device)
        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.val_ppl.append(va_ppl)
        if va_ppl < best_ppl:
            best_ppl = va_ppl
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  époque {epoch:2d} | perte tr {tr_loss:.3f} "
                  f"| val ppl {va_ppl:.2f}")
    return history, best_state, best_ppl
