"""
Partie III - Modèles de langage récurrents (RNN, LSTM, GRU).

Un seul squelette `RNNLanguageModel` qui sélectionne la cellule récurrente
selon `cell` ('rnn' | 'lstm' | 'gru'). Permet une comparaison équitable :
même dimension cachée, même embedding, même tête de sortie.

Équations rappelées dans la synthèse :
    RNN  : h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)
    LSTM : portes f, i, o + état de cellule c_t (mémoire longue)
    GRU  : portes z (update) et r (reset), mémoire intégrée à h_t
"""
from __future__ import annotations

import torch
from torch import nn

CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}


class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden: int = 128,
                 cell: str = "gru", num_layers: int = 1):
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"cell inconnu: {cell}")
        self.cell = cell
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.rnn = CELLS[cell](embed_dim, hidden, num_layers=num_layers,
                               batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, state=None):
        emb = self.embed(x)                      # (B, T, E)
        out, state = self.rnn(emb, state)        # (B, T, H)
        logits = self.out(out)                   # (B, T, V)
        return logits, state
