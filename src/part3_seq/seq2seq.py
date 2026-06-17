"""
Partie III - Architecture encodeur-décodeur (Seq2Seq récurrent).

Conforme à la synthèse (sections 9 et 10) :
    - Encodeur GRU : lit la source, renvoie ses états + l'état final ;
    - Décodeur GRU conditionnel : reçoit le token précédent, l'état caché et un
      vecteur de contexte (état final de l'encodeur, concaténé à chaque pas) ;
    - Teacher forcing pendant l'entraînement ;
    - Perte d'entropie croisée masquée (les positions <pad> sont ignorées).
"""
from __future__ import annotations

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden=128, num_layers=1,
                 pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(embed_dim, hidden, num_layers=num_layers,
                          batch_first=True)

    def forward(self, src):
        emb = self.embed(src)                  # (B, Ts, E)
        outputs, state = self.rnn(emb)         # state : (L, B, H)
        return outputs, state


class Decoder(nn.Module):
    """Décodeur conditionné par le contexte (état final de l'encodeur)."""

    def __init__(self, vocab_size, embed_dim=64, hidden=128, num_layers=1,
                 pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        # entrée du GRU = embedding du token + contexte (taille hidden)
        self.rnn = nn.GRU(embed_dim + hidden, hidden, num_layers=num_layers,
                          batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, tgt_in, state, context):
        """
        tgt_in  : (B, Tt) tokens d'entrée du décodeur (avec <bos>) ;
        state   : (L, B, H) état initial (issu de l'encodeur) ;
        context : (B, H) vecteur de contexte, répété à chaque pas de temps.
        """
        emb = self.embed(tgt_in)                          # (B, Tt, E)
        ctx = context.unsqueeze(1).expand(-1, emb.size(1), -1)  # (B, Tt, H)
        rnn_in = torch.cat([emb, ctx], dim=2)             # (B, Tt, E+H)
        out, state = self.rnn(rnn_in, state)              # (B, Tt, H)
        return self.out(out), state                       # logits (B, Tt, V)


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt_in):
        _, enc_state = self.encoder(src)
        context = enc_state[-1]                            # (B, H) dernière couche
        logits, _ = self.decoder(tgt_in, enc_state, context)
        return logits


def masked_cross_entropy(logits, target, pad_idx):
    """
    Perte d'entropie croisée ignorant les positions de padding (synthèse 10.4).
    logits : (B, T, V) ; target : (B, T).
    """
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    return criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
