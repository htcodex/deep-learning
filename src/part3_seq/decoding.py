"""
Partie III - Stratégies de décodage à l'inférence (synthèse, section 11).

    - greedy_decode : décodage glouton (argmax à chaque pas) ;
    - beam_search   : conserve les k meilleures hypothèses partielles, avec
                      pénalisation de longueur (length normalization).

Les deux opèrent sur un seul exemple source à la fois (clarté pédagogique).
On travaille en log-probabilités (somme au lieu de produit, cf. 11.3).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def greedy_decode(model, src, tgt_vocab, device, max_len=12):
    """Décodage glouton : choisit le token le plus probable à chaque pas."""
    model.eval()
    src = src.to(device).unsqueeze(0)                 # (1, Ts)
    _, enc_state = model.encoder(src)
    context = enc_state[-1]
    state = enc_state
    cur = torch.tensor([[tgt_vocab.bos]], device=device)   # <bos>
    out_ids = []
    for _ in range(max_len):
        logits, state = model.decoder(cur, state, context)
        nxt = logits[:, -1].argmax(-1)                # (1,)
        tok = nxt.item()
        if tok == tgt_vocab.eos:
            break
        out_ids.append(tok)
        cur = nxt.unsqueeze(0)
    return out_ids


@torch.no_grad()
def beam_search(model, src, tgt_vocab, device, beam_width=3, max_len=12,
                alpha=0.7):
    """
    Beam search avec pénalisation de longueur :
        score(y) = (1/T^alpha) * somme_t log P(y_t | y_<t, x).
    Renvoie la meilleure séquence d'indices (hors tokens spéciaux).
    """
    model.eval()
    src = src.to(device).unsqueeze(0)
    _, enc_state = model.encoder(src)
    context = enc_state[-1]

    # une hypothèse = (log_prob_cumulé, liste_tokens, state, terminée?)
    beams = [(0.0, [tgt_vocab.bos], enc_state, False)]
    completed = []

    for _ in range(max_len):
        new_beams = []
        for logp, tokens, state, done in beams:
            if done:
                new_beams.append((logp, tokens, state, True))
                continue
            cur = torch.tensor([[tokens[-1]]], device=device)
            logits, new_state = model.decoder(cur, state, context)
            log_probs = F.log_softmax(logits[:, -1], dim=-1).squeeze(0)
            topk = torch.topk(log_probs, beam_width)
            for lp, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                seq = tokens + [idx]
                finished = (idx == tgt_vocab.eos)
                new_beams.append((logp + lp, seq, new_state, finished))

        # normalisation par la longueur pour comparer des hypothèses
        def norm_score(item):
            logp, tokens, _, _ = item
            length = max(len(tokens) - 1, 1)          # on retire <bos>
            return logp / (length ** alpha)

        new_beams.sort(key=norm_score, reverse=True)
        beams = new_beams[:beam_width]

        # déplacer les hypothèses terminées
        still = []
        for b in beams:
            if b[3]:
                completed.append(b)
            else:
                still.append(b)
        beams = still
        if not beams:
            break

    candidates = completed if completed else beams
    candidates.sort(key=lambda it: it[0] / (max(len(it[1]) - 1, 1) ** alpha),
                    reverse=True)
    best_tokens = candidates[0][1]
    # retirer <bos> et tout ce qui suit <eos>
    result = []
    for t in best_tokens[1:]:
        if t == tgt_vocab.eos:
            break
        result.append(t)
    return result
