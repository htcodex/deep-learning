"""
Partie III - Métriques séquentielles : perplexité et BLEU.

Perplexité (synthèse 2.3) :
    PPL = exp( - (1/T) * somme_t log P(x_t | x_<t) ) = exp(perte CE moyenne).

BLEU (synthèse 10.6) :
    précision des n-grammes (1..k) pondérée géométriquement,
    multipliée par une pénalité de brièveté (brevity penalty).
Implémentation autonome (sans dépendance externe) au niveau token.
"""
from __future__ import annotations

import math
from collections import Counter


def perplexity_from_loss(mean_ce_loss: float) -> float:
    """Perplexité à partir de la perte d'entropie croisée moyenne (en nats)."""
    return math.exp(mean_ce_loss)


def _ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(reference, candidate, max_n: int = 4) -> float:
    """BLEU d'une phrase (listes de tokens). Lissage +1 sur les n-grammes>1."""
    if len(candidate) == 0:
        return 0.0
    weights = [1.0 / max_n] * max_n
    log_prec = 0.0
    for n in range(1, max_n + 1):
        cand_ng = _ngram_counts(candidate, n)
        ref_ng = _ngram_counts(reference, n)
        if not cand_ng:
            overlap, total = 0, 1
        else:
            overlap = sum(min(c, ref_ng.get(g, 0)) for g, c in cand_ng.items())
            total = sum(cand_ng.values())
        # lissage : évite log(0) pour les n-grammes d'ordre élevé
        smooth = 0.0 if n == 1 else 1.0
        prec = (overlap + smooth) / (total + smooth)
        prec = max(prec, 1e-9)
        log_prec += weights[n - 1] * math.log(prec)
    # pénalité de brièveté
    r, c = len(reference), len(candidate)
    bp = 1.0 if c > r else math.exp(1 - r / max(c, 1))
    return bp * math.exp(log_prec)


def corpus_bleu(references, candidates, max_n: int = 4) -> float:
    """BLEU moyen sur un corpus (moyenne des BLEU de phrase)."""
    if not candidates:
        return 0.0
    scores = [sentence_bleu(r, c, max_n) for r, c in zip(references, candidates)]
    return sum(scores) / len(scores)
