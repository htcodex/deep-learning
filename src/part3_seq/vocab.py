"""
Partie III - Vocabulaire et tokens spéciaux.

Implémente un Vocabulaire minimal mais complet :
    - tokens spéciaux <pad>, <bos>, <eos>, <unk> (cf. synthèse, section 8.2) ;
    - construction à partir d'un corpus avec seuil de fréquence minimal ;
    - encodage / décodage entre tokens et indices.

Sert à la fois au modèle de langage (niveau caractère) et au Seq2Seq (niveau mot).
"""
from __future__ import annotations

from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


class Vocab:
    def __init__(self, tokens_corpus, min_freq: int = 1):
        """`tokens_corpus` : itérable de listes de tokens."""
        counter = Counter()
        for tokens in tokens_corpus:
            counter.update(tokens)
        # tokens spéciaux d'abord (indices 0..3 stables)
        self.itos = list(SPECIALS)
        for tok, freq in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
            if freq >= min_freq and tok not in SPECIALS:
                self.itos.append(tok)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @property
    def pad(self):
        return self.stoi[PAD]

    @property
    def bos(self):
        return self.stoi[BOS]

    @property
    def eos(self):
        return self.stoi[EOS]

    @property
    def unk(self):
        return self.stoi[UNK]

    def encode(self, tokens, add_bos=False, add_eos=False):
        ids = [self.stoi.get(t, self.unk) for t in tokens]
        if add_bos:
            ids = [self.bos] + ids
        if add_eos:
            ids = ids + [self.eos]
        return ids

    def decode(self, ids, strip_special=True):
        toks = []
        for i in ids:
            tok = self.itos[i] if 0 <= i < len(self.itos) else UNK
            if strip_special and tok in SPECIALS:
                if tok == EOS:
                    break
                continue
            toks.append(tok)
        return toks
