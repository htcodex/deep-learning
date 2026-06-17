"""
Partie III - Préparation des données séquentielles.

Deux usages d'un même corpus parallèle anglais -> français :

  A) Traduction (Seq2Seq), niveau MOT :
        - tokenisation par espaces ;
        - vocabulaires source/cible séparés ;
        - <bos>/<eos> côté cible, padding et longueurs valides (masquage).

  B) Modèle de langage (LM), niveau CARACTÈRE :
        - on concatène les phrases françaises ;
        - on découpe en fenêtres de longueur fixe ;
        - tâche = prédire le caractère suivant (perplexité).

Le pipeline suit la synthèse RNN/Seq2Seq (sections 8 et 2.1/2.3).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset

from part3_seq.vocab import Vocab

DATA_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "fra_eng_small.txt")


# --------------------------------------------------------------------------- #
# Chargement du corpus
# --------------------------------------------------------------------------- #
def read_pairs(path: str = DATA_FILE):
    """Lit le fichier 'anglais<TAB>francais' -> liste de (src_tokens, tgt_tokens)."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            en, fr = line.split("\t")
            pairs.append((en.lower().split(), fr.lower().split()))
    return pairs


# --------------------------------------------------------------------------- #
# A) Données Seq2Seq (niveau mot)
# --------------------------------------------------------------------------- #
@dataclass
class Seq2SeqData:
    train_loader: DataLoader
    val_loader: DataLoader
    src_vocab: Vocab
    tgt_vocab: Vocab
    pairs_val: list
    max_len: int


def build_seq2seq_data(batch_size: int = 16, val_ratio: float = 0.15,
                       seed: int = 42, max_len: int = 12) -> Seq2SeqData:
    pairs = read_pairs()
    src_vocab = Vocab((src for src, _ in pairs), min_freq=1)
    tgt_vocab = Vocab((tgt for _, tgt in pairs), min_freq=1)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g).tolist()
    n_val = max(1, int(val_ratio * len(pairs)))
    val_idx = set(perm[:n_val])

    def encode_pair(src, tgt):
        src_ids = src_vocab.encode(src, add_eos=True)
        tgt_in = tgt_vocab.encode(tgt, add_bos=True)          # entrée décodeur
        tgt_out = tgt_vocab.encode(tgt, add_eos=True)         # cible décalée
        return src_ids, tgt_in, tgt_out

    train, val, pairs_val = [], [], []
    for i, (src, tgt) in enumerate(pairs):
        item = encode_pair(src, tgt)
        if i in val_idx:
            val.append(item)
            pairs_val.append((src, tgt))
        else:
            train.append(item)

    def collate(batch):
        src = [torch.tensor(b[0]) for b in batch]
        tin = [torch.tensor(b[1]) for b in batch]
        tout = [torch.tensor(b[2]) for b in batch]
        src_len = torch.tensor([len(s) for s in src])
        src = pad_sequence(src, batch_first=True, padding_value=src_vocab.pad)
        tin = pad_sequence(tin, batch_first=True, padding_value=tgt_vocab.pad)
        tout = pad_sequence(tout, batch_first=True, padding_value=tgt_vocab.pad)
        return src, src_len, tin, tout

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate)
    val_loader = DataLoader(val, batch_size=batch_size, collate_fn=collate)
    return Seq2SeqData(train_loader, val_loader, src_vocab, tgt_vocab,
                       pairs_val, max_len)


# --------------------------------------------------------------------------- #
# B) Données modèle de langage (niveau caractère)
# --------------------------------------------------------------------------- #
@dataclass
class LMData:
    train_loader: DataLoader
    val_loader: DataLoader
    vocab: Vocab
    seq_len: int


def build_lm_data(seq_len: int = 40, batch_size: int = 32, seed: int = 42,
                  stride: int | None = None) -> LMData:
    pairs = read_pairs()
    # corpus = phrases (source ET cible) concaténées pour disposer d'assez de
    # matière au niveau caractère. Séparées par ' | ' pour marquer la frontière.
    text = " | ".join(" ".join(src) + " = " + " ".join(tgt) for src, tgt in pairs)
    chars = list(text)
    vocab = Vocab([chars], min_freq=1)
    ids = vocab.encode(chars)

    # fenêtres glissantes (chevauchement) -> davantage d'exemples d'apprentissage.
    if stride is None:
        stride = max(1, seq_len // 3)
    X, Y = [], []
    for i in range(0, len(ids) - seq_len - 1, stride):
        X.append(ids[i:i + seq_len])
        Y.append(ids[i + 1:i + seq_len + 1])
    X = torch.tensor(X, dtype=torch.long)
    Y = torch.tensor(Y, dtype=torch.long)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_val = max(1, int(0.15 * len(X)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_loader = DataLoader(TensorDataset(X[train_idx], Y[train_idx]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[val_idx], Y[val_idx]),
                            batch_size=batch_size)
    return LMData(train_loader, val_loader, vocab, seq_len)


if __name__ == "__main__":
    s = build_seq2seq_data()
    print("Seq2Seq: src vocab", len(s.src_vocab), "tgt vocab", len(s.tgt_vocab),
          "| val pairs", len(s.pairs_val))
    lm = build_lm_data()
    print("LM: vocab", len(lm.vocab), "| batches train", len(lm.train_loader))
