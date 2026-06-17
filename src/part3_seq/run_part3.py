"""
Partie III - Script principal exécutable.

Enchaîne les consignes :
    1. Rappel : objectif probabiliste d'un LM, règle de chaîne, perplexité.
    2. Préparation des données (tokenisation, vocabulaire, tokens spéciaux,
       padding, masquage, mini-lots).
    3. Comparaison RNN / LSTM / GRU (perplexité, stabilité, coût).
    4. Effet du gradient clipping (BPTT).
    5. Système Seq2Seq encodeur-décodeur (teacher forcing).
    6. Décodage glouton vs beam search + évaluation BLEU.

Exécution :  python src/part3_seq/run_part3.py --lm-epochs 20 --s2s-epochs 60
"""
from __future__ import annotations

import json
import os
import sys
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "outputs", "part3")

import torch

from common.utils import (count_parameters, describe_device, ensure_dir,
                          plot_curves, set_seed, try_gpu)
from part3_seq.data import build_lm_data, build_seq2seq_data
from part3_seq.decoding import beam_search, greedy_decode
from part3_seq.lm_models import RNNLanguageModel
from part3_seq.metrics import corpus_bleu, sentence_bleu
from part3_seq.seq2seq import Decoder, Encoder, Seq2Seq
from part3_seq.train_lm import train_lm
from part3_seq.train_seq2seq import evaluate_seq2seq, train_seq2seq

THEORY = """
================= PARTIE III - MODÈLES DE SÉQUENCES =================
- Objectif d'un modèle de langage : attribuer P(x1,...,xT).
  Règle de chaîne : P(x1..xT) = prod_t P(xt | x1..x_{t-1}).
  Tout revient à prédire le PROCHAIN token connaissant le passé.
- Perplexité : PPL = exp(perte CE moyenne). Plus faible = meilleur.
- RNN : état caché h_t transmet la mémoire de pas en pas.
- BPTT : on déplie dans le temps ; gradients = produits de jacobiens
  -> évanescents ou explosifs. Le gradient clipping limite l'explosion.
- LSTM/GRU : des portes créent un chemin stable pour la mémoire longue.
- Seq2Seq : un encodeur compresse la source, un décodeur génère la cible.
=====================================================================
"""


def main(lm_epochs=20, s2s_epochs=60, seed=42):
    ensure_dir(OUT)
    set_seed(seed)
    device = try_gpu()
    print(THEORY)
    print(f"[device] {describe_device(device)}\n")
    results = {}

    # ===================================================================== #
    # PARTIE LM : RNN vs LSTM vs GRU + gradient clipping
    # ===================================================================== #
    lm = build_lm_data(seq_len=40, batch_size=32, seed=seed)
    print(f"[LM] vocab caractères = {len(lm.vocab)}, "
          f"batches train = {len(lm.train_loader)}\n")

    print("===== Comparaison RNN / LSTM / GRU (modèle de langage) =====")
    lm_curves_ppl, lm_results = {}, {}
    for cell in ["rnn", "lstm", "gru"]:
        set_seed(seed)
        model = RNNLanguageModel(len(lm.vocab), embed_dim=48, hidden=128, cell=cell)
        print(f"\n--- {cell.upper()} ({count_parameters(model)} params) ---")
        t0 = time.perf_counter()
        hist, best_ppl = train_lm(model, lm.train_loader, lm.val_loader, device,
                                  epochs=lm_epochs, clip=1.0)
        dt = time.perf_counter() - t0
        lm_curves_ppl[cell.upper()] = hist.val_ppl
        lm_results[cell] = {"params": count_parameters(model),
                            "best_val_ppl": round(best_ppl, 3),
                            "train_time_s": round(dt, 2)}
        print(f"    -> meilleure perplexité val = {best_ppl:.2f} | {dt:.1f}s")
    results["lm_comparison"] = lm_results
    plot_curves(lm_curves_ppl, keys=list(lm_curves_ppl),
                title="Partie III - Perplexité de validation : RNN vs LSTM vs GRU",
                ylabel="Perplexité (validation)",
                save_path=os.path.join(OUT, "lm_perplexity.png"))

    # ---- Effet du gradient clipping (sur un GRU) ------------------------- #
    # On utilise un RNN simple avec un taux d'apprentissage élevé : c'est le
    # cadre classique où le gradient peut exploser (cf. synthèse 4.2-4.3).
    print("\n===== Effet du gradient clipping (BPTT, RNN simple, lr élevé) =====")
    clip_curves = {}
    clip_grad_norms = {}
    for label, clip in [("sans clipping", None), ("avec clipping (1.0)", 1.0)]:
        set_seed(seed)
        model = RNNLanguageModel(len(lm.vocab), embed_dim=48, hidden=128, cell="rnn")
        hist, best_ppl = train_lm(model, lm.train_loader, lm.val_loader, device,
                                  epochs=lm_epochs, lr=3e-2, clip=clip,
                                  verbose=False)
        clip_curves[label] = hist.val_ppl
        clip_grad_norms[label] = hist.grad_norms
        results.setdefault("gradient_clipping", {})[label] = {
            "best_val_ppl": round(best_ppl, 3),
            "max_grad_norm": round(max(hist.grad_norms), 3),
            "mean_grad_norm": round(sum(hist.grad_norms) / len(hist.grad_norms), 3),
        }
        print(f"  {label:22s} | ppl {best_ppl:.2f} "
              f"| norme grad max {max(hist.grad_norms):.2f}")
    plot_curves(clip_curves, keys=list(clip_curves),
                title="Partie III - Perplexité : effet du gradient clipping (lr élevé)",
                ylabel="Perplexité (validation)",
                save_path=os.path.join(OUT, "clipping_perplexity.png"))
    # courbe des normes de gradient
    plot_curves({k: v for k, v in clip_grad_norms.items()},
                keys=list(clip_grad_norms),
                title="Partie III - Norme du gradient (avant clipping) par itération",
                ylabel="||gradient||", xlabel="Itération",
                save_path=os.path.join(OUT, "clipping_grad_norm.png"))

    # ===================================================================== #
    # PARTIE SEQ2SEQ : traduction anglais -> français
    # ===================================================================== #
    print("\n===== Système Seq2Seq (traduction EN -> FR) =====")
    s2s = build_seq2seq_data(batch_size=16, seed=seed)
    print(f"[Seq2Seq] vocab src = {len(s2s.src_vocab)}, "
          f"vocab tgt = {len(s2s.tgt_vocab)}, "
          f"paires val = {len(s2s.pairs_val)}")
    enc = Encoder(len(s2s.src_vocab), embed_dim=64, hidden=128,
                  pad_idx=s2s.src_vocab.pad)
    dec = Decoder(len(s2s.tgt_vocab), embed_dim=64, hidden=128,
                  pad_idx=s2s.tgt_vocab.pad)
    model = Seq2Seq(enc, dec)
    print(f"[Seq2Seq] paramètres = {count_parameters(model)}")
    hist, best_state, best_ppl = train_seq2seq(
        model, s2s.train_loader, s2s.val_loader, s2s.tgt_vocab.pad, device,
        epochs=s2s_epochs)
    model.load_state_dict(best_state)
    print(f"[Seq2Seq] meilleure perplexité validation = {best_ppl:.2f}")
    plot_curves({"train": hist.train_loss, "val": hist.val_loss},
                keys=["train", "val"],
                title="Partie III - Seq2Seq : perte d'entraînement et validation",
                ylabel="Perte (CE masquée)",
                save_path=os.path.join(OUT, "seq2seq_loss.png"))

    # ---- Décodage glouton vs beam search + BLEU -------------------------- #
    print("\n===== Décodage glouton vs beam search (sur la validation) =====")
    refs, greedy_hyps, beam_hyps = [], [], []
    examples = []
    for (src_tok, tgt_tok) in s2s.pairs_val:
        src_ids = torch.tensor(s2s.src_vocab.encode(src_tok, add_eos=True))
        g_ids = greedy_decode(model, src_ids, s2s.tgt_vocab, device,
                              max_len=s2s.max_len)
        b_ids = beam_search(model, src_ids, s2s.tgt_vocab, device,
                            beam_width=3, max_len=s2s.max_len)
        g_toks = s2s.tgt_vocab.decode(g_ids)
        b_toks = s2s.tgt_vocab.decode(b_ids)
        refs.append(tgt_tok)
        greedy_hyps.append(g_toks)
        beam_hyps.append(b_toks)
        examples.append({
            "source": " ".join(src_tok),
            "reference": " ".join(tgt_tok),
            "greedy": " ".join(g_toks),
            "beam": " ".join(b_toks),
        })

    bleu_greedy = corpus_bleu(refs, greedy_hyps)
    bleu_beam = corpus_bleu(refs, beam_hyps)
    exact_greedy = sum(g == r for g, r in zip(greedy_hyps, refs)) / len(refs)
    exact_beam = sum(b == r for b, r in zip(beam_hyps, refs)) / len(refs)
    print(f"  BLEU glouton = {bleu_greedy:.3f} | exact-match = {exact_greedy:.2%}")
    print(f"  BLEU beam    = {bleu_beam:.3f} | exact-match = {exact_beam:.2%}")
    print("\n  Exemples de traductions :")
    for ex in examples[:8]:
        print(f"    EN: {ex['source']:28s} REF: {ex['reference']:24s} "
              f"-> greedy: {ex['greedy']:24s} | beam: {ex['beam']}")

    results["seq2seq"] = {
        "params": count_parameters(model),
        "best_val_ppl": round(best_ppl, 3),
        "bleu_greedy": round(bleu_greedy, 4),
        "bleu_beam": round(bleu_beam, 4),
        "exact_match_greedy": round(exact_greedy, 4),
        "exact_match_beam": round(exact_beam, 4),
        "examples": examples,
    }
    results["device"] = describe_device(device)
    with open(os.path.join(OUT, "results_part3.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[résultats] -> {os.path.join(OUT, 'results_part3.json')}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm-epochs", type=int, default=20)
    ap.add_argument("--s2s-epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(lm_epochs=args.lm_epochs, s2s_epochs=args.s2s_epochs, seed=args.seed)
