"""
Point d'entrée global du projet : exécute les trois parties de bout en bout
et regroupe les sorties dans outputs/.

Usage :
    python run_all.py                 # exécution complète (réglages par défaut)
    python run_all.py --quick         # exécution rapide (démonstration)

Chaque partie peut aussi être lancée séparément :
    python src/part1_mlp/run_part1.py
    python src/part2_cnn/run_part2.py
    python src/part3_seq/run_part3.py
"""
from __future__ import annotations

import argparse
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from part1_mlp.run_part1 import main as run_part1
from part2_cnn.run_part2 import main as run_part2
from part3_seq.run_part3 import main as run_part3


def banner(text):
    print("\n" + "#" * 72)
    print("#  " + text)
    print("#" * 72 + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="exécution rapide (moins d'époques / sous-échantillon réduit)")
    args = ap.parse_args()

    if args.quick:
        p1 = dict(epochs=20)
        p2 = dict(epochs=3, subset=4000)
        p3 = dict(lm_epochs=10, s2s_epochs=40)
    else:
        p1 = dict(epochs=80)
        p2 = dict(epochs=8, subset=10000)
        p3 = dict(lm_epochs=25, s2s_epochs=150)

    banner("PARTIE I - MLP / DONNÉES TABULAIRES")
    run_part1(**p1)

    banner("PARTIE II - CNN / IMAGES")
    run_part2(**p2)

    banner("PARTIE III - RNN / LSTM / GRU / SEQ2SEQ")
    run_part3(**p3)

    banner("TERMINÉ - voir le dossier outputs/ et report/RAPPORT.md")


if __name__ == "__main__":
    main()
