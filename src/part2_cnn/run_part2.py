"""
Partie II - Script principal exécutable.

Enchaîne les consignes :
    1. Rappel : pourquoi un MLP est peu adapté aux images (affichage).
    2. Calculs manuels + implémentations corr2d / pooling vs PyTorch.
    3. Données images (Fashion-MNIST).
    4. CNN type LeNet + MLP baseline -> comparaison directe.
    5. Étude architecturale : padding, stride, pooling, nb de filtres, conv 1x1.
    6. Visualisation et interprétation des cartes de caractéristiques.
    7. Sauvegarde des métriques, courbes et tableaux comparatifs.

Exécution :  python src/part2_cnn/run_part2.py --epochs 6 --subset 8000
"""
from __future__ import annotations

import json
import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "outputs", "part2")

import torch
from torch import nn

from common.metrics import (classification_report_dict, collect_predictions,
                            plot_confusion)
from common.utils import (count_parameters, describe_device, ensure_dir,
                          plot_curves, set_seed, try_gpu)
from part2_cnn import manual_ops, visualize
from part2_cnn.data import load_images
from part2_cnn.models import LeNet, MLPImage
from part2_cnn.train import evaluate, train_model

WHY_CNN = """
================= PARTIE II - POURQUOI UN CNN PLUTÔT QU'UN MLP ? =================
- Un MLP aplatit l'image : il détruit la structure spatiale 2D et traite chaque
  pixel comme une variable indépendante.
- Pour une image 28x28, la 1re couche dense a déjà 784*h poids : explosion du
  nombre de paramètres, sur-apprentissage facile, aucune invariance.
- Les CNN reposent sur 3 idées :
    * LOCALITÉ        : un neurone ne regarde qu'un voisinage (champ réceptif) ;
    * PARTAGE DE POIDS: le même filtre balaye toute l'image (équivariance par
                        translation, bien moins de paramètres) ;
    * HIÉRARCHIE      : empiler conv+pooling construit des représentations de
                        plus en plus abstraites (bords -> motifs -> objets).
=================================================================================
"""


def main(epochs: int = 6, subset: int = 8000, seed: int = 42, dataset: str = "fashion"):
    ensure_dir(OUT)
    set_seed(seed)
    device = try_gpu()
    print(WHY_CNN)
    print(f"[device] {describe_device(device)}\n")
    results = {}

    # ---- 2. Opérations manuelles + calculs de tailles -------------------- #
    results["manual_ops"] = manual_ops.demo(verbose=True)
    print()

    # ---- 3. Données ------------------------------------------------------ #
    data = load_images(dataset=dataset, batch_size=128, subset=subset, seed=seed)
    print(f"[data] source = {data.source}, classes = {len(data.class_names)}\n")
    visualize.show_samples(data.train_loader, data.class_names,
                           os.path.join(OUT, "samples.png"))

    # ---- 4. MLP baseline vs CNN LeNet ------------------------------------ #
    print("===== MLP baseline =====")
    mlp = MLPImage(data.in_channels, data.img_size, len(data.class_names))
    mlp_hist, mlp_state, _ = train_model(mlp, data.train_loader, data.val_loader,
                                         device, epochs=epochs)
    print("\n===== CNN (LeNet) =====")
    cnn = LeNet(data.in_channels, data.img_size, len(data.class_names),
                channels=(6, 16), padding=2, pool="max")
    cnn_hist, cnn_state, _ = train_model(cnn, data.train_loader, data.val_loader,
                                         device, epochs=epochs)

    crit = nn.CrossEntropyLoss()
    mlp_test = evaluate(mlp, data.test_loader, crit, device)
    cnn.load_state_dict(cnn_state)
    cnn_test = evaluate(cnn, data.test_loader, crit, device)

    results["mlp_vs_cnn"] = {
        "MLP": {"params": count_parameters(mlp), "test_acc": mlp_test[1],
                "train_time_s": mlp_hist.train_time},
        "CNN": {"params": count_parameters(cnn), "test_acc": cnn_test[1],
                "train_time_s": cnn_hist.train_time},
    }
    print(f"\n[comparaison] MLP test acc = {mlp_test[1]:.3f} "
          f"({count_parameters(mlp)} params) | "
          f"CNN test acc = {cnn_test[1]:.3f} ({count_parameters(cnn)} params)")

    plot_curves({"MLP": mlp_hist.val_acc, "CNN": cnn_hist.val_acc},
                keys=["MLP", "CNN"],
                title="Partie II - Exactitude validation : MLP vs CNN",
                ylabel="Exactitude (validation)",
                save_path=os.path.join(OUT, "mlp_vs_cnn.png"))

    # matrice de confusion du CNN
    y_true, y_pred = collect_predictions(cnn, data.test_loader, device)
    cnn_metrics = classification_report_dict(y_true, y_pred)
    results["cnn_test_metrics"] = cnn_metrics
    plot_confusion(y_true, y_pred, data.class_names,
                   "Partie II - Matrice de confusion (CNN, test)",
                   os.path.join(OUT, "confusion_cnn.png"))

    # ---- 5. Étude architecturale ----------------------------------------- #
    print("\n===== Étude des choix architecturaux =====")
    configs = {
        "base (pad=2,max,6-16)": dict(padding=2, stride=1, pool="max", channels=(6, 16)),
        "padding=0":             dict(padding=0, stride=1, pool="max", channels=(6, 16)),
        "stride=2":              dict(padding=2, stride=2, pool="max", channels=(6, 16)),
        "avg-pool":              dict(padding=2, stride=1, pool="avg", channels=(6, 16)),
        "plus de filtres (16-32)": dict(padding=2, stride=1, pool="max", channels=(16, 32)),
        "+ conv 1x1":            dict(padding=2, stride=1, pool="max", channels=(6, 16), use_1x1=True),
    }
    arch_results = {}
    arch_curves = {}
    for name, cfg in configs.items():
        set_seed(seed)
        model = LeNet(data.in_channels, data.img_size, len(data.class_names), **cfg)
        hist, state, best_val = train_model(model, data.train_loader,
                                            data.val_loader, device,
                                            epochs=epochs, verbose=False)
        test_acc = evaluate(model, data.test_loader, crit, device)[1]
        arch_results[name] = {
            "params": count_parameters(model),
            "best_val_acc": best_val,
            "test_acc": test_acc,
            "train_time_s": round(hist.train_time, 2),
        }
        arch_curves[name] = hist.val_acc
        print(f"  {name:26s} | params {count_parameters(model):6d} "
              f"| val {best_val:.3f} | test {test_acc:.3f} "
              f"| {hist.train_time:.1f}s")
    results["architecture_study"] = arch_results
    plot_curves(arch_curves, keys=list(arch_curves),
                title="Partie II - Influence des choix architecturaux",
                ylabel="Exactitude (validation)",
                save_path=os.path.join(OUT, "architecture_study.png"))

    # ---- 6. Visualisation des représentations ---------------------------- #
    visualize.show_feature_maps(cnn, data.test_loader, device,
                                os.path.join(OUT, "feature_maps.png"))
    visualize.show_filters(cnn, os.path.join(OUT, "filters.png"))

    # ---- 7. Sauvegarde --------------------------------------------------- #
    results["device"] = describe_device(device)
    results["dataset_source"] = data.source
    with open(os.path.join(OUT, "results_part2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[résultats] -> {os.path.join(OUT, 'results_part2.json')}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--subset", type=int, default=8000)
    ap.add_argument("--dataset", choices=["fashion", "mnist"], default="fashion")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(epochs=args.epochs, subset=args.subset, seed=args.seed, dataset=args.dataset)
