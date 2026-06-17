"""
Partie I - Script principal exécutable.

Enchaîne TOUTES les consignes de la partie I :
    1. Rappel des concepts fondamentaux (affichage).
    2. Préparation des données (data.py).
    3. Construction des deux MLP (Sequential + classe).
    4. Inspection des paramètres (named_parameters / state_dict).
    5. Comparaison de 3 stratégies d'initialisation.
    6. Sauvegarde + rechargement du meilleur modèle.
    7. Vérification de la cohérence device (CPU/GPU).
    8. Évaluation finale (accuracy, precision, recall, F1, matrice de confusion).

Exécution :  python src/part1_mlp/run_part1.py
"""
from __future__ import annotations

import json
import os
import sys

# --- bootstrap des imports (permet l'exécution directe du fichier) ----------
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "outputs", "part1")

import torch

from common.metrics import (classification_report_dict, collect_predictions,
                            plot_confusion)
from common.utils import (count_parameters, describe_device, ensure_dir,
                          plot_curves, set_seed, try_gpu)
from part1_mlp.data import load_tabular
from part1_mlp.models import (MLPModule, apply_init, build_mlp_sequential,
                             inspect_parameters)
from part1_mlp.train import evaluate, train_model

THEORY = """
================= PARTIE I - CONCEPTS FONDAMENTAUX =================
- nn.Module : brique de base. Encapsule une transformation entrée->sortie
  via forward(), et enregistre automatiquement ses paramètres apprenables.
- Paramètre : variable apprenable (poids W, biais b des couches Linear).
- Gradient  : dérivée de la perte par rapport à un paramètre ; rempli par
  loss.backward(), consommé par optimizer.step().
- state_dict: dictionnaire {nom_paramètre -> tenseur}. Format standard de
  sauvegarde (on sauvegarde les POIDS, pas l'objet Python).
- device    : emplacement d'exécution (CPU/GPU). Données et modèle doivent
  résider sur le MÊME device.
- Propagation avant : calcul de la sortie y = f_theta(x).
- Rétropropagation  : calcul des gradients de la perte par la règle de chaîne.
===================================================================
"""


def main(epochs: int = 60, seed: int = 42):
    ensure_dir(OUT)
    set_seed(seed)
    device = try_gpu()
    print(THEORY)
    print(f"[device] exécution sur : {describe_device(device)}\n")

    # ---- 2. Données ------------------------------------------------------- #
    data = load_tabular(batch_size=32, seed=seed)
    print(f"[data] {data.n_features} variables, classes = {data.class_names}")
    print(f"[data] tailles train/val/test : "
          f"{len(data.y_train)}/{len(data.y_val)}/{len(data.y_test)}\n")

    results = {}

    # ---- 3-4. Deux versions du MLP + inspection des paramètres ------------ #
    seq_model = build_mlp_sequential(data.n_features, data.n_classes)
    cls_model = MLPModule(data.n_features, data.n_classes)
    print("[modèle Sequential]\n", seq_model, sep="")
    print(f"  nb paramètres = {count_parameters(seq_model)}")
    print("\n[modèle classe personnalisée]\n", cls_model, sep="")
    print(f"  nb paramètres = {count_parameters(cls_model)}\n")

    print(inspect_parameters(cls_model))
    # state_dict : aperçu des clés et formes
    print("\nAperçu state_dict() (clé -> forme) :")
    for k, v in cls_model.state_dict().items():
        print(f"  {k:30s} {tuple(v.shape)}")
    print()

    # ---- 5. Trois stratégies d'initialisation ----------------------------- #
    print("===== Comparaison des stratégies d'initialisation =====")
    init_histories = {}
    best_overall = {"acc": -1.0, "strategy": None, "state": None}
    for strategy in ["gaussienne", "constante", "xavier"]:
        set_seed(seed)  # même point de départ pour comparer équitablement
        model = MLPModule(data.n_features, data.n_classes)
        apply_init(model, strategy)
        print(f"\n--- init = {strategy} ---")
        history, best_state, best_val = train_model(
            model, data.train_loader, data.val_loader, device,
            epochs=epochs, verbose=True)
        init_histories[strategy] = history.__dict__
        results.setdefault("init_comparison", {})[strategy] = {
            "best_val_acc": best_val,
            "final_train_acc": history.train_acc[-1],
            "final_val_acc": history.val_acc[-1],
        }
        if best_val > best_overall["acc"]:
            best_overall = {"acc": best_val, "strategy": strategy,
                            "state": best_state}

    # courbes comparées (val accuracy et train loss par stratégie)
    plot_curves(
        {s: init_histories[s]["val_acc"] for s in init_histories},
        keys=list(init_histories),
        title="Partie I - Exactitude de validation selon l'initialisation",
        ylabel="Exactitude (validation)",
        save_path=os.path.join(OUT, "init_val_accuracy.png"))
    plot_curves(
        {s: init_histories[s]["train_loss"] for s in init_histories},
        keys=list(init_histories),
        title="Partie I - Perte d'apprentissage selon l'initialisation",
        ylabel="Perte (apprentissage)",
        save_path=os.path.join(OUT, "init_train_loss.png"))

    print(f"\n[sélection] meilleure init = {best_overall['strategy']} "
          f"(acc val = {best_overall['acc']:.3f})")

    # ---- 6. Sauvegarde + rechargement du meilleur modèle ------------------ #
    ckpt_path = os.path.join(OUT, "best_mlp.params")
    torch.save(best_overall["state"], ckpt_path)        # on sauvegarde le state_dict
    print(f"[save] state_dict sauvegardé -> {ckpt_path}")

    # recréer l'architecture AVANT de charger les poids (cf. fiche MLP 7.4)
    reloaded = MLPModule(data.n_features, data.n_classes)
    reloaded.load_state_dict(torch.load(ckpt_path))
    reloaded.eval()
    reloaded.to(device)
    print("[load] modèle rechargé et passé en mode eval()")

    # ---- 7. Vérification de la cohérence device --------------------------- #
    sample = data.X_test[:4].to(device)
    out = reloaded(sample)
    print(f"[device-check] entrée sur {sample.device}, sortie sur {out.device} "
          f"-> cohérence {'OK' if sample.device == out.device else 'ERREUR'}\n")

    # ---- 8. Évaluation finale sur le test --------------------------------- #
    import torch.nn as nn
    test_loss, test_acc = evaluate(reloaded, data.test_loader,
                                   nn.CrossEntropyLoss(), device)
    y_true, y_pred = collect_predictions(reloaded, data.test_loader, device)
    metrics = classification_report_dict(y_true, y_pred, average="macro")
    metrics["test_loss"] = test_loss
    print("===== Évaluation finale (jeu de test) =====")
    for k, v in metrics.items():
        print(f"  {k:10s} : {v:.4f}")

    plot_confusion(y_true, y_pred, data.class_names,
                   title="Partie I - Matrice de confusion (test)",
                   save_path=os.path.join(OUT, "confusion_matrix.png"))

    results["test_metrics"] = metrics
    results["best_init"] = best_overall["strategy"]
    results["device"] = describe_device(device)
    with open(os.path.join(OUT, "results_part1.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[résultats] -> {os.path.join(OUT, 'results_part1.json')}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(epochs=args.epochs, seed=args.seed)
