"""
Partie II - Implémentations « à la main » des opérations convolutionnelles.

Conformément aux consignes :
    - corrélation croisée 2D (la « convolution » des CNN au sens PyTorch) ;
    - max-pooling et average-pooling ;
    - calculs manuels de tailles de sortie (convolution et pooling) ;
    - comparaison numérique avec les couches PyTorch correspondantes.

Rappel théorique (corrélation croisée 2D, un seul canal) :
    Y[i, j] = somme_{a, b} X[i+a, j+b] * K[a, b]
La convolution mathématique retourne le noyau ; en deep learning on utilise la
corrélation croisée, car le noyau étant appris, le retournement est sans effet.
"""
from __future__ import annotations

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# 1. Corrélation croisée 2D (un canal)
# --------------------------------------------------------------------------- #
def corr2d(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Corrélation croisée 2D mono-canal, sans padding ni stride (stride=1)."""
    h, w = K.shape
    out_h = X.shape[0] - h + 1
    out_w = X.shape[1] - w + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y


def corr2d_multi_in(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Corrélation croisée multi-canaux d'entrée : X (Cin,H,W), K (Cin,kh,kw)."""
    return sum(corr2d(x, k) for x, k in zip(X, K))


def corr2d_multi_in_out(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Multi-canaux entrée ET sortie : K (Cout, Cin, kh, kw) -> Y (Cout, H', W')."""
    return torch.stack([corr2d_multi_in(X, k) for k in K], dim=0)


# --------------------------------------------------------------------------- #
# 2. Pooling « à la main »
# --------------------------------------------------------------------------- #
def pool2d(X: torch.Tensor, pool_size, mode: str = "max") -> torch.Tensor:
    """Max-pooling ou average-pooling 2D mono-canal (stride = pool_size implicite=1)."""
    ph, pw = pool_size
    out_h = X.shape[0] - ph + 1
    out_w = X.shape[1] - pw + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = X[i:i + ph, j:j + pw]
            Y[i, j] = window.max() if mode == "max" else window.mean()
    return Y


# --------------------------------------------------------------------------- #
# 3. Calculs manuels de tailles de sortie
# --------------------------------------------------------------------------- #
def conv_output_size(in_size: int, kernel: int, padding: int = 0,
                     stride: int = 1, dilation: int = 1) -> int:
    """
    Taille de sortie d'une dimension après convolution :
        out = floor((in + 2*pad - dilation*(kernel-1) - 1) / stride) + 1
    """
    return (in_size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def pool_output_size(in_size: int, kernel: int, padding: int = 0,
                     stride: int | None = None) -> int:
    """Taille de sortie après pooling (stride par défaut = kernel)."""
    if stride is None:
        stride = kernel
    return (in_size + 2 * padding - kernel) // stride + 1


# --------------------------------------------------------------------------- #
# 4. Démonstration / vérification vs PyTorch
# --------------------------------------------------------------------------- #
def demo(verbose: bool = True) -> dict:
    """
    Exécute des exemples canoniques et vérifie l'égalité avec PyTorch.
    Renvoie un dictionnaire de résultats utilisable par le rapport.
    """
    report = {}

    # --- corrélation croisée : exemple du manuel (Dive into Deep Learning) ---
    X = torch.tensor([[0., 1., 2.],
                      [3., 4., 5.],
                      [6., 7., 8.]])
    K = torch.tensor([[0., 1.],
                      [2., 3.]])
    Y_manual = corr2d(X, K)               # attendu : [[19,25],[37,43]]
    # équivalent PyTorch
    conv = nn.Conv2d(1, 1, kernel_size=2, bias=False)
    with torch.no_grad():
        conv.weight.copy_(K.view(1, 1, 2, 2))
    Y_torch = conv(X.view(1, 1, 3, 3)).squeeze()
    report["corr2d_manual"] = Y_manual.tolist()
    report["corr2d_torch"] = Y_torch.tolist()
    report["corr2d_match"] = torch.allclose(Y_manual, Y_torch, atol=1e-5)

    # --- pooling : max et moyenne ---
    Xp = torch.tensor([[0., 1., 2.],
                       [3., 4., 5.],
                       [6., 7., 8.]])
    maxp_manual = pool2d(Xp, (2, 2), "max")        # [[4,5],[7,8]]
    avgp_manual = pool2d(Xp, (2, 2), "avg")        # [[2,3],[5,6]]
    maxp_torch = nn.functional.max_pool2d(Xp.view(1, 1, 3, 3), 2, stride=1).squeeze()
    avgp_torch = nn.functional.avg_pool2d(Xp.view(1, 1, 3, 3), 2, stride=1).squeeze()
    report["maxpool_manual"] = maxp_manual.tolist()
    report["maxpool_match"] = torch.allclose(maxp_manual, maxp_torch, atol=1e-5)
    report["avgpool_manual"] = avgp_manual.tolist()
    report["avgpool_match"] = torch.allclose(avgp_manual, avgp_torch, atol=1e-5)

    # --- multi-canaux entrée/sortie vs Conv2d ---
    Xm = torch.arange(18.).reshape(2, 3, 3)         # Cin=2
    Km = torch.arange(16.).reshape(2, 2, 2, 2)      # Cout=2, Cin=2
    Ym_manual = corr2d_multi_in_out(Xm, Km)
    conv2 = nn.Conv2d(2, 2, kernel_size=2, bias=False)
    with torch.no_grad():
        conv2.weight.copy_(Km)
    Ym_torch = conv2(Xm.unsqueeze(0)).squeeze(0)
    report["multi_channel_match"] = torch.allclose(Ym_manual, Ym_torch, atol=1e-5)

    # --- calculs de tailles : exemples chiffrés (entrée 28x28, MNIST) ---
    examples = []
    for (k, p, s) in [(5, 0, 1), (5, 2, 1), (3, 1, 1), (3, 0, 2)]:
        out = conv_output_size(28, k, p, s)
        examples.append({"in": 28, "kernel": k, "padding": p, "stride": s,
                         "conv_out": out})
    report["conv_size_examples"] = examples
    report["pool_size_examples"] = [
        {"in": 28, "kernel": 2, "stride": 2, "pool_out": pool_output_size(28, 2, 0, 2)},
        {"in": 24, "kernel": 2, "stride": 2, "pool_out": pool_output_size(24, 2, 0, 2)},
    ]

    if verbose:
        print("===== Vérification des opérations manuelles vs PyTorch =====")
        print("corr2d  -> manuel:", Y_manual.tolist(),
              "| match PyTorch:", report["corr2d_match"])
        print("maxpool -> manuel:", maxp_manual.tolist(),
              "| match PyTorch:", report["maxpool_match"])
        print("avgpool -> manuel:", avgp_manual.tolist(),
              "| match PyTorch:", report["avgpool_match"])
        print("multi-canaux -> match PyTorch:", report["multi_channel_match"])
        print("\nCalculs de tailles (entrée 28) :")
        for e in examples:
            print(f"  conv k={e['kernel']} p={e['padding']} s={e['stride']} "
                  f"-> sortie {e['conv_out']}x{e['conv_out']}")
        for e in report["pool_size_examples"]:
            print(f"  pool k={e['kernel']} s={e['stride']} "
                  f"(in={e['in']}) -> {e['pool_out']}x{e['pool_out']}")
    return report


if __name__ == "__main__":
    demo(verbose=True)
