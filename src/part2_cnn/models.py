"""
Partie II - Modèles pour la classification d'images.

On définit :
    - MLPImage  : un MLP « naïf » qui aplatit l'image (baseline à battre) ;
    - LeNet     : un CNN inspiré de LeNet-5, PARAMÉTRABLE pour pouvoir étudier
                  expérimentalement l'effet de :
                    * padding,
                    * stride,
                    * type de pooling (max / avg),
                    * nombre de filtres,
                    * présence ou non d'une convolution 1x1.

La paramétrisation permet de lancer une même classe avec différents réglages et
de comparer proprement les résultats (consigne « étudier expérimentalement
l'influence de plusieurs choix architecturaux »).
"""
from __future__ import annotations

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Baseline : MLP sur image aplatie
# --------------------------------------------------------------------------- #
class MLPImage(nn.Module):
    """MLP de référence : ignore la structure spatiale (aplatissement direct)."""

    def __init__(self, in_channels=1, img_size=28, n_classes=10, hidden=256):
        super().__init__()
        in_dim = in_channels * img_size * img_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- #
# CNN inspiré de LeNet, paramétrable
# --------------------------------------------------------------------------- #
class LeNet(nn.Module):
    """
    CNN configurable.

    Paramètres d'étude :
        padding      : padding des convolutions (0, 1, 2, ...) ;
        stride       : stride des convolutions (1 ou 2) ;
        pool         : "max" ou "avg" ;
        channels     : (c1, c2) nombre de filtres des deux blocs conv ;
        use_1x1      : ajoute une convolution 1x1 (réduction/mélange de canaux).
    """

    def __init__(self, in_channels=1, img_size=28, n_classes=10,
                 channels=(6, 16), padding=2, stride=1, pool="max",
                 use_1x1=False):
        super().__init__()
        c1, c2 = channels
        Pool = nn.MaxPool2d if pool == "max" else nn.AvgPool2d

        layers = [
            nn.Conv2d(in_channels, c1, kernel_size=5, padding=padding, stride=stride),
            nn.ReLU(),
            Pool(kernel_size=2, stride=2),
            nn.Conv2d(c1, c2, kernel_size=5, padding=padding, stride=stride),
            nn.ReLU(),
        ]
        if use_1x1:
            # convolution 1x1 : recombine les canaux sans changer la taille spatiale
            layers += [nn.Conv2d(c2, c2, kernel_size=1), nn.ReLU()]
        layers += [Pool(kernel_size=2, stride=2)]
        self.features = nn.Sequential(*layers)

        # taille de la carte de features calculée dynamiquement (robuste aux réglages)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_size, img_size)
            n_flat = self.features(dummy).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    @torch.no_grad()
    def feature_maps(self, x):
        """Renvoie la sortie de la première couche conv (pour visualisation)."""
        first_conv = self.features[0]
        return torch.relu(first_conv(x))
