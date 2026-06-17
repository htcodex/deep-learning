"""
Partie I - Définition des modèles MLP et des stratégies d'initialisation.

On fournit DEUX implémentations équivalentes du même réseau, conformément à la
consigne (« implémenter deux versions d'un MLP ») :

    1. MLPSequential : construction déclarative avec nn.Sequential.
    2. MLPModule     : classe personnalisée héritant de nn.Module, avec une
                       méthode forward() explicite — plus flexible (branchements,
                       partage de poids, opérations sur mesure).

Trois stratégies d'initialisation sont fournies (gaussienne, constante, Xavier),
exactement comme décrit dans la fiche de synthèse MLP (section 6).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


# --------------------------------------------------------------------------- #
# 1. Version nn.Sequential
# --------------------------------------------------------------------------- #
def build_mlp_sequential(n_features: int, n_classes: int,
                         hidden=(64, 32), p_dropout: float = 0.2) -> nn.Sequential:
    """MLP construit de façon déclarative. Couches Linear -> ReLU -> Dropout."""
    layers = []
    in_dim = n_features
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(p_dropout)]
        in_dim = h
    layers += [nn.Linear(in_dim, n_classes)]   # couche de sortie (logits)
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- #
# 2. Version classe personnalisée
# --------------------------------------------------------------------------- #
class MLPModule(nn.Module):
    """
    Même architecture que `build_mlp_sequential`, mais écrite comme une classe.

    Avantages d'une classe personnalisée :
        - contrôle total du flux dans forward() ;
        - possibilité d'ajouter des branchements, de la mémoire, des sorties
          intermédiaires, du partage de paramètres, etc.
    """

    def __init__(self, n_features: int, n_classes: int,
                 hidden=(64, 32), p_dropout: float = 0.2):
        super().__init__()                      # NE JAMAIS oublier (cf. erreurs fréquentes)
        self.hidden_layers = nn.ModuleList()    # ModuleList -> bien enregistré par autograd
        in_dim = n_features
        for h in hidden:
            self.hidden_layers.append(nn.Linear(in_dim, h))
            in_dim = h
        self.dropout = nn.Dropout(p_dropout)
        self.out = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.hidden_layers:
            x = F.relu(layer(x))                # non-linéarité explicite
            x = self.dropout(x)
        return self.out(x)                      # logits (pas de softmax : CrossEntropyLoss s'en charge)


# --------------------------------------------------------------------------- #
# 3. Stratégies d'initialisation (fiche MLP, section 6)
# --------------------------------------------------------------------------- #
def init_normal(module: nn.Module, std: float = 0.01):
    """Initialisation gaussienne : poids ~ N(0, std), biais nuls."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        nn.init.zeros_(module.bias)


def init_constant(module: nn.Module, val: float = 1.0):
    """Initialisation constante : pédagogique mais mauvaise (problème de symétrie)."""
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, val)
        nn.init.zeros_(module.bias)


def init_xavier(module: nn.Module):
    """Initialisation de Xavier (Glorot) : stabilise la variance des signaux."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


INIT_STRATEGIES = {
    "gaussienne": init_normal,
    "constante": init_constant,
    "xavier": init_xavier,
}


def apply_init(model: nn.Module, strategy: str) -> nn.Module:
    """Applique récursivement une stratégie d'initialisation à tout le modèle."""
    if strategy not in INIT_STRATEGIES:
        raise ValueError(f"Stratégie inconnue : {strategy}. "
                         f"Choix : {list(INIT_STRATEGIES)}")
    model.apply(INIT_STRATEGIES[strategy])
    return model


def inspect_parameters(model: nn.Module) -> str:
    """
    Inspecte les paramètres via named_parameters() (consigne 4 de la partie I).
    Renvoie un texte récapitulatif (nom, forme, nombre d'éléments).
    """
    lines = ["Inspection des paramètres (named_parameters) :"]
    total = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        lines.append(f"  - {name:30s} forme={tuple(param.shape)!s:14s} "
                     f"nb={n:6d} requires_grad={param.requires_grad}")
    lines.append(f"  => total paramètres entraînables : {total}")
    return "\n".join(lines)
