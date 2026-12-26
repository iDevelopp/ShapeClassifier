"""Mesures de la théorie de l'information utilisées par le classifieur."""

import numpy as np

EPSILON = 1e-16  # évite log(0)


# Inspiré du code de Lucie Quarta
def Calculer_Entropie_Croisee(P1: np.ndarray, P2: np.ndarray) -> float:
    """Retourne H(P2, P1) = -somme(P2 * log2(P1)).

    Attention à l'ordre : le logarithme porte sur le premier argument.
    """
    X = P1.flatten()
    Y = P2.flatten()
    return float(-np.sum(Y * np.log2(np.where(X == 0, EPSILON, X))))


def divergence_kl_pixel(a, b):
    """Divergence de Kullback-Leibler entre deux lois de Bernoulli."""
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
