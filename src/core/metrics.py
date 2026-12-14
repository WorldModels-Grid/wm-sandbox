"""Scores contrefactuels. Tableaux (parents, perturbations, coordonnées)."""
import numpy as np


def relative_risk(pred, truth):
    """Erreur quadratique / variance de truth sur eps, à état et action fixés (par coordonnée).

    Le dénominateur est le risque du meilleur prédicteur qui n'a pas vu le résultat factuel.
    < 1 : avoir observé le résultat apporte quelque chose.
    """
    err = ((pred - truth) ** 2).mean(axis=(0, 1))
    var = truth.var(axis=1).mean(axis=0)
    return err / var
