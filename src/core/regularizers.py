"""Régularisations contre l'effondrement de la représentation. Entrée : z (batch, dim)."""
import torch


def sigreg(z, n_projections=64):
    """Écart (Epps-Pulley) entre des projections 1D aléatoires de z et N(0, 1)."""
    directions = torch.randn(z.shape[1], n_projections, device=z.device)
    directions = directions / directions.norm(dim=0, keepdim=True)
    t = torch.linspace(-5, 5, 17, device=z.device)
    target = torch.exp(-0.5 * t**2)
    xt = (z @ directions)[..., None] * t
    err = (torch.cos(xt).mean(0) - target) ** 2 + torch.sin(xt).mean(0) ** 2
    return (torch.trapezoid(err * target, t) * z.shape[0]).mean()


def vicreg(z):
    """Variance minimale par dimension + décorrélation."""
    z = z - z.mean(0)
    variance = torch.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
    cov = z.T @ z / (len(z) - 1)
    covariance = (cov - torch.diag(torch.diag(cov))).pow(2).sum() / z.shape[1]
    return variance + 0.04 * covariance


def none(z):
    return z.new_zeros(())


REGULARIZERS = {"sigreg": sigreg, "vicreg": vicreg, "none": none}
