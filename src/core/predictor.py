import torch
from torch import nn


def mlp(n_in, n_out, width=128, depth=3):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


class Predictor(nn.Module):
    """mu(z, a) = z + scale * f(z, a) : le réseau apprend le déplacement."""

    def __init__(self, dim, action_dim=1):
        super().__init__()
        self.action_dim = action_dim
        self.net = mlp(dim + action_dim, dim)
        self.register_buffer("scale", torch.ones(()))

    def delta(self, z, a):
        if a.ndim == z.ndim - 1:
            a = a.unsqueeze(-1)
        if a.ndim != z.ndim or a.shape[:-1] != z.shape[:-1]:
            raise ValueError(f"action shape {tuple(a.shape)} incompatible with latent shape {tuple(z.shape)}")
        if a.shape[-1] != self.action_dim:
            raise ValueError(f"expected {self.action_dim} action features, got {a.shape[-1]}")
        return self.net(torch.cat([z, a], -1))

    def forward(self, z, a):
        return z + self.scale * self.delta(z, a)
