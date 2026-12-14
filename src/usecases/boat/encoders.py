import torch

from core.interfaces import Encoder
from core.predictor import mlp


class IdentityEncoder(Encoder):
    trainable = False
    dim = 4

    def forward(self, s):
        return s


class MLPEncoder(Encoder):
    trainable = True

    def __init__(self, latent_dim, mean, std):
        super().__init__()
        self.dim = latent_dim
        self.net = mlp(4, latent_dim, width=64)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, s):
        return self.net((s - self.mean) / self.std)


def make_encoder(name, latent_dim, states):
    """states (n, 4) : états factuels d'entraînement, pour la standardisation."""
    if name == "identity":
        return IdentityEncoder()
    if name == "mlp":
        return MLPEncoder(latent_dim, states.mean(0), states.std(0))
    raise ValueError(f"encodeur inconnu : {name}")
