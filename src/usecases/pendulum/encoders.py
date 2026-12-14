import torch

from core.interfaces import Encoder
from core.predictor import mlp


class IdentityEncoder(Encoder):
    trainable = False
    dim = 2

    def forward(self, s):
        return s


class MLPEncoder(Encoder):
    trainable = True

    def __init__(self, latent_dim=4):
        super().__init__()
        self.dim = latent_dim
        self.net = mlp(2, latent_dim, width=64)
        self.register_buffer("scale", torch.tensor([0.87, 0.58]))  # écarts-types approximatifs de l'état

    def forward(self, s):
        return self.net(s / self.scale)


def make_encoder(name, latent_dim):
    return {"identity": lambda: IdentityEncoder(), "mlp": lambda: MLPEncoder(latent_dim)}[name]()
