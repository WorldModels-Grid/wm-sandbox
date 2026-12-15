"""Contrats qu'un cas d'usage doit respecter."""
from abc import ABC, abstractmethod

import numpy as np
from torch import nn


class Simulator(ABC):
    """Monde simulé. step() est une fonction pure : rejouer (s, a, eps) redonne le même résultat."""

    state_names: tuple[str, ...]

    @abstractmethod
    def sample_state(self, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def sample_action(self, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def sample_disturbance(self, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def step(self, s: np.ndarray, a: np.ndarray, eps: np.ndarray) -> np.ndarray: ...

    def factor_bounds(self) -> dict[str, tuple[float, float]]:
        """Return quantitative sampling bounds when a use case exposes them."""
        raise NotImplementedError("this simulator does not expose Sobol factor bounds")


class Encoder(nn.Module):
    """observation -> z. Attributs requis : dim (taille de z) et trainable."""

    dim: int
    trainable: bool
