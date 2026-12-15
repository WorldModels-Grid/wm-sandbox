"""Deterministic scrambled Sobol/Saltelli designs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.quasirandom import SobolEngine


@dataclass(frozen=True)
class SobolSample:
    """One replicated Saltelli design in physical factor coordinates."""

    a: np.ndarray
    b: np.ndarray
    e: np.ndarray

    @property
    def n(self) -> int:
        return int(self.a.shape[0])

    @property
    def n_factors(self) -> int:
        return int(self.a.shape[1])

    def points(self) -> np.ndarray:
        """Return A, B, and all pick-freeze E_i points in evaluation order."""
        return np.concatenate((self.a, self.b, self.e.reshape(-1, self.n_factors)))


@dataclass(frozen=True)
class SobolDesign:
    """A fixed collection of independently scrambled Saltelli designs."""

    bounds: np.ndarray
    n: int
    replicates: int
    seed: int

    def __post_init__(self):
        bounds = np.asarray(self.bounds, dtype=np.float64)
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError("bounds must have shape (n_factors, 2)")
        if np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("each Sobol interval must be increasing")
        if self.n < 2 or self.n & (self.n - 1):
            raise ValueError("n must be a power of two and at least two")
        if self.replicates < 1:
            raise ValueError("replicates must be positive")
        object.__setattr__(self, "bounds", bounds)

    @property
    def n_factors(self) -> int:
        return int(self.bounds.shape[0])

    def sample(self, replicate: int) -> SobolSample:
        if not 0 <= replicate < self.replicates:
            raise IndexError(replicate)
        engine = SobolEngine(
            dimension=2 * self.n_factors,
            scramble=True,
            seed=int(self.seed + replicate),
        )
        unit = engine.draw(self.n).cpu().numpy().astype(np.float64)
        a_unit = unit[:, : self.n_factors]
        b_unit = unit[:, self.n_factors :]
        a = self._scale(a_unit)
        b = self._scale(b_unit)
        e = np.broadcast_to(a[None, :, :], (self.n_factors, self.n, self.n_factors)).copy()
        for factor in range(self.n_factors):
            e[factor, :, factor] = b[:, factor]
        return SobolSample(a=a, b=b, e=e)

    def _scale(self, unit):
        return self.bounds[:, 0] + unit * (self.bounds[:, 1] - self.bounds[:, 0])
