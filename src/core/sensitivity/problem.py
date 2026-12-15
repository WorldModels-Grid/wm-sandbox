"""Named Sobol problems independent of any estimator implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np


OutputFunction = Callable[[np.ndarray], Mapping[str, np.ndarray]]


@dataclass(frozen=True)
class SobolProblem:
    """Independent uniform factors and named vector-valued responses."""

    factors: dict[str, tuple[float, float]]
    outputs: OutputFunction

    def __post_init__(self):
        normalized = {}
        for name, bounds in self.factors.items():
            if len(bounds) != 2 or float(bounds[1]) <= float(bounds[0]):
                raise ValueError(f"invalid bounds for factor {name!r}")
            normalized[str(name)] = (float(bounds[0]), float(bounds[1]))
        if not normalized:
            raise ValueError("at least one Sobol factor is required")
        object.__setattr__(self, "factors", normalized)

    @property
    def factor_names(self) -> tuple[str, ...]:
        return tuple(self.factors)

    @property
    def bounds(self) -> np.ndarray:
        return np.asarray([self.factors[name] for name in self.factor_names])

    def evaluate(self, points: np.ndarray) -> dict[str, np.ndarray]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != len(self.factors):
            raise ValueError(
                f"points must have shape (n, {len(self.factors)}), got {points.shape}"
            )
        raw = self.outputs(points)
        if not isinstance(raw, Mapping) or not raw:
            raise TypeError("Sobol outputs must be a non-empty mapping")
        result = {}
        for name, values in raw.items():
            values = np.asarray(values, dtype=np.float64)
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2 or values.shape[0] != len(points):
                raise ValueError(
                    f"output {name!r} must have shape (n, k), got {values.shape}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"output {name!r} contains non-finite values")
            result[str(name)] = values
        return result
