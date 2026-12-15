"""Vectorized Jansen estimators with replicated-design confidence intervals."""
from __future__ import annotations

from typing import Any

import numpy as np

from .design import SobolDesign
from .problem import SobolProblem


def estimate_problem(problem: SobolProblem, design: SobolDesign) -> dict[str, Any]:
    """Evaluate a named problem on all replicated Saltelli designs.

    The returned indices contain both per-coordinate estimates and generalized
    indices. Generalized indices use the sum of coordinate variances and are
    invariant to orthogonal rotations of a vector output.
    """
    if design.n_factors != len(problem.factors):
        raise ValueError("design and problem have different numbers of factors")
    if not np.allclose(design.bounds, problem.bounds):
        raise ValueError("design and problem have different factor bounds")

    by_output = {}
    for replicate in range(design.replicates):
        sample = design.sample(replicate)
        values = problem.evaluate(sample.points())
        split = _split_outputs(values, design.n, design.n_factors)
        for name, pieces in split.items():
            by_output.setdefault(name, []).append(_estimate_replicate(pieces))

    return {
        "factors": {
            name: [float(low), float(high)]
            for name, (low, high) in problem.factors.items()
        },
        "n": design.n,
        "replicates": design.replicates,
        "seed": design.seed,
        "outputs": {
            name: _aggregate(replicates, design.n_factors)
            for name, replicates in by_output.items()
        },
    }


def _split_outputs(values, n, n_factors):
    result = {}
    block = (n_factors + 2) * n
    for name, array in values.items():
        if len(array) != block:
            raise ValueError(
                f"output {name!r} has {len(array)} rows; expected {block}"
            )
        result[name] = {
            "a": array[:n],
            "b": array[n : 2 * n],
            "e": array[2 * n :].reshape(n_factors, n, -1),
        }
    return result


def _estimate_replicate(parts):
    a, b, e = parts["a"], parts["b"], parts["e"]
    variance = np.var(np.concatenate((a, b), axis=0), axis=0, ddof=1)
    safe = np.where(variance > 1e-30, variance, np.nan)
    first = 1.0 - np.mean((b[None, :, :] - e) ** 2, axis=1) / (2.0 * safe)
    total = np.mean((a[None, :, :] - e) ** 2, axis=1) / (2.0 * safe)
    generalized_variance = float(np.sum(variance))
    if generalized_variance > 1e-30:
        generalized_first = 1.0 - np.mean(
            np.sum((b[None, :, :] - e) ** 2, axis=2), axis=1
        ) / (2.0 * generalized_variance)
        generalized_total = np.mean(
            np.sum((a[None, :, :] - e) ** 2, axis=2), axis=1
        ) / (2.0 * generalized_variance)
    else:
        generalized_first = np.full(e.shape[0], np.nan)
        generalized_total = np.full(e.shape[0], np.nan)
    return {
        "mean": np.mean(np.concatenate((a, b), axis=0), axis=0),
        "variance": variance,
        "first_order": first.T,
        "total_order": total.T,
        "generalized": {
            "first_order": generalized_first,
            "total_order": generalized_total,
        },
    }


def _aggregate(replicates, n_factors):
    keys = ("mean", "variance", "first_order", "total_order")
    first = replicates[0]
    result = {key: _mean_ci([item[key] for item in replicates]) for key in keys}
    result["generalized"] = {
        key: _mean_ci([item["generalized"][key] for item in replicates])
        for key in ("first_order", "total_order")
    }
    result["replicate_indices"] = {
        "first_order": [item["first_order"].tolist() for item in replicates],
        "total_order": [item["total_order"].tolist() for item in replicates],
        "generalized": {
            key: [item["generalized"][key].tolist() for item in replicates]
            for key in ("first_order", "total_order")
        },
    }
    result["dimension"] = int(first["mean"].size)
    return _jsonable(result)


def _mean_ci(arrays):
    values = np.stack(arrays, axis=0)
    mean = np.mean(values, axis=0)
    if len(values) > 1:
        half = 1.96 * np.std(values, axis=0, ddof=1) / np.sqrt(len(values))
    else:
        half = np.zeros_like(mean)
    return {
        "mean": _jsonable(mean),
        "ci95": {
            "low": _jsonable(mean - half),
            "high": _jsonable(mean + half),
        },
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value
