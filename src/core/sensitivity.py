"""Incremental descriptive and Sobol statistics for simulator studies."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import time

import numpy as np
from iterative_stats.iterative_mean import IterativeMean
from iterative_stats.iterative_variance import IterativeVariance
from iterative_stats.sensitivity.sensitivity_jansen import IterativeSensitivityJansen


def run_sobol_study(
    factors: Mapping[str, tuple[float, float]],
    evaluate: Callable[[dict[str, float], int], np.ndarray],
    state_names,
    *,
    n_batches: int,
    batch_size: int,
    seed: int,
    log=print,
    observer=None,
    checkpoint: Callable[[dict, dict], None] | None = None,
) -> dict:
    """Run a batched pick-freeze study and emit cumulative statistics.

    ``evaluate`` receives one parameter point and a deterministic sample seed.
    It must return one scalar per state coordinate. For each Sobol sample, the
    same seed is used for A, B, and every pick-freeze point, preserving common
    random numbers across the sensitivity estimate.
    """
    if n_batches < 1 or batch_size < 2:
        raise ValueError("n_batches must be positive and batch_size must be at least 2")
    factor_names = tuple(factors)
    if not factor_names:
        raise ValueError("at least one quantitative Sobol factor is required")
    bounds = np.asarray([factors[name] for name in factor_names], dtype=np.float64)
    if bounds.shape != (len(factor_names), 2) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Sobol factors must have increasing (low, high) bounds")
    names = tuple(state_names)
    dimension = len(names)
    rng = np.random.default_rng(seed)
    cumulative_mean = IterativeMean(dim=dimension)
    cumulative_variance = IterativeVariance(dim=dimension)
    cumulative_sobol = IterativeSensitivityJansen(
        nb_parms=len(factor_names), dim=dimension
    )
    batches = []
    started = time.monotonic()

    for batch_index in range(n_batches):
        batch_mean = IterativeMean(dim=dimension)
        batch_variance = IterativeVariance(dim=dimension)
        batch_sobol = IterativeSensitivityJansen(
            nb_parms=len(factor_names), dim=dimension
        )
        first_sample = batch_index * batch_size
        for sample_offset in range(batch_size):
            sample_index = first_sample + sample_offset
            sample_a = _scale(rng.random(len(factor_names)), bounds)
            sample_b = _scale(rng.random(len(factor_names)), bounds)
            points = [sample_a, sample_b]
            points.extend(
                _pick_freeze(sample_a, sample_b, factor_index)
                for factor_index in range(len(factor_names))
            )
            outputs = np.stack(
                [
                    _output(evaluate(dict(zip(factor_names, point)), seed + sample_index), dimension)
                    for point in points
                ]
            )
            batch_sobol.increment(outputs)
            cumulative_sobol.increment(outputs)
            batch_mean.increment(outputs[0])
            batch_variance.increment(outputs[0])
            cumulative_mean.increment(outputs[0])
            cumulative_variance.increment(outputs[0])

        record = {
            "batch": batch_index + 1,
            "n_batches": n_batches,
            "batch_samples": batch_size,
            "total_samples": (batch_index + 1) * batch_size,
            "statistics": {
                "batch": _descriptive(batch_mean, batch_variance),
                "cumulative": _descriptive(cumulative_mean, cumulative_variance),
            },
            "sobol": {
                "batch": _sobol_values(batch_sobol),
                "cumulative": _sobol_values(cumulative_sobol),
            },
        }
        elapsed = time.monotonic() - started
        record["elapsed_seconds"] = elapsed
        record["eta_seconds"] = elapsed / (batch_index + 1) * (n_batches - batch_index - 1)
        batches.append(record)
        cumulative = record["statistics"]["cumulative"]
        sobol = record["sobol"]["cumulative"]
        log(
            f"[sobol batch {record['batch']}/{n_batches}] "
            f"samples={record['total_samples']} "
            f"mean={_format_values(cumulative['mean'])} "
            f"variance={_format_values(cumulative['variance'])} "
            f"S1={_format_matrix(sobol['first_order'], factor_names)} "
            f"ST={_format_matrix(sobol['total_order'], factor_names)} "
            f"elapsed={elapsed:.1f}s eta={record['eta_seconds']:.1f}s"
        )
        if observer is not None:
            observer.on_batch(record, state_names=names, factor_names=factor_names)
        if checkpoint is not None:
            checkpoint(
                {
                    "schema_version": 2,
                    "mode": "sobol",
                    "factors": {
                        name: [float(bounds[index, 0]), float(bounds[index, 1])]
                        for index, name in enumerate(factor_names)
                    },
                    "state_names": list(names),
                    "n_batches": n_batches,
                    "batch_size": batch_size,
                    "n_samples": record["total_samples"],
                    "batches": list(batches),
                },
                record,
            )

    return {
        "schema_version": 2,
        "mode": "sobol",
        "factors": {
            name: [float(bounds[index, 0]), float(bounds[index, 1])]
            for index, name in enumerate(factor_names)
        },
        "state_names": list(names),
        "n_batches": n_batches,
        "batch_size": batch_size,
        "n_samples": n_batches * batch_size,
        "batches": batches,
    }


def _scale(unit_sample, bounds):
    return bounds[:, 0] + unit_sample * (bounds[:, 1] - bounds[:, 0])


def _pick_freeze(sample_a, sample_b, factor_index):
    point = sample_a.copy()
    point[factor_index] = sample_b[factor_index]
    return point


def _output(value, dimension):
    output = np.asarray(value, dtype=np.float64)
    if output.ndim != 1 or output.size != dimension:
        raise ValueError(f"Sobol evaluator returned shape {output.shape}, expected ({dimension},)")
    return output


def _descriptive(mean, variance):
    return {
        "n": mean.get_iteration(),
        "mean": mean.get_stats().tolist(),
        "variance": variance.get_variance().tolist()
        if variance.get_iteration() > 1
        else [None] * variance.dimension,
    }


def _sobol_values(sobol):
    if sobol.getIteration() < 2:
        empty = [[None] * sobol.nb_parms for _ in range(sobol.dimension)]
        return {"first_order": empty, "total_order": empty}
    return {
        "first_order": _finite_nested(sobol.getFirstOrderIndices()),
        "total_order": _finite_nested(sobol.getTotalOrderIndices()),
    }


def _finite_nested(values):
    array = np.asarray(values, dtype=np.float64)
    return [
        [float(value) if np.isfinite(value) else None for value in row]
        for row in array
    ]


def _format_values(values):
    return "[" + ", ".join("nan" if value is None else f"{value:.4g}" for value in values) + "]"


def _format_matrix(matrix, factor_names):
    rows = []
    for row in matrix:
        if row and any(value is not None for value in row):
            rows.append("/".join(
                f"{factor}={value:.4g}" if value is not None else f"{factor}=nan"
                for factor, value in zip(factor_names, row)
            ))
        else:
            rows.append("unavailable")
    return "[" + "; ".join(rows) + "]"
