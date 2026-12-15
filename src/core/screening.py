"""Generic parameter-grid orchestration for simulator screenings.

The core only knows how to enumerate parameters and normalize evaluator
outputs. A use case supplies the factors to vary and an evaluator returning
one scalar or one value per state coordinate for each metric.
"""
from __future__ import annotations

from itertools import product
import time
from typing import Callable, Iterable, Mapping

import numpy as np


def parameter_grid(factors: Mapping[str, Iterable[object]]):
    """Yield dictionaries for the Cartesian product of screening factors."""
    keys = tuple(factors)
    values = []
    for key in keys:
        current = factors[key]
        if isinstance(current, (str, bytes)):
            current = [current]
        current = tuple(current)
        if not current:
            raise ValueError(f"screening factor {key!r} has no values")
        values.append(current)
    for combination in product(*values):
        yield dict(zip(keys, combination))


def run_screening(
    usecase: str,
    factors: Mapping[str, Iterable[object]],
    evaluate: Callable[[dict[str, object]], Mapping[str, object]],
    state_names: Iterable[str],
    log: Callable[[str], None] | None = None,
    observer=None,
    checkpoint: Callable[[dict, dict], None] | None = None,
) -> dict:
    """Evaluate every point in a grid and return a normalized table.

    ``evaluate`` returns ``{metric: scalar}`` or ``{metric: vector}``. Vectors
    are labeled with ``state_names`` so the resulting JSON remains usable by
    notebooks and other reporting tools without knowing the use case.
    """
    names = tuple(state_names)
    normalized_factors = {}
    for key, values in factors.items():
        if isinstance(values, (str, bytes)):
            values = [values]
        normalized_factors[key] = tuple(values)
    total_points = int(np.prod([len(values) for values in normalized_factors.values()]))
    rows = []
    points = 0
    started = time.monotonic()
    for params in parameter_grid(normalized_factors):
        metrics = evaluate(params)
        if not isinstance(metrics, Mapping):
            raise TypeError("screening evaluator must return a mapping of metrics")
        point_rows = []
        for metric, raw_values in metrics.items():
            values = np.asarray(raw_values)
            if values.ndim == 0:
                point_rows.append({**params, "metric": metric, "value": float(values)})
            elif values.ndim == 1:
                if values.size != len(names):
                    raise ValueError(
                        f"metric {metric!r} has {values.size} values, "
                        f"expected {len(names)} state coordinates"
                    )
                point_rows.extend(
                    {**params, "metric": metric, "coordinate": coordinate,
                     "value": float(value)}
                    for coordinate, value in zip(names, values)
                )
            else:
                raise ValueError(f"metric {metric!r} must be scalar or one-dimensional")
        rows.extend(point_rows)
        points += 1
        elapsed = time.monotonic() - started
        point_record = {
            "point": points,
            "total_points": total_points,
            "params": dict(params),
            "rows": point_rows,
            "elapsed_seconds": elapsed,
            "eta_seconds": elapsed / points * (total_points - points),
        }
        if observer is not None:
            observer.on_point(point_record)
        if checkpoint is not None:
            checkpoint(
                {
                    "schema_version": 1,
                    "usecase": usecase,
                    "factors": {key: list(values)
                                 for key, values in normalized_factors.items()},
                    "n_points": points,
                    "total_points": total_points,
                    "rows": list(rows),
                },
                point_record,
            )
        if log is not None:
            values = ", ".join(
                f"{row.get('coordinate', 'value')}={row['value']:.4g}"
                for row in point_rows
            )
            description = ", ".join(f"{key}={value}" for key, value in params.items())
            log(
                f"[screening {points}/{total_points}] {description} "
                f"{values} elapsed={elapsed:.1f}s eta={point_record['eta_seconds']:.1f}s"
            )

    return {
        "schema_version": 1,
        "usecase": usecase,
        "factors": {key: list(values) for key, values in normalized_factors.items()},
        "n_points": points,
        "rows": rows,
    }
