"""Load and aggregate experiment artifacts for analysis and visualization.

The reporting layer deliberately returns plain dictionaries and lists. This
keeps the core independent from notebook-specific tools such as pandas.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

def load_json(path: str | Path) -> dict:
    """Load one JSON artifact."""
    return json.loads(Path(path).read_text())


def _run_payloads(artifact_dir: str | Path = "artifacts"):
    """Yield one seed payload at a time from timestamped run directories."""
    root = Path(artifact_dir)
    for manifest_path in sorted(root.rglob("manifest.json")):
        run_dir = manifest_path.parent
        manifest = load_json(manifest_path)
        for seed_path in sorted((run_dir / "seeds").glob("seed_*.json")):
            yield ({"config": manifest["config"],
                    "state_names": manifest.get("state_names"),
                    "resultats": [load_json(seed_path)]},
                   run_dir, manifest.get("label"))

def _metadata(config: dict, source: str | Path | None = None, label: str | None = None) -> dict:
    simulator = config["simulator"]
    return {
        "config_id": Path(source).stem if source is not None else None,
        "label": label,
        "law": simulator["law"],
        "h": simulator["h"],
        "encoder": config["encoder"],
        "latent_dim": config["latent_dim"],
        "regularizer": config["regularizer"],
    }


def _coordinates(payload: dict, n_values: int) -> tuple[str, ...]:
    """Return state names from an artifact, with a dimension-safe fallback."""
    names = payload.get("state_names") or payload.get("config", {}).get("state_names")
    if names is None:
        return tuple(f"state_{i}" for i in range(n_values))
    if len(names) != n_values:
        raise ValueError(f"state_names has {len(names)} entries, expected {n_values}")
    return tuple(names)


def risk_records(payload: dict, source: str | Path | None = None, label: str | None = None) -> list[dict]:
    """Flatten per-seed and per-coordinate relative risks into rows."""
    metadata = _metadata(payload["config"], source, label)
    rows = []
    for result in payload.get("resultats", []):
        for method, values in result["risque_relatif"].items():
            for coordinate, risk in zip(_coordinates(payload, len(values)), values):
                rows.append({
                    **metadata,
                    "seed": result["seed"],
                    "method": method,
                    "coordinate": coordinate,
                    "risk_relative": float(risk),
                })
    return rows


def load_risk_records(artifact_dir: str | Path = "artifacts") -> list[dict]:
    """Load and flatten all experiment result files in an artifact directory."""
    rows = []
    for payload, source, label in _run_payloads(artifact_dir):
        rows.extend(risk_records(payload, source, label))
    return rows


def aggregate_risks(records: Iterable[dict]) -> list[dict]:
    """Aggregate risks by configuration, method, and coordinate.

    The returned rows contain the mean, sample standard deviation, and number
    of seeds. Individual seed rows remain available through
    :func:`load_risk_records`.
    """
    groups: dict[tuple, list[float]] = {}
    fields = ("config_id", "label", "law", "h", "encoder", "latent_dim", "regularizer", "method", "coordinate")
    for row in records:
        key = tuple(row[field] for field in fields)
        groups.setdefault(key, []).append(row["risk_relative"])

    aggregated = []
    for key, values in groups.items():
        values = np.asarray(values, dtype=float)
        aggregated.append({
            **dict(zip(fields, key)),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n_seeds": int(len(values)),
        })
    return sorted(aggregated, key=lambda row: (row["config_id"], row["method"], row["coordinate"]))


def collapse_records(payload: dict, source: str | Path | None = None, label: str | None = None) -> list[dict]:
    """Flatten training-time and final representation diagnostics."""
    metadata = _metadata(payload["config"], source, label)
    rows = []
    for result in payload.get("resultats", []):
        base = {**metadata, "seed": result["seed"]}
        final = result.get("effondrement", {})
        for metric, value in final.items():
            if isinstance(value, list):
                for coordinate, scalar in zip(_coordinates(payload, len(value)), value):
                    rows.append({**base, "stage": "final", "step": None,
                                 "metric": metric, "coordinate": coordinate,
                                 "value": float(scalar)})
            else:
                rows.append({**base, "stage": "final", "step": None,
                             "metric": metric, "coordinate": None,
                             "value": float(value)})

        for point in result.get("suivi", []):
            stage = point.get("stage", "training")
            for metric, value in point.items():
                if metric in {"step", "stage"}:
                    continue
                if isinstance(value, list):
                    for coordinate, scalar in zip(_coordinates(payload, len(value)), value):
                        rows.append({**base, "stage": stage, "step": point["step"],
                                     "metric": metric, "coordinate": coordinate,
                                     "value": float(scalar)})
                else:
                    rows.append({**base, "stage": stage, "step": point["step"],
                                 "metric": metric, "coordinate": None,
                                 "value": float(value)})
    return rows


def load_collapse_records(artifact_dir: str | Path = "artifacts") -> list[dict]:
    """Load collapse diagnostics from all experiment result files."""
    rows = []
    for payload, source, label in _run_payloads(artifact_dir):
        rows.extend(collapse_records(payload, source, label))
    return rows


def next_step_records(payload: dict, source: str | Path | None = None, label: str | None = None) -> list[dict]:
    """Flatten optional next-transition residual ratios, used by the boat case."""
    metadata = _metadata(payload["config"], source, label)
    rows = []
    for result in payload.get("resultats", []):
        values = result.get("rapport_pas_suivant")
        if values is None:
            continue
        for coordinate, ratio in zip(_coordinates(payload, len(values)), values):
            rows.append({**metadata, "seed": result["seed"],
                         "coordinate": coordinate, "ratio": float(ratio)})
    return rows


def load_next_step_records(artifact_dir: str | Path = "artifacts") -> list[dict]:
    """Load optional next-transition residual ratios from all artifacts."""
    rows = []
    for payload, source, label in _run_payloads(artifact_dir):
        rows.extend(next_step_records(payload, source, label))
    return rows


def screen_records(artifact_dir: str | Path = "artifacts") -> list[dict]:
    """Load normalized screening rows from all use-case screening artifacts."""
    rows = []
    root = Path(artifact_dir)
    screen_paths = sorted(root.glob("**/screening/*/screen.json"))
    for path in screen_paths:
        payload = load_json(path)
        for point in payload.get("rows", []):
            rows.append({
                "usecase": payload.get("usecase", path.parents[2].name),
                "screening_id": path.parent.name,
                **point,
            })
    return rows
