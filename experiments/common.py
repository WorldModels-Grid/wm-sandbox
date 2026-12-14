import sys
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ARTIFACTS = ROOT / "artifacts"
sys.path.insert(0, str(SRC))


def utc_now():
    return datetime.now(timezone.utc)


def _iso(timestamp):
    return timestamp.isoformat().replace("+00:00", "Z")


def _git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def start_run(usecase, label, config, state_names, category="runs", metadata=None):
    """Create a timestamp/hash run directory and its initial manifest."""
    started_at = utc_now()
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(canonical.encode()).hexdigest()[:8]
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}_{config_hash}"
    run_dir = ARTIFACTS / usecase / category / run_id
    if run_dir.exists():
        timestamp = started_at.strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{timestamp}_{config_hash}"
        run_dir = ARTIFACTS / usecase / category / run_id
    (run_dir / "seeds").mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir(parents=True, exist_ok=False)
    context = {
        "usecase": usecase,
        "label": label,
        "config": config,
        "state_names": list(state_names),
        "run_id": run_id,
        "config_hash": config_hash,
        "run_dir": run_dir,
        "started_at": started_at,
    }
    manifest = {
        "run_id": run_id,
        "label": label,
        "usecase": usecase,
        "status": "running",
        "created_at": _iso(started_at),
        "started_at": _iso(started_at),
        "git_commit": _git_commit(),
        "config_hash": config_hash,
        "state_names": list(state_names),
        "config": config,
    }
    if metadata:
        manifest.update(metadata)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return context


def _summary_rows(results, field, state_names):
    if not results or field not in results[0]:
        return []
    values = results[0][field]
    if isinstance(values, dict):
        rows = []
        for method in values:
            matrix = np.asarray([result[field][method] for result in results], dtype=float)
            stds = matrix.std(0, ddof=1) if len(results) > 1 else np.zeros(matrix.shape[1])
            for coordinate, mean, std in zip(state_names, matrix.mean(0), stds):
                rows.append({"method": method, "coordinate": coordinate,
                             "mean": float(mean), "std": float(std),
                             "n_seeds": len(results)})
        return rows
    matrix = np.asarray([result[field] for result in results], dtype=float)
    stds = matrix.std(0, ddof=1) if len(results) > 1 else np.zeros(matrix.shape[1])
    return [
        {"coordinate": coordinate, "mean": float(mean), "std": float(std),
         "n_seeds": len(results)}
        for coordinate, mean, std in zip(state_names, matrix.mean(0), stds)
    ]


def _training_rows(results, state_names):
    """Aggregate checkpoint metrics across seeds and training stages."""
    groups = {}
    for result in results:
        for point in result.get("suivi", []):
            stage = point.get("stage", "training")
            step = point.get("step")
            for metric, raw_value in point.items():
                if metric in {"stage", "step"}:
                    continue
                values = np.asarray(raw_value, dtype=float)
                if values.ndim == 0:
                    coordinates = ((None, float(values)),)
                elif values.ndim == 1 and values.size == len(state_names):
                    coordinates = tuple(zip(state_names, values))
                else:
                    continue
                for coordinate, value in coordinates:
                    key = (stage, step, metric, coordinate)
                    groups.setdefault(key, []).append(float(value))

    rows = []
    for (stage, step, metric, coordinate), values in sorted(groups.items()):
        values = np.asarray(values, dtype=float)
        rows.append({
            "stage": stage,
            "step": step,
            "metric": metric,
            "coordinate": coordinate,
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n_seeds": int(len(values)),
        })
    return rows


def finish_run(context, results):
    """Write per-seed files, summary, and completed manifest."""
    run_dir = context["run_dir"]
    for result in results:
        seed = result["seed"]
        (run_dir / "seeds" / f"seed_{seed}.json").write_text(json.dumps(result, indent=2))

    summary = {
        "run_id": context["run_id"],
        "seeds": [result["seed"] for result in results],
        "n_seeds": len(results),
        "relative_risk": _summary_rows(results, "risque_relatif", context["state_names"]),
        "next_step": _summary_rows(results, "rapport_pas_suivant", context["state_names"]),
        "training": _training_rows(results, context["state_names"]),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    finished_at = utc_now()
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({
        "status": "completed",
        "finished_at": _iso(finished_at),
        "duration_seconds": (finished_at - context["started_at"]).total_seconds(),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2))


def finish_screen(context, payload):
    """Write a screening payload and complete its manifest."""
    run_dir = context["run_dir"]
    (run_dir / "screen.json").write_text(json.dumps(payload, indent=2))
    finished_at = utc_now()
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({
        "status": "completed",
        "artifact": "screen.json",
        "finished_at": _iso(finished_at),
        "duration_seconds": (finished_at - context["started_at"]).total_seconds(),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2))
