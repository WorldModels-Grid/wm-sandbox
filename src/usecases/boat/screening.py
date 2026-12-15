"""Simulator screening for the boat use case."""
from __future__ import annotations

import numpy as np

from core.counterfactual import transport
from core.metrics import relative_risk
from core.screening import run_screening
from core.sensitivity import run_sobol_study
from usecases.boat.data import paired
from usecases.boat.simulator import LAW_DETAILS, LAWS, Boat

STATE_NAMES = Boat.state_names


def screen(config: dict, log=print, observer=None, checkpoint=None) -> dict:
    """Screen current laws and hidden-current parameters from a YAML config.

    ``history`` belongs to the learned predictor, not to the simulator-only
    exact-mean baseline, so it is intentionally not a screening factor here.
    """
    simulator_config = dict(config.get("simulator", {}))
    settings = config.get("screening", {})
    factors = {
        "law": settings.get("laws", list(LAWS)),
        "rho": settings.get("rho", [simulator_config.get("rho", 0.8)]),
        "kappa": settings.get("kappa", [simulator_config.get("kappa", 0.0)]),
        "wall": settings.get("wall", [simulator_config.get("wall", 0.0)]),
    }
    if "h" in settings or "h_values" in settings:
        factors["h"] = settings["h"] if "h" in settings else settings["h_values"]
    parents = int(settings.get("eval_parents", config.get("data", {}).get("eval_parents", 400)))
    disturbances = int(settings.get("eval_disturbances", config.get("data", {}).get("eval_disturbances", 256)))
    seed = int(settings.get("seed", 0))

    def evaluate(params):
        kwargs = {key: value for key, value in simulator_config.items()
                  if key not in {"law", "rho", "kappa", "wall", "h"}}
        sim = Boat(
            law=params["law"], rho=params["rho"], kappa=params["kappa"],
            wall=params["wall"], h=params.get("h", simulator_config.get("h", 0.5)),
            **kwargs,
        )
        data = paired(sim, parents, disturbances, np.random.default_rng(seed))
        exact = transport(
            data["y"], data["y"].mean(1, keepdims=True),
            data["y_alt"].mean(1, keepdims=True),
        )
        return {"cf_moyenne_exacte": relative_risk(exact, data["y_alt"])}

    payload = run_screening(
        "boat", factors, evaluate, STATE_NAMES, log=log,
        observer=observer, checkpoint=checkpoint,
    )
    payload["law_details"] = LAW_DETAILS
    return payload


def sobol(config: dict, log=print, observer=None, checkpoint=None) -> dict:
    """Run an incremental Sobol study over quantitative boat factors."""
    simulator_config = dict(config.get("simulator", {}))
    settings = config.get("screening", {})
    study = settings.get("sobol", {})
    factors = _sobol_factors(study.get("factors", {
        "rho": [0.0, 0.8], "kappa": [0.0, 2.0], "wall": [0.0, 1.2]
    }))
    parents = int(settings.get("eval_parents", config.get("data", {}).get("eval_parents", 400)))
    disturbances = int(settings.get("eval_disturbances", config.get("data", {}).get("eval_disturbances", 256)))
    fixed_law = simulator_config.get("law", "current")

    def evaluate(params, sample_seed):
        kwargs = {
            key: value for key, value in simulator_config.items()
            if key not in {"law", "rho", "kappa", "wall", "h"}
        }
        sim = Boat(
            law=fixed_law,
            rho=params["rho"],
            kappa=params["kappa"],
            wall=params["wall"],
            h=simulator_config.get("h", 0.5),
            **kwargs,
        )
        data = paired(sim, parents, disturbances, np.random.default_rng(sample_seed))
        exact = transport(
            data["y"], data["y"].mean(1, keepdims=True),
            data["y_alt"].mean(1, keepdims=True),
        )
        return relative_risk(exact, data["y_alt"])

    def save_checkpoint(partial, record):
        partial.update({
            "usecase": "boat",
            "law": fixed_law,
            "excluded_factors": ["law"],
            "law_details": LAW_DETAILS,
        })
        if checkpoint is not None:
            checkpoint(partial, record)

    payload = run_sobol_study(
        factors,
        evaluate,
        STATE_NAMES,
        n_batches=int(study.get("batches", 16)),
        batch_size=int(study.get("batch_size", 64)),
        seed=int(study.get("seed", settings.get("seed", 0))),
        log=log,
        observer=observer,
        checkpoint=save_checkpoint,
    )
    payload["usecase"] = "boat"
    payload["law"] = fixed_law
    payload["excluded_factors"] = ["law"]
    payload["law_details"] = LAW_DETAILS
    return payload


def _sobol_factors(raw):
    return {
        str(name): (float(bounds[0]), float(bounds[1]))
        for name, bounds in raw.items()
    }
