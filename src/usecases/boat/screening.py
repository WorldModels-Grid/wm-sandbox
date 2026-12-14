"""Simulator screening for the boat use case."""
from __future__ import annotations

import numpy as np

from core.counterfactual import transport
from core.metrics import relative_risk
from core.screening import run_screening
from usecases.boat.data import paired
from usecases.boat.simulator import LAW_DETAILS, LAWS, Boat

STATE_NAMES = Boat.state_names


def screen(config: dict, log=print) -> dict:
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

    payload = run_screening("boat", factors, evaluate, STATE_NAMES, log=log)
    payload["law_details"] = LAW_DETAILS
    return payload
