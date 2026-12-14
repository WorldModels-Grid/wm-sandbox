"""Simulator screening for the pendulum use case."""
from __future__ import annotations

import numpy as np

from core.counterfactual import transport
from core.metrics import relative_risk
from core.screening import run_screening
from usecases.pendulum.data import paired
from usecases.pendulum.simulator import LAW_DETAILS, LAWS, Pendulum

STATE_NAMES = Pendulum.state_names


def screen(config: dict, log=print) -> dict:
    """Screen disturbance laws and integration steps from a YAML config."""
    simulator_config = dict(config.get("simulator", {}))
    settings = config.get("screening", {})
    factors = {
        "law": settings.get("laws", list(LAWS)),
        "h": settings.get("h", settings.get("h_values", [0.02, 0.1, 0.5, 1.0, 2.0])),
    }
    parents = int(settings.get("eval_parents", config.get("data", {}).get("eval_parents", 400)))
    disturbances = int(settings.get("eval_disturbances", config.get("data", {}).get("eval_disturbances", 256)))
    seed = int(settings.get("seed", 0))

    def evaluate(params):
        kwargs = {key: value for key, value in simulator_config.items()
                  if key not in {"law", "h"}}
        kwargs["rk4_steps"] = int(settings.get("rk4_steps", kwargs.get("rk4_steps", 50)))
        sim = Pendulum(law=params["law"], h=params["h"], **kwargs)
        data = paired(sim, parents, disturbances, np.random.default_rng(seed))
        exact = transport(
            data["y"], data["y"].mean(1, keepdims=True),
            data["y_alt"].mean(1, keepdims=True),
        )
        return {"cf_moyenne_exacte": relative_risk(exact, data["y_alt"])}

    payload = run_screening("pendulum", factors, evaluate, STATE_NAMES, log=log)
    payload["law_details"] = LAW_DETAILS
    return payload
