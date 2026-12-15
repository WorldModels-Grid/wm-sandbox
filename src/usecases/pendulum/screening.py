"""Simulator screening for the pendulum use case."""
from __future__ import annotations

import numpy as np

from core.counterfactual import transport
from core.metrics import relative_risk
from core.screening import run_screening
from core.sensitivity import run_sobol_study
from usecases.pendulum.data import paired
from usecases.pendulum.simulator import LAW_DETAILS, LAWS, Pendulum

STATE_NAMES = Pendulum.state_names


def screen(config: dict, log=print, observer=None, checkpoint=None) -> dict:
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

    payload = run_screening(
        "pendulum", factors, evaluate, STATE_NAMES, log=log,
        observer=observer, checkpoint=checkpoint,
    )
    payload["law_details"] = LAW_DETAILS
    return payload


def sobol(config: dict, log=print, observer=None, checkpoint=None) -> dict:
    """Run an incremental Sobol study over quantitative pendulum factors."""
    simulator_config = dict(config.get("simulator", {}))
    settings = config.get("screening", {})
    study = settings.get("sobol", {})
    factors = _sobol_factors(study.get("factors", {"h": [0.02, 2.0]}))
    parents = int(settings.get("eval_parents", config.get("data", {}).get("eval_parents", 400)))
    disturbances = int(settings.get("eval_disturbances", config.get("data", {}).get("eval_disturbances", 256)))
    rk4_steps = int(settings.get("rk4_steps", simulator_config.get("rk4_steps", 50)))
    fixed_law = simulator_config.get("law", "additive")

    def evaluate(params, sample_seed):
        kwargs = {
            key: value for key, value in simulator_config.items()
            if key not in {"law", "h"}
        }
        kwargs["rk4_steps"] = rk4_steps
        sim = Pendulum(law=fixed_law, h=params["h"], **kwargs)
        data = paired(sim, parents, disturbances, np.random.default_rng(sample_seed))
        exact = transport(
            data["y"], data["y"].mean(1, keepdims=True),
            data["y_alt"].mean(1, keepdims=True),
        )
        return relative_risk(exact, data["y_alt"])

    def save_checkpoint(partial, record):
        partial.update({
            "usecase": "pendulum",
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
    payload["usecase"] = "pendulum"
    payload["law"] = fixed_law
    payload["excluded_factors"] = ["law"]
    payload["law_details"] = LAW_DETAILS
    return payload


def _sobol_factors(raw):
    return {
        str(name): (float(bounds[0]), float(bounds[1]))
        for name, bounds in raw.items()
    }
