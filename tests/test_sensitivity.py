import numpy as np

from core.sensitivity import run_sobol_study
from usecases.pendulum.screening import sobol as sobol_pendulum


def test_incremental_sobol_records_batch_and_cumulative_statistics():
    def evaluate(params, seed):
        return np.array([params["x"] + 2.0 * params["y"]])

    payload = run_sobol_study(
        {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        evaluate,
        ("value",),
        n_batches=2,
        batch_size=4,
        seed=0,
        log=lambda _: None,
    )

    assert payload["n_samples"] == 8
    assert len(payload["batches"]) == 2
    assert payload["batches"][0]["statistics"]["batch"]["n"] == 4
    assert payload["batches"][1]["statistics"]["cumulative"]["n"] == 8
    assert payload["batches"][1]["sobol"]["cumulative"]["first_order"][0][0] is not None


def test_pendulum_sobol_excludes_categorical_law():
    payload = sobol_pendulum(
        {
            "simulator": {"law": "additive"},
            "data": {"eval_parents": 2, "eval_disturbances": 3},
            "screening": {
                "eval_parents": 2,
                "eval_disturbances": 3,
                "rk4_steps": 2,
                "sobol": {
                    "factors": {"h": [0.1, 0.2]},
                    "batches": 1,
                    "batch_size": 2,
                    "seed": 0,
                },
            },
        },
        log=lambda _: None,
    )

    assert payload["usecase"] == "pendulum"
    assert payload["factors"] == {"h": [0.1, 0.2]}
    assert payload["excluded_factors"] == ["law"]
