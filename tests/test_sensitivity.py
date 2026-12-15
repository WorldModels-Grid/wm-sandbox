import numpy as np

from core.sensitivity import run_sobol_study
from core.sensitivity import SobolProblem, estimate_gradients, estimate_problem
from core.sensitivity.design import SobolDesign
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


def test_quasi_sobol_ishigami_has_known_structure():
    def ishigami(points):
        x1, x2, x3 = points.T * (2.0 * np.pi) - np.pi
        return {"ishigami": (np.sin(x1) + 7.0 * np.sin(x2) ** 2
                              + 0.1 * x3 ** 4 * np.sin(x1))[:, None]}

    problem = SobolProblem(
        {"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)},
        ishigami,
    )
    result = estimate_problem(
        problem,
        SobolDesign(problem.bounds, n=1024, replicates=4, seed=42),
    )["outputs"]["ishigami"]
    first = result["first_order"]["mean"][0]
    total = result["total_order"]["mean"][0]
    assert np.allclose(first, [0.3139, 0.4424, 0.0], atol=0.08)
    assert np.allclose(total, [0.5576, 0.4424, 0.2437], atol=0.08)


def test_generalized_indices_are_rotation_invariant():
    def outputs(points):
        value = np.stack([points[:, 0], 2.0 * points[:, 1]], axis=1)
        return {"z": value}

    problem = SobolProblem({"x": (0.0, 1.0), "y": (0.0, 1.0)}, outputs)
    design = SobolDesign(problem.bounds, n=256, replicates=3, seed=3)
    original = estimate_problem(problem, design)["outputs"]["z"]["generalized"]
    rotation = np.asarray([[0.0, -1.0], [1.0, 0.0]])
    rotated = SobolProblem(
        problem.factors,
        lambda points: {"z": outputs(points)["z"] @ rotation.T},
    )
    transformed = estimate_problem(rotated, design)["outputs"]["z"]["generalized"]
    for metric in ("first_order", "total_order"):
        assert np.allclose(
            original[metric]["mean"], transformed[metric]["mean"], atol=1e-10
        )


def test_gradient_estimator_reports_local_jacobian_summaries():
    import torch

    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    outputs = torch.stack(
        (2.0 * inputs[:, 0] + 3.0 * inputs[:, 1], inputs[:, 0] - inputs[:, 1]),
        dim=1,
    )
    result = estimate_gradients(
        {"output": outputs},
        {"state": inputs},
        {"state": ("x", "y")},
    )

    assert result["input_names"] == ["x", "y"]
    np.testing.assert_allclose(result["outputs"]["output"]["signed_mean"], [[2.0, 3.0], [1.0, -1.0]])
    np.testing.assert_allclose(result["outputs"]["output"]["mean_abs"], [[2.0, 3.0], [1.0, 1.0]])
