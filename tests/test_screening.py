import numpy as np

from core.screening import parameter_grid, run_screening
from core.reporting import screen_records
from usecases.boat.screening import screen as screen_boat
from usecases.pendulum.screening import screen as screen_pendulum


def test_parameter_grid_is_cartesian_and_deterministic():
    points = list(parameter_grid({"law": ["a", "b"], "h": [0.1, 0.2]}))
    assert points == [
        {"law": "a", "h": 0.1}, {"law": "a", "h": 0.2},
        {"law": "b", "h": 0.1}, {"law": "b", "h": 0.2},
    ]


def test_screening_normalizes_scalar_and_vector_metrics():
    payload = run_screening(
        "toy", {"setting": [0, 1]},
        lambda params: {"vector": np.array([params["setting"], 2]), "scalar": 3},
        ("x", "y"),
    )
    assert payload["n_points"] == 2
    assert len(payload["rows"]) == 6
    assert {row["coordinate"] for row in payload["rows"] if row["metric"] == "vector"} == {"x", "y"}


def test_pendulum_screening_uses_usecase_factors():
    payload = screen_pendulum({
        "simulator": {"rk4_steps": 5},
        "screening": {"laws": ["additive"], "h": [0.1, 0.2],
                      "eval_parents": 3, "eval_disturbances": 4, "seed": 0},
    }, log=lambda _: None)
    assert payload["usecase"] == "pendulum"
    assert payload["n_points"] == 2
    assert len(payload["rows"]) == 4
    assert {row["coordinate"] for row in payload["rows"]} == {"theta", "omega"}
    assert payload["law_details"]["additive"]["equation"] == "u = a + ε, c = 1"
    assert "\\varepsilon" in payload["law_details"]["additive"]["command_map_latex"]


def test_boat_screening_uses_usecase_factors():
    payload = screen_boat({
        "simulator": {"h": 0.1, "sigma": 0.2, "rk4_steps": 2},
        "screening": {"laws": ["current"], "rho": [0.0, 0.8],
                      "kappa": [0.0], "wall": [0.0],
                      "eval_parents": 2, "eval_disturbances": 3, "seed": 0},
    }, log=lambda _: None)
    assert payload["usecase"] == "boat"
    assert payload["n_points"] == 2
    assert len(payload["rows"]) == 8
    assert {row["coordinate"] for row in payload["rows"]} == {"x", "y", "vx", "vy"}
    assert payload["law_details"]["current"]["parameters"]["rho"]
    assert "\\kappa" in payload["law_details"]["current"]["command_map_latex"]


def test_screen_records_reads_tabular_usecase_artifact(tmp_path):
    artifact = tmp_path / "boat" / "screening" / "20261214T000000Z_hash"
    artifact.mkdir(parents=True)
    (artifact / "screen.json").write_text(
        '{"schema_version": 1, "usecase": "boat", "rows": '
        '[{"law": "current", "metric": "m", "coordinate": "x", "value": 0.5}]}'
    )
    rows = screen_records(tmp_path)
    assert rows == [{
        "usecase": "boat", "screening_id": "20261214T000000Z_hash",
        "law": "current", "metric": "m", "coordinate": "x", "value": 0.5,
    }]
