import numpy as np
import torch

from core import diagnostics, regularizers
from core.counterfactual import transport
from core.metrics import relative_risk
from core.predictor import Predictor
from usecases.pendulum.data import factual, paired
from usecases.pendulum.simulator import LAWS, Pendulum


def test_same_action_returns_observation():
    y, m = np.random.randn(5, 2), np.random.randn(5, 2)
    np.testing.assert_allclose(transport(y, m, m), y)


def test_predictor_accepts_scalar_action_batches():
    predictor = Predictor(dim=2)
    z = torch.randn(8, 2)
    a = torch.randn(8)
    assert predictor(z, a).shape == z.shape


def test_additive_world_is_exact():
    rng = np.random.default_rng(0)
    base, eps = rng.normal(size=(10, 1, 2)), rng.normal(size=(1, 50, 2))
    y, y_alt = base + eps, base + 3 + eps
    cf = transport(y, y.mean(1, keepdims=True), y_alt.mean(1, keepdims=True))
    assert relative_risk(cf, y_alt).max() < 1e-20


def test_replay_and_rk4_convergence():
    rng = np.random.default_rng(1)
    for law in LAWS:
        coarse, fine = Pendulum(law, h=2.0), Pendulum(law, h=2.0, rk4_steps=800)
        s, a, e = coarse.sample_state(100, rng), coarse.sample_action(100, rng), coarse.sample_disturbance(100, rng)
        np.testing.assert_array_equal(coarse.step(s, a, e), coarse.step(s, a, e))
        np.testing.assert_allclose(coarse.step(s, a, e), fine.step(s, a, e), atol=1e-6)


def test_paired_uses_same_disturbance():
    sim = Pendulum("additive")
    d = paired(sim, 4, 8, np.random.default_rng(2))
    rng = np.random.default_rng(2)
    sim.sample_state(4, rng), sim.sample_action(4, rng), sim.sample_action(4, rng)
    eps = sim.sample_disturbance(8, rng)
    np.testing.assert_allclose(d["y_alt"][2, 5], sim.step(d["s"][2, 5], d["a_alt"][2], eps[5]))


def test_factual_does_not_expose_disturbance():
    assert len(factual(Pendulum(), 3, np.random.default_rng(0))) == 3


def test_regularizers_and_diagnostics_detect_collapse():
    torch.manual_seed(0)
    healthy = torch.randn(1000, 4)
    constant = torch.zeros(1000, 4) + 0.3
    line = torch.randn(1000, 1).repeat(1, 4)
    for reg in (regularizers.sigreg, regularizers.vicreg):
        assert reg(constant) > 10 * reg(healthy)
        assert reg(line) > reg(healthy)
    assert diagnostics.spread(constant)["std_min"] < 1e-6
    assert diagnostics.spread(line)["rang_effectif"] < 1.1
    assert diagnostics.spread(healthy)["rang_effectif"] > 3.8
