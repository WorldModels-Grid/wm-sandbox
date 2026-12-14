import numpy as np
import torch

from usecases.boat.data import MAX_PAST, context, factual, paired
from usecases.boat.simulator import Boat


def test_replay_and_rk4_convergence():
    rng = np.random.default_rng(0)
    coarse, fine = Boat(kappa=2.0), Boat(kappa=2.0, rk4_steps=400)
    s, a, w = coarse.sample_state(50, rng), coarse.sample_action(50, rng), coarse.sample_disturbance(50, rng)
    np.testing.assert_array_equal(coarse.step(s, a, w), coarse.step(s, a, w))
    np.testing.assert_allclose(coarse.step(s, a, w), fine.step(s, a, w), atol=1e-4)


def test_current_is_stationary_and_has_memory():
    sim, rng = Boat(rho=0.8, sigma=0.4), np.random.default_rng(1)
    w = sim.sample_disturbance(200_000, rng)
    w_next = sim.next_current(w, rng.standard_normal(w.shape))
    np.testing.assert_allclose(w_next.std(0), 0.4, rtol=0.02)
    np.testing.assert_allclose(np.corrcoef(w[:, 0], w_next[:, 0])[0, 1], 0.8, atol=0.01)


def test_additive_current_without_drag_is_exactly_transportable():
    d = paired(Boat(drag=0.0), 20, 30, np.random.default_rng(2))
    cf = d["y"] + d["y_alt"].mean(1, keepdims=True) - d["y"].mean(1, keepdims=True)
    np.testing.assert_allclose(cf, d["y_alt"], atol=1e-10)


def test_walls_keep_the_boat_inside():
    d = paired(Boat(wall=1.2), 100, 20, np.random.default_rng(3))
    assert np.abs(d["y"][..., :2]).max() <= 1.2


def test_shapes_and_hidden_current():
    data = factual(Boat(), 7, np.random.default_rng(4))
    assert set(data) == {"states", "actions", "a", "s_next"}
    z, past, a = (torch.tensor(data[k], dtype=torch.float32) for k in ("states", "actions", "a"))
    assert z.shape == (7, MAX_PAST + 1, 4)
    assert context(z, past, a, 1).shape == (7, 2)
    assert context(z, past, a, 3).shape == (7, 2 + 2 * 6)
