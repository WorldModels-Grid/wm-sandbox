"""Données factuelles (entraînement) et événements appariés (évaluation seulement)."""
import numpy as np


def factual(sim, n, rng):
    """Une transition par échantillon ; a et eps tirés indépendamment. eps n'est pas renvoyé."""
    s, a, eps = sim.sample_state(n, rng), sim.sample_action(n, rng), sim.sample_disturbance(n, rng)
    return s, a, sim.step(s, a, eps)


def paired(sim, parents, n_eps, rng):
    """Même état et même eps sous l'action exécutée a et l'alternative a_alt."""
    s = sim.sample_state(parents, rng)
    a, a_alt = sim.sample_action(parents, rng), sim.sample_action(parents, rng)
    eps = sim.sample_disturbance(n_eps, rng)
    sb = np.broadcast_to(s[:, None], (parents, n_eps, 2))
    y = sim.step(sb, a[:, None], eps[None])
    y_alt = sim.step(sb, a_alt[:, None], eps[None])
    return dict(s=sb, a=a, a_alt=a_alt, y=y, y_alt=y_alt)
