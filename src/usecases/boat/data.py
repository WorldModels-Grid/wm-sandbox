"""Trajectoires factuelles et événements appariés. Actions tirées indépendamment du courant."""
import numpy as np

MAX_PAST = 4  # transitions simulées avant la transition étudiée (historique jusqu'à 5 états)


def rollout(sim, n, rng):
    """MAX_PAST transitions passées. Renvoie états (n, MAX_PAST+1, 4), actions, dernier courant w_{t-1}."""
    s, w = [sim.sample_state(n, rng)], sim.sample_disturbance(n, rng)
    actions = []
    for i in range(MAX_PAST):
        if i:
            w = sim.next_current(w, rng.standard_normal((n, 2)))
        actions.append(sim.sample_action(n, rng))
        s.append(sim.step(s[-1], actions[-1], w))
    return np.stack(s, 1), np.stack(actions, 1), w


def factual(sim, n, rng):
    """Une transition étudiée par trajectoire. Le courant n'est jamais renvoyé."""
    states, actions, w_prev = rollout(sim, n, rng)
    w = sim.next_current(w_prev, rng.standard_normal((n, 2)))
    a = sim.sample_action(n, rng)
    return dict(states=states, actions=actions, a=a, s_next=sim.step(states[:, -1], a, w))


def paired(sim, parents, n_eps, rng):
    """Évaluation : même passé, même courant w_t sous a et a_alt ; puis la transition suivante sous a2."""
    states, actions, w_prev = rollout(sim, parents, rng)
    a, a_alt, a2 = (sim.sample_action(parents, rng) for _ in range(3))
    w = sim.next_current(w_prev[:, None], rng.standard_normal((parents, n_eps, 2)))
    s = states[:, -1][:, None]
    y = sim.step(s, a[:, None], w)
    y_alt = sim.step(s, a_alt[:, None], w)
    y2 = sim.step(y, a2[:, None], sim.next_current(w, rng.standard_normal((parents, n_eps, 2))))
    return dict(states=states, actions=actions, a=a, a_alt=a_alt, a2=a2, y=y, y_alt=y_alt, y2=y2)


def context(z_past, past_actions, a, history):
    """Conditionnement de mu : action, puis (history - 1) états passés relatifs à z_t et leurs actions.

    z_past (n, MAX_PAST+1, d), dernier = z_t ; past_actions (n, MAX_PAST, 2). Fonctionne avec torch.
    """
    import torch

    if not 1 <= history <= MAX_PAST + 1:
        raise ValueError(f"history doit être entre 1 et {MAX_PAST + 1}")
    parts = [a]
    for i in range(1, history):
        parts += [z_past[:, -1 - i] - z_past[:, -1], past_actions[:, -i]]
    return torch.cat(parts, -1)
