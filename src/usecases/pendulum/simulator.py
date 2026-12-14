"""Pendule amorti : theta'' = -sin(theta) - 0.2 c theta' + u, intégré par RK4 pendant h."""
import numpy as np

from core.interfaces import Simulator

LAWS = {  # loi -> (u, c) en fonction de l'action a et de la perturbation e
    "additive": lambda a, e: (a + e, np.ones_like(a)),
    "gain": lambda a, e: (a * (1 + e), np.ones_like(a)),
    "saturation": lambda a, e: (1.2 * np.tanh((a + e) / 1.2), np.ones_like(a)),
    "damping": lambda a, e: (a, 1 + 1.5 * e),
}


class Pendulum(Simulator):
    state_names = ("theta", "omega")

    def __init__(self, law="additive", h=0.5, theta_max=1.5, omega_max=1.0, action_max=1.0,
                 disturbance_max=0.6, rk4_steps=50):
        self.law, self.h, self.rk4_steps = LAWS[law], h, rk4_steps
        self.bounds = np.array([theta_max, omega_max])
        self.action_max, self.disturbance_max = action_max, disturbance_max

    def sample_state(self, n, rng):
        return rng.uniform(-self.bounds, self.bounds, (n, 2))

    def sample_action(self, n, rng):
        return rng.uniform(-self.action_max, self.action_max, n)

    def sample_disturbance(self, n, rng):
        return rng.uniform(-self.disturbance_max, self.disturbance_max, n)

    def step(self, s, a, eps):
        """s (..., 2), a et eps diffusables avec s[..., 0]."""
        th, om, a, eps = np.broadcast_arrays(s[..., 0], s[..., 1], a, eps)
        u, c = self.law(a, eps)
        dt = self.h / self.rk4_steps

        def f(th, om):
            return om, -np.sin(th) - 0.2 * c * om + u

        for _ in range(self.rk4_steps):
            k1 = f(th, om)
            k2 = f(th + dt / 2 * k1[0], om + dt / 2 * k1[1])
            k3 = f(th + dt / 2 * k2[0], om + dt / 2 * k2[1])
            k4 = f(th + dt * k3[0], om + dt * k3[1])
            th = th + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            om = om + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return np.stack([th, om], -1)
