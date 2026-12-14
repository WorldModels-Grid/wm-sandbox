"""Bateau 2D poussé par un courant caché qui a de la mémoire.

État observé s = (x, y, vx, vy). Courant w (2D), constant pendant chaque transition :
    w_{t+1} = rho * w_t + sqrt(1 - rho^2) * sigma * xi,   xi ~ N(0, I)
Le couple (s, w) est markovien ; s seul ne l'est pas dès que rho > 0.

    dp/dt = v,   dv/dt = u - drag * |v| * v
    law="current" : u = a + R(kappa * (x + y)) w   (kappa = 0 : courant uniforme)
    law="gain"    : u = a * (1 + w)                (la perturbation multiplie la commande)
wall > 0 : rebond élastique sur les bords |x|, |y| = wall (contact).
"""
import numpy as np

from core.interfaces import Simulator

LAWS = ("current", "gain")

# Catalogue lisible et sérialisable des lois.  Les paramètres rho, sigma,
# kappa et drag sont conservés dans la configuration du run ; ce catalogue
# décrit leur rôle dans la dynamique.
LAW_DETAILS = {
    "current": {
        "label": "Hidden additive current",
        "equation": "u = a + R(κ(x + y))w",
        "command_map_latex": r"u = a + R\!\left(\kappa(x+y)\right)w",
        "description": "A 2D current is added to the command and may rotate with position.",
        "disturbance": "w_t ~ N(0, σ²I), w_{t+1} = ρw_t + √(1-ρ²)σξ_t",
        "parameters": {
            "rho": "temporal memory of the current",
            "sigma": "stationary standard deviation of the current",
            "kappa": "spatial variation of the rotation angle",
        },
    },
    "gain": {
        "label": "Component-wise multiplicative gain",
        "equation": "u = a ⊙ (1 + w)",
        "command_map_latex": r"u = a \odot (1+w)",
        "description": "Each command component is multiplied by its perturbed gain.",
        "disturbance": "w_t ~ N(0, σ²I), w_{t+1} = ρw_t + √(1-ρ²)σξ_t",
        "parameters": {
            "rho": "temporal memory of the gain",
            "sigma": "stationary standard deviation of the gain",
        },
    },
}


class Boat(Simulator):
    state_names = ("x", "y", "vx", "vy")
    state_dim, action_dim = 4, 2

    def __init__(self, law="current", h=0.5, rho=0.8, sigma=0.4, kappa=0.0, wall=0.0, drag=0.5,
                 action_max=1.0, rk4_steps=20):
        if law not in LAWS:
            raise ValueError(f"loi inconnue : {law}")
        if not 0 <= rho <= 1:
            raise ValueError("rho doit être dans [0, 1]")
        self.law, self.h, self.rho, self.sigma = law, h, rho, sigma
        self.kappa, self.wall, self.drag = kappa, wall, drag
        self.action_max, self.rk4_steps = action_max, rk4_steps

    def sample_state(self, n, rng):
        return rng.uniform(-1, 1, (n, 4))

    def sample_action(self, n, rng):
        return rng.uniform(-self.action_max, self.action_max, (n, 2))

    def sample_disturbance(self, n, rng):
        """Courant tiré de sa loi stationnaire N(0, sigma^2 I)."""
        return self.sigma * rng.standard_normal((n, 2))

    def next_current(self, w, xi):
        """Transition markovienne du courant ; xi ~ N(0, I)."""
        return self.rho * w + np.sqrt(1 - self.rho**2) * self.sigma * xi

    def _derivative(self, s, a, w):
        p, v = s[..., :2], s[..., 2:]
        if self.law == "gain":
            u = a * (1 + w)
        else:
            angle = self.kappa * (p[..., 0] + p[..., 1])
            c, sn = np.cos(angle), np.sin(angle)
            u = a + np.stack([c * w[..., 0] - sn * w[..., 1], sn * w[..., 0] + c * w[..., 1]], -1)
        speed = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.concatenate([v, u - self.drag * speed * v], -1)

    def step(self, s, a, eps):
        """s (..., 4), a et eps (..., 2), diffusables entre eux. eps est le courant de la transition."""
        lead = np.broadcast_shapes(s.shape[:-1], a.shape[:-1], eps.shape[:-1])
        s = np.broadcast_to(s, lead + (4,)).astype(np.float64)
        a, w = np.broadcast_to(a, lead + (2,)), np.broadcast_to(eps, lead + (2,))
        dt = self.h / self.rk4_steps
        for _ in range(self.rk4_steps):
            k1 = self._derivative(s, a, w)
            k2 = self._derivative(s + dt / 2 * k1, a, w)
            k3 = self._derivative(s + dt / 2 * k2, a, w)
            k4 = self._derivative(s + dt * k3, a, w)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if self.wall > 0:
                p, v = s[..., :2], s[..., 2:]
                out = np.abs(p) > self.wall
                p = np.where(out, 2 * np.sign(p) * self.wall - p, p)
                s = np.concatenate([p, np.where(out, -v, v)], -1)
        return s
