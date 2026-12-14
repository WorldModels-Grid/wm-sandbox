"""Simulateur seul : rho (risque relatif avec la moyenne exacte) en fonction de la loi et de h."""
import json

import common  # noqa: F401
import numpy as np

from core.counterfactual import transport
from core.metrics import relative_risk
from usecases.pendulum.data import paired
from usecases.pendulum.simulator import LAWS, Pendulum

out = {}
for law in LAWS:
    out[law] = []
    for h in (0.02, 0.1, 0.5, 1.0, 2.0):
        d = paired(Pendulum(law, h=h, rk4_steps=200), 400, 256, np.random.default_rng(0))
        cf = transport(d["y"], d["y"].mean(1, keepdims=True), d["y_alt"].mean(1, keepdims=True))
        rho = relative_risk(cf, d["y_alt"])
        out[law].append(dict(h=h, rho_theta=float(rho[0]), rho_omega=float(rho[1])))
    print(f"{law:11s}", "  ".join(f"h={r['h']}: theta {r['rho_theta']:.2g} / omega {r['rho_omega']:.2g}" for r in out[law]))
(common.ROOT / "results").mkdir(exist_ok=True)
(common.ROOT / "results" / "screen.json").write_text(json.dumps(out, indent=2))
