"""Bateau à courant markovien. Ex. : python experiments/run_boat.py --rho 0 --history 1

Risque relatif : erreur / variance due au courant à passé fixé ET w_{t-1} connu (référence privilégiée).
Avec rho > 0, un modèle qui ne voit que les états ne peut donc pas forcément atteindre 1 sans correction.
"""
import argparse

import common  # noqa: F401
import numpy as np
import torch
import yaml

from core import diagnostics, train
from core.counterfactual import transport
from core.metrics import relative_risk
from usecases.boat.data import context, factual, paired
from usecases.boat.encoders import make_encoder
from usecases.boat.simulator import LAW_DETAILS, LAWS, Boat

f32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)


def run_seed(cfg, seed, log=print):
    torch.manual_seed(seed)
    sim, k = Boat(**cfg["simulator"]), cfg["history"]
    rng = np.random.default_rng(1000 + seed)
    tr, val = ({n: f32(v) for n, v in factual(sim, cfg["data"][key], rng).items()} for key in ("n_train", "n_val"))
    encoder = make_encoder(cfg["encoder"], cfg["latent_dim"], tr["states"][:, -1])

    history = []
    if encoder.trainable:  # la représentation est apprise sur une transition, sans historique
        triple = lambda d: (d["states"][:, -1], d["a"], d["s_next"])
        history = train.joint_pretrain(encoder, triple(tr), triple(val), {**cfg, **cfg["train"]}, log=log)
    encoder.requires_grad_(False)

    z_past, z_next = encoder(tr["states"]), encoder(tr["s_next"])
    z = z_past[:, -1]
    predictor = train.fit_predictor(z, context(z_past, tr["actions"], tr["a"], k), z_next, cfg["train"], seed)

    if encoder.trainable:
        readout = diagnostics.fit_probe(torch.cat([z, z_next]), torch.cat([tr["states"][:, -1], tr["s_next"]]),
                                        cfg["train"]["readout_steps"], seed)
        vz = encoder(val["states"][:, -1])
        collapse = dict(**diagnostics.spread(vz), r2_readout=diagnostics.r2(readout(vz), val["states"][:, -1]))
    else:
        def readout(q):
            return q
        collapse = {}

    # Évaluation : graine commune à toutes les configurations, jamais utilisée pour entraîner.
    d = paired(sim, cfg["data"]["eval_parents"], cfg["data"]["eval_disturbances"], np.random.default_rng(999))
    p, e = d["y"].shape[:2]
    rep = lambda x: f32(x).repeat_interleave(e, 0)
    z_past, past_actions = encoder(rep(d["states"])), rep(d["actions"])
    zt = z_past[:, -1]
    ctx, ctx_alt = (context(z_past, past_actions, rep(d[n]), k) for n in ("a", "a_alt"))
    y = f32(d["y"]).reshape(p * e, 4)
    z_obs = encoder(y)
    mu, mu_alt = predictor(zt, ctx), predictor(zt, ctx_alt)
    np_ = lambda t: t.numpy().reshape(p, e, 4).astype(np.float64)

    exact = transport(d["y"], d["y"].mean(1, keepdims=True), d["y_alt"].mean(1, keepdims=True))
    methods = {
        "jepa_sans_correction": np_(readout(mu_alt)),
        "copie_observation": d["y"],
        "cf_apres_readout": np_(transport(readout(z_obs), readout(mu), readout(mu_alt))),
        "cf_dans_z": np_(readout(transport(z_obs, mu, mu_alt))),
        "cf_moyenne_exacte": exact,
    }
    risks = {n: relative_risk(v, d["y_alt"]).tolist() for n, v in methods.items()}

    # Le résidu de t aide-t-il à prédire t+1 ?  (rapport des erreurs quadratiques, < 1 : oui)
    shifted = torch.cat([z_past[:, 1:], z_obs[:, None]], 1)
    shifted_actions = torch.cat([past_actions[:, 1:], rep(d["a"])[:, None]], 1)
    mu2 = readout(predictor(z_obs, context(shifted, shifted_actions, rep(d["a2"]), k)))
    residual = readout(z_obs) - readout(mu)
    err = lambda pred: ((np_(pred) - d["y2"]) ** 2).mean((0, 1))
    next_step = (err(mu2 + residual) / err(mu2)).tolist()
    return dict(seed=seed, risque_relatif=risks, rapport_pas_suivant=next_step, effondrement=collapse,
                suivi=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=common.ROOT / "configs/config_boat.yaml")
    p.add_argument("--law", choices=LAWS)
    for name in ("h", "rho", "kappa", "wall"):
        p.add_argument(f"--{name}", type=float)
    p.add_argument("--history", type=int, choices=range(1, 6))
    p.add_argument("--encoder", choices=["identity", "mlp"])
    p.add_argument("--latent-dim", type=int)
    p.add_argument("--regularizer", choices=["sigreg", "vicreg", "none"])
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for key in ("law", "h", "rho", "kappa", "wall"):
        if getattr(args, key) is not None:
            cfg["simulator"][key] = getattr(args, key)
    for key in ("history", "encoder", "latent_dim", "regularizer", "seeds"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    torch.set_num_threads(1)
    s = cfg["simulator"]
    name = f"boat_{s['law']}_rho{s['rho']:g}_kappa{s['kappa']:g}_wall{s['wall']:g}_h{s['h']:g}_k{cfg['history']}_{cfg['encoder']}"
    if cfg["encoder"] == "mlp":
        name += f"{cfg['latent_dim']}_{cfg['regularizer']}"
    context = common.start_run(
        "boat", name, cfg, Boat.state_names,
        metadata={"law_details": LAW_DETAILS, "selected_law": s["law"]},
    )
    log_path = context["run_dir"] / "logs" / "run.log"
    with log_path.open("w") as stream:
        def log(message=""):
            print(message)
            stream.write(f"{message}\n")
            stream.flush()

        results = []
        for seed in cfg["seeds"]:
            log(f"[{name}] graine {seed}")
            results.append(run_seed(cfg, seed, log=log))

        log(f"\n{name} : risque relatif (x / y / vx / vy), moyenne des graines, plus petit = mieux")
        rows = {m: [x["risque_relatif"][m] for x in results] for m in results[0]["risque_relatif"]}
        rows["rapport_pas_suivant"] = [x["rapport_pas_suivant"] for x in results]
        for method, values in rows.items():
            log(f"  {method:22s} " + " / ".join(f"{v:9.3g}" for v in np.mean(values, 0)))
    common.finish_run(context, results)


if __name__ == "__main__":
    main()
