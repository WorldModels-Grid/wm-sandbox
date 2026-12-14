"""JEPA sur le pendule. Ex. : python experiments/run.py --encoder mlp --regularizer none --law gain"""
import argparse

import common  # noqa: F401
import numpy as np
import torch
import yaml

from core import diagnostics, train
from core.counterfactual import transport
from core.metrics import relative_risk
from usecases.pendulum.data import factual, paired
from usecases.pendulum.encoders import make_encoder
from usecases.pendulum.simulator import LAW_DETAILS, LAWS, Pendulum


def tensors(arrays):
    s, a, s_next = (torch.tensor(np.asarray(x), dtype=torch.float32) for x in arrays)
    return s, a[:, None], s_next


def run_seed(cfg, seed, log=print):
    torch.manual_seed(seed)
    sim = Pendulum(**cfg["simulator"])
    rng = np.random.default_rng(1000 + seed)
    data_train = tensors(factual(sim, cfg["data"]["n_train"], rng))
    data_val = tensors(factual(sim, cfg["data"]["n_val"], rng))
    encoder = make_encoder(cfg["encoder"], cfg["latent_dim"])

    history = []
    if encoder.trainable:
        history = train.joint_pretrain(encoder, data_train, data_val, {**cfg, **cfg["train"]}, log=log)
    encoder.requires_grad_(False)

    s, a, s_next = data_train
    vs, va, vs_next = data_val
    z, z_next = encoder(s), encoder(s_next)
    predictor = train.fit_predictor(z, a, z_next, cfg["train"], seed)

    if encoder.trainable:
        readout = diagnostics.fit_probe(torch.cat([z, z_next]), torch.cat([s, s_next]),
                                        cfg["train"]["readout_steps"], seed)
        vz = encoder(vs)
        collapse = dict(**diagnostics.spread(vz), r2_readout=diagnostics.r2(readout(vz), vs))
    else:
        def readout(q):
            return q
        collapse = {}

    # Évaluation : paires même-eps, jamais utilisées avant (graine commune à toutes les configurations).
    d = paired(sim, cfg["data"]["eval_parents"], cfg["data"]["eval_disturbances"], np.random.default_rng(999))
    shape = d["y"].shape
    f32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    zs = encoder(f32(d["s"]).reshape(-1, 2))
    z_obs = encoder(f32(d["y"]).reshape(-1, 2))
    actions = lambda x: f32(np.repeat(x, shape[1]))[:, None]
    mu, mu_alt = predictor(zs, actions(d["a"])), predictor(zs, actions(d["a_alt"]))
    np_ = lambda t: t.numpy().reshape(shape).astype(np.float64)

    exact = transport(d["y"], d["y"].mean(1, keepdims=True), d["y_alt"].mean(1, keepdims=True))
    methods = {
        "jepa_sans_correction": np_(readout(mu_alt)),
        "copie_observation": d["y"],
        "cf_apres_readout": np_(transport(readout(z_obs), readout(mu), readout(mu_alt))),
        "cf_dans_z": np_(readout(transport(z_obs, mu, mu_alt))),
        "cf_moyenne_exacte": exact,
    }
    risks = {k: relative_risk(v, d["y_alt"]).tolist() for k, v in methods.items()}
    return dict(seed=seed, risque_relatif=risks, effondrement=collapse, suivi=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=common.ROOT / "configs/config_pendulum.yaml")
    p.add_argument("--law", choices=LAWS)
    p.add_argument("--h", type=float)
    p.add_argument("--encoder", choices=["identity", "mlp"])
    p.add_argument("--latent-dim", type=int)
    p.add_argument("--regularizer", choices=["sigreg", "vicreg", "none"])
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for key in ("law", "h"):
        if getattr(args, key) is not None:
            cfg["simulator"][key] = getattr(args, key)
    for key in ("encoder", "latent_dim", "regularizer", "seeds"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    torch.set_num_threads(1)
    name = f"{cfg['simulator']['law']}_h{cfg['simulator']['h']}_{cfg['encoder']}"
    if cfg["encoder"] == "mlp":
        name += f"{cfg['latent_dim']}_{cfg['regularizer']}"
    context = common.start_run(
        "pendulum", name, cfg, Pendulum.state_names,
        metadata={"law_details": LAW_DETAILS, "selected_law": cfg["simulator"]["law"]},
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

        log(f"\n{name} : risque relatif (theta / omega), moyenne des graines, plus petit = mieux")
        for method in results[0]["risque_relatif"]:
            r = np.array([x["risque_relatif"][method] for x in results])
            log(f"  {method:22s} {r[:, 0].mean():10.3g} / {r[:, 1].mean():10.3g}   "
                f"(max graines {r[:, 0].max():.3g} / {r[:, 1].max():.3g})")
    common.finish_run(context, results)


if __name__ == "__main__":
    main()
