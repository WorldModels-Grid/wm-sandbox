"""Learned experiment adapter for the boat use case."""
from __future__ import annotations

import numpy as np
import torch

from core import diagnostics, train
from core.counterfactual import transport
from core.metrics import relative_risk
from usecases.boat.data import context, factual, paired
from usecases.boat.encoders import make_encoder
from usecases.boat.simulator import LAW_DETAILS, LAWS, Boat

STATE_NAMES = Boat.state_names


def add_arguments(parser):
    """Register boat-specific command-line options."""
    parser.add_argument("--law", choices=LAWS)
    for name in ("h", "rho", "kappa", "wall"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--history", type=int, choices=range(1, 6))


def apply_overrides(cfg, args):
    """Apply shared and boat-specific CLI overrides to a config."""
    for key in ("law", "h", "rho", "kappa", "wall"):
        value = getattr(args, key, None)
        if value is not None:
            cfg["simulator"][key] = value
    for key in ("history", "encoder", "latent_dim", "regularizer", "seeds"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    return cfg


def make_label(cfg):
    """Return the stable artifact label for a boat experiment."""
    simulator = cfg["simulator"]
    name = (
        f"boat_{simulator['law']}_rho{simulator['rho']:g}"
        f"_kappa{simulator['kappa']:g}_wall{simulator['wall']:g}"
        f"_h{simulator['h']:g}_k{cfg['history']}_{cfg['encoder']}"
    )
    if cfg["encoder"] == "mlp":
        name += f"_{cfg['latent_dim']}_{cfg['regularizer']}"
    return name


def run_seed(
    cfg, seed, log=print, observer=None, device=torch.device("cpu"), artifact_dir=None
):
    """Run one boat seed and return the common result structure."""
    device = torch.device(device)
    torch.manual_seed(seed)
    train.reset_peak_memory(device)
    sim, history_length = Boat(**cfg["simulator"]), cfg["history"]
    rng = np.random.default_rng(1000 + seed)
    train_data, val_data = (
        {
            name: _f32(value)
            for name, value in factual(sim, cfg["data"][key], rng).items()
        }
        for key in ("n_train", "n_val")
    )
    encoder = make_encoder(
        cfg["encoder"], cfg["latent_dim"], train_data["states"][:, -1]
    ).to(device)

    history = []
    if encoder.trainable:
        triple = lambda data: (data["states"][:, -1], data["a"], data["s_next"])
        history = train.joint_pretrain(
            encoder,
            triple(train_data),
            triple(val_data),
            {**cfg, **cfg["train"]},
            log=log,
            observer=observer,
            device=device,
        )
    encoder.requires_grad_(False)

    batch_size = cfg["train"]["batch"]
    z_past = train.encode_dataset(encoder, train_data["states"], batch_size, device)
    z_next = train.encode_dataset(encoder, train_data["s_next"], batch_size, device)
    z = z_past[:, -1]
    val_z_past = train.encode_dataset(
        encoder, val_data["states"], batch_size, device
    )
    val_z_next = train.encode_dataset(
        encoder, val_data["s_next"], batch_size, device
    )
    val_z = val_z_past[:, -1]
    val_context = context(
        val_z_past,
        val_data["actions"],
        val_data["a"],
        history_length,
    )
    predictor, predictor_history = train.fit_predictor(
        z,
        context(z_past, train_data["actions"], train_data["a"], history_length),
        z_next,
        cfg["train"],
        seed,
        validation=(val_z, val_context, val_z_next),
        log=log,
        observer=observer,
        device=device,
    )
    history.extend(predictor_history)

    if encoder.trainable:
        readout = diagnostics.fit_probe(
            torch.cat([z, z_next]),
            torch.cat([train_data["states"][:, -1], train_data["s_next"]]),
            cfg["train"]["readout_steps"],
            seed,
        )
        vz = train.encode_dataset(
            encoder, val_data["states"][:, -1], batch_size, device
        )
        collapse = dict(
            **diagnostics.spread(vz),
            r2_readout=diagnostics.r2(readout(vz), val_data["states"][:, -1]),
        )
    else:
        def readout(q):
            return q

        collapse = {}

    final_step = max((item.get("step", 0) for item in history), default=0)
    if observer is not None and hasattr(observer, "log_model_summary"):
        observer.log_model_summary(
            {"encoder": encoder, "predictor": predictor}, step=final_step
        )
    if observer is not None and hasattr(observer, "log_validation_summary"):
        validation_prediction = train.predict_batches(
            predictor, val_z, val_context, batch_size, device
        )
        validation_state_prediction = readout(validation_prediction)
        observer.log_validation_summary(
            val_data["s_next"],
            validation_state_prediction,
            latent=val_z,
            states=val_data["states"][:, -1],
            coordinate_names=STATE_NAMES,
            step=final_step,
        )

    data = paired(
        sim,
        cfg["data"]["eval_parents"],
        cfg["data"]["eval_disturbances"],
        np.random.default_rng(999),
    )
    parents, disturbances = data["y"].shape[:2]
    repeat = lambda value: _f32(value).repeat_interleave(disturbances, 0)
    z_past = train.encode_dataset(
        encoder, repeat(data["states"]), batch_size, device
    )
    past_actions = repeat(data["actions"])
    zt = z_past[:, -1]
    ctx, ctx_alt = (
        context(z_past, past_actions, repeat(data[name]), history_length)
        for name in ("a", "a_alt")
    )
    y = _f32(data["y"]).reshape(parents * disturbances, 4)
    z_obs = train.encode_dataset(encoder, y, batch_size, device)
    mu = train.predict_batches(predictor, zt, ctx, batch_size, device)
    mu_alt = train.predict_batches(predictor, zt, ctx_alt, batch_size, device)
    np_ = lambda tensor: (
        tensor.detach().cpu().numpy().reshape(parents, disturbances, 4).astype(np.float64)
    )

    exact = transport(
        data["y"],
        data["y"].mean(1, keepdims=True),
        data["y_alt"].mean(1, keepdims=True),
    )
    methods = {
        "jepa_sans_correction": np_(readout(mu_alt)),
        "copie_observation": data["y"],
        "cf_apres_readout": np_(
            transport(readout(z_obs), readout(mu), readout(mu_alt))
        ),
        "cf_dans_z": np_(readout(transport(z_obs, mu, mu_alt))),
        "cf_moyenne_exacte": exact,
    }
    risks = {name: relative_risk(value, data["y_alt"]).tolist()
             for name, value in methods.items()}

    # Does the residual from t help predict the next transition?
    shifted = torch.cat([z_past[:, 1:], z_obs[:, None]], 1)
    shifted_actions = torch.cat([past_actions[:, 1:], repeat(data["a"])[:, None]], 1)
    mu2 = readout(
        train.predict_batches(
            predictor,
            z_obs,
            context(shifted, shifted_actions, repeat(data["a2"]), history_length),
            batch_size,
            device,
        )
    )
    residual = readout(z_obs) - readout(mu)
    error = lambda prediction: ((np_(prediction) - data["y2"]) ** 2).mean((0, 1))
    next_step = (error(mu2 + residual) / error(mu2)).tolist()
    return dict(
        seed=seed,
        risque_relatif=risks,
        rapport_pas_suivant=next_step,
        effondrement=collapse,
        suivi=history,
    )


def summarize(results, name, log=print):
    """Log the common boat result summary."""
    log(f"\n{name} : risque relatif (x / y / vx / vy), moyenne des graines, plus petit = mieux")
    rows = {method: [item["risque_relatif"][method] for item in results]
            for method in results[0]["risque_relatif"]}
    rows["rapport_pas_suivant"] = [item["rapport_pas_suivant"] for item in results]
    for method, values in rows.items():
        log(f"  {method:22s} " + " / ".join(f"{value:9.3g}" for value in np.mean(values, 0)))


def metadata(cfg):
    return {"law_details": LAW_DETAILS, "selected_law": cfg["simulator"]["law"]}


def _f32(value):
    return torch.tensor(np.ascontiguousarray(value), dtype=torch.float32)
