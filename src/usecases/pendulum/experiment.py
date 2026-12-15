"""Learned experiment adapter for the pendulum use case."""
from __future__ import annotations

import numpy as np
import torch

from core import diagnostics, train
from core.counterfactual import transport
from core.metrics import relative_risk
from core.training.events import CompositeObserver
from usecases.pendulum.data import factual, paired
from usecases.pendulum.encoders import make_encoder
from usecases.pendulum.monitoring import make_gradient_monitor, make_monitor
from usecases.pendulum.simulator import LAW_DETAILS, LAWS, Pendulum

STATE_NAMES = Pendulum.state_names


def add_arguments(parser):
    """Register pendulum-specific command-line options."""
    parser.add_argument("--law", choices=LAWS)
    parser.add_argument("--h", type=float)


def apply_overrides(cfg, args):
    """Apply shared and pendulum-specific CLI overrides to a config."""
    for key in ("law", "h"):
        value = getattr(args, key, None)
        if value is not None:
            cfg["simulator"][key] = value
    for key in ("encoder", "latent_dim", "regularizer", "seeds"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    return cfg


def make_label(cfg):
    """Return the stable artifact label for a pendulum experiment."""
    name = f"{cfg['simulator']['law']}_h{cfg['simulator']['h']}_{cfg['encoder']}"
    if cfg["encoder"] == "mlp":
        name += f"_{cfg['latent_dim']}_{cfg['regularizer']}"
    return name


def run_seed(
    cfg,
    seed,
    log=print,
    observer=None,
    device=torch.device("cpu"),
    artifact_dir=None,
):
    """Run one pendulum seed and return the common result structure."""
    device = torch.device(device)
    torch.manual_seed(seed)
    train.reset_peak_memory(device)
    sim = Pendulum(**cfg["simulator"])
    rng = np.random.default_rng(1000 + seed)
    data_train = _tensors(factual(sim, cfg["data"]["n_train"], rng))
    data_val = _tensors(factual(sim, cfg["data"]["n_val"], rng))
    encoder = make_encoder(cfg["encoder"], cfg["latent_dim"]).to(device)

    sobol_monitor = None
    gradient_monitor = None
    training_observer = observer
    monitoring_cfg = cfg.get("monitoring", {})
    sobol_cfg = monitoring_cfg.get("sobol", {})
    if sobol_cfg.get("enabled", False):
        json_path = None
        if artifact_dir is not None:
            json_path = artifact_dir / "sobol" / f"seed_{seed}.json"
        sobol_monitor = make_monitor(
            sim,
            cfg,
            seed=seed,
            json_path=json_path,
            sinks=(observer,) if observer is not None else (),
        )
        training_observer = CompositeObserver(observer, sobol_monitor)
    gradient_cfg = monitoring_cfg.get("gradients", {})
    if gradient_cfg.get("enabled", False):
        json_path = None
        if artifact_dir is not None:
            json_path = artifact_dir / "gradients" / f"seed_{seed}.json"
        gradient_monitor = make_gradient_monitor(
            sim,
            cfg,
            seed=seed,
            json_path=json_path,
            sinks=(observer,) if observer is not None else (),
        )
        training_observer = CompositeObserver(training_observer, gradient_monitor)

    history = []
    if encoder.trainable:
        history = train.joint_pretrain(
            encoder,
            data_train,
            data_val,
            {**cfg, **cfg["train"]},
            log=log,
            observer=training_observer,
            device=device,
        )
    encoder.requires_grad_(False)

    s, a, s_next = data_train
    vs, va, vs_next = data_val
    batch_size = cfg["train"]["batch"]
    z = train.encode_dataset(encoder, s, batch_size, device)
    z_next = train.encode_dataset(encoder, s_next, batch_size, device)
    vz = train.encode_dataset(encoder, vs, batch_size, device)
    vz_next = train.encode_dataset(encoder, vs_next, batch_size, device)
    predictor, predictor_history = train.fit_predictor(
        z,
        a,
        z_next,
        cfg["train"],
        seed,
        validation=(vz, va, vz_next),
        log=log,
        observer=training_observer,
        device=device,
    )
    history.extend(predictor_history)

    if encoder.trainable:
        readout = diagnostics.fit_probe(
            torch.cat([z, z_next]),
            torch.cat([s, s_next]),
            cfg["train"]["readout_steps"],
            seed,
        )
        collapse = dict(
            **diagnostics.spread(vz),
            r2_readout=diagnostics.r2(readout(vz), vs),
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
            predictor, vz, va, batch_size, device
        )
        validation_state_prediction = readout(validation_prediction)
        observer.log_validation_summary(
            vs_next,
            validation_state_prediction,
            latent=vz,
            states=vs,
            coordinate_names=STATE_NAMES,
            step=final_step,
        )

    if sobol_monitor is not None:
        sobol_monitor.set_readout(readout)
        sobol_monitor.finalize(
            {"encoder": encoder, "predictor": predictor},
            step=final_step,
        )
    if gradient_monitor is not None:
        gradient_monitor.set_readout(readout)
        gradient_monitor.finalize(
            {"encoder": encoder, "predictor": predictor},
            step=final_step,
        )

    # Evaluation uses paired events with the same state and disturbance.
    data = paired(
        sim,
        cfg["data"]["eval_parents"],
        cfg["data"]["eval_disturbances"],
        np.random.default_rng(999),
    )
    shape = data["y"].shape
    f32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    zs = train.encode_dataset(
        encoder, f32(data["s"]).reshape(-1, 2), batch_size, device
    )
    z_obs = train.encode_dataset(
        encoder, f32(data["y"]).reshape(-1, 2), batch_size, device
    )
    actions = lambda x: f32(np.repeat(x, shape[1]))[:, None]
    mu = train.predict_batches(predictor, zs, actions(data["a"]), batch_size, device)
    mu_alt = train.predict_batches(
        predictor, zs, actions(data["a_alt"]), batch_size, device
    )
    np_ = lambda tensor: tensor.detach().cpu().numpy().reshape(shape).astype(np.float64)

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
    result = dict(seed=seed, risque_relatif=risks, effondrement=collapse, suivi=history)
    if sobol_monitor is not None:
        result["sobol"] = sobol_monitor.records
    if gradient_monitor is not None:
        result["gradients"] = gradient_monitor.records
    return result


def summarize(results, name, log=print):
    """Log the common pendulum result summary."""
    log(f"\n{name} : risque relatif (theta / omega), moyenne des graines, plus petit = mieux")
    for method in results[0]["risque_relatif"]:
        values = np.array([item["risque_relatif"][method] for item in results])
        log(
            f"  {method:22s} {values[:, 0].mean():10.3g} / {values[:, 1].mean():10.3g}   "
            f"(max graines {values[:, 0].max():.3g} / {values[:, 1].max():.3g})"
        )


def metadata(cfg):
    return {"law_details": LAW_DETAILS, "selected_law": cfg["simulator"]["law"]}


def _tensors(arrays):
    s, a, s_next = (
        torch.tensor(np.asarray(value), dtype=torch.float32)
        for value in arrays
    )
    return s, a[:, None], s_next
