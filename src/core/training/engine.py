"""Generic encoder/predictor training loops."""
from __future__ import annotations

import torch

from .. import diagnostics
from ..predictor import Predictor
from ..regularizers import REGULARIZERS
from .batches import make_loader, move_batch, next_batch
from .events import CheckpointEvent, CompositeObserver, HistoryObserver, TrainingObserver
from .memory import snapshot


DIAGNOSTIC_SAMPLES = 4000


def joint_pretrain(
    encoder,
    train,
    val,
    cfg,
    log=print,
    observer: TrainingObserver | None = None,
    device: torch.device | str | None = None,
):
    """Train encoder and predictor with CPU-backed mini-batches."""
    reg = REGULARIZERS[cfg["regularizer"]]
    lam = 0.0 if cfg["regularizer"] == "none" else cfg["lambda_reg"]
    s, a, s_next = train
    vs, va, vs_next = val
    device = _device(device, s.device)
    train_loader = make_loader(
        (s, a, s_next), cfg["batch"], shuffle=True, device=device
    )
    val_loader = make_loader(
        (vs, va, vs_next), cfg["batch"], shuffle=False, device=device
    )
    action_dim = a.shape[-1] if a.ndim > 1 else 1
    predictor = Predictor(encoder.dim, action_dim=action_dim).to(device)
    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)
    steps, checkpoint_history = cfg["joint_steps"], HistoryObserver()
    observer = CompositeObserver(checkpoint_history, observer)
    checkpoint_every = int(cfg.get("checkpoint_every", max(1, steps // 4)))
    checkpoint_every = max(1, checkpoint_every)
    train_iterator = iter(train_loader)
    window = []

    for step in range(1, steps + 1):
        batch, train_iterator = next_batch(train_loader, train_iterator)
        sb, ab, s_next_b = move_batch(batch, device)
        z, z_next = encoder(sb), encoder(s_next_b)
        pred_loss = (predictor(z, ab) - z_next).pow(2).mean()
        reg_loss = 0.5 * (reg(z) + reg(z_next))
        loss = (1 - lam) * pred_loss + lam * reg_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        window.append((loss.item(), pred_loss.item(), reg_loss.item()))

        if step % checkpoint_every == 0 or step == steps:
            (
                val_pred_loss,
                val_reg_loss,
                error_vs_immobile,
                z_probe,
                s_probe,
            ) = _validate_joint(encoder, predictor, reg, val_loader, device)
            probe = diagnostics.fit_probe(z_probe, s_probe, 500)
            val_loss = (1 - lam) * val_pred_loss + lam * val_reg_loss
            event = CheckpointEvent(
                stage="joint_pretrain",
                step=step,
                metrics={
                    "train_loss": _mean(window, 0),
                    "train_prediction_loss": _mean(window, 1),
                    "train_regularization_loss": _mean(window, 2),
                    "val_loss": val_loss,
                    "val_prediction_loss": val_pred_loss,
                    "val_regularization_loss": val_reg_loss,
                    "erreur_vs_immobile": error_vs_immobile,
                    **diagnostics.spread(z_probe),
                    "r2_sonde": diagnostics.r2(probe(z_probe), s_probe),
                    **snapshot(device),
                },
                representations={"z_val": z_probe.detach()},
                modules={"encoder": encoder, "predictor": predictor},
            )
            observer.on_checkpoint(event)
            row = event.as_dict()
            ram = row.get("ram_rss_mb")
            ram_text = f" ram={ram:.0f} MB" if ram is not None else ""
            log(
                f"    pré-entraînement {step}: "
                f"train={row['train_loss']:.3g} val={row['val_loss']:.3g} "
                f"pred_val={row['val_prediction_loss']:.3g} "
                f"std_min={row['std_min']:.3g} "
                f"rang={row['rang_effectif']:.2f}{ram_text}"
            )
            window = []
    return checkpoint_history.history


def fit_predictor(
    z,
    a,
    z_next,
    cfg,
    seed,
    validation=None,
    log=print,
    observer: TrainingObserver | None = None,
    device: torch.device | str | None = None,
):
    """Fit ``mu`` with CPU-backed latent batches and a device-resident model."""
    torch.manual_seed(seed)
    device = _device(device, z.device)
    train_loader = make_loader(
        (z, a, z_next), cfg["batch"], shuffle=True, device=device
    )
    val_loader = None
    if validation is not None:
        val_loader = make_loader(validation, cfg["batch"], shuffle=False, device=device)
    action_dim = a.shape[-1] if a.ndim > 1 else 1
    predictor = Predictor(z.shape[1], action_dim=action_dim).to(device)
    scale = (z_next - z).std(0).pow(2).mean().sqrt().clamp(min=1e-8)
    predictor.scale.copy_(scale.to(device))
    opt = torch.optim.AdamW(predictor.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    steps = cfg["predictor_steps"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    checkpoint_every = int(cfg.get("checkpoint_every", max(1, steps // 4)))
    checkpoint_every = max(1, checkpoint_every)
    checkpoint_history = HistoryObserver()
    observer = CompositeObserver(checkpoint_history, observer)
    train_iterator = iter(train_loader)
    window = []

    for step in range(1, steps + 1):
        batch, train_iterator = next_batch(train_loader, train_iterator)
        zb, ab, z_next_b = move_batch(batch, device)
        target = (z_next_b - zb) / predictor.scale
        loss = (predictor.delta(zb, ab) - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        window.append(loss.item())

        if step % checkpoint_every == 0 or step == steps:
            metrics = {"train_loss": sum(window) / len(window)}
            if val_loader is not None:
                metrics["val_loss"] = _validate_predictor(
                    predictor, val_loader, device, predictor.scale
                )
            metrics.update(snapshot(device))
            event = CheckpointEvent(
                stage="predictor",
                step=step,
                metrics=metrics,
                modules={"predictor": predictor},
            )
            observer.on_checkpoint(event)
            row = event.as_dict()
            ram = row.get("ram_rss_mb")
            ram_text = f" ram={ram:.0f} MB" if ram is not None else ""
            message = f"    prédicteur {step}: train={row['train_loss']:.3g}"
            if "val_loss" in row:
                message += f" val={row['val_loss']:.3g}"
            message += ram_text
            log(message)
            window = []

    return predictor.requires_grad_(False), checkpoint_history.history


def _validate_joint(encoder, predictor, reg, loader, device):
    pred_sum = reg_sum = error_num = error_den = 0.0
    count = 0
    z_parts, s_parts = [], []
    diagnostic_count = 0
    with torch.inference_mode():
        for batch in loader:
            sb, ab, s_next_b = move_batch(batch, device)
            z_val, z_next_val = encoder(sb), encoder(s_next_b)
            val_pred = predictor(z_val, ab)
            batch_size = len(sb)
            pred_sum += float((val_pred - z_next_val).pow(2).mean()) * batch_size
            reg_sum += float(0.5 * (reg(z_val) + reg(z_next_val))) * batch_size
            error_num += float((val_pred - z_next_val).pow(2).sum())
            error_den += float(
                (z_val - z_next_val).pow(2).sum().clamp(min=1e-20)
            )
            count += batch_size
            remaining = DIAGNOSTIC_SAMPLES - diagnostic_count
            if remaining > 0:
                take = min(remaining, batch_size)
                z_parts.append(z_val[:take].cpu())
                s_parts.append(sb[:take].cpu())
                diagnostic_count += take
    return (
        pred_sum / count,
        reg_sum / count,
        error_num / error_den,
        torch.cat(z_parts),
        torch.cat(s_parts),
    )


def _validate_predictor(predictor, loader, device, scale):
    total = count = 0
    with torch.inference_mode():
        for batch in loader:
            zb, ab, z_next_b = move_batch(batch, device)
            target = (z_next_b - zb) / scale
            batch_size = len(zb)
            total += float((predictor.delta(zb, ab) - target).pow(2).mean()) * batch_size
            count += batch_size
    return total / count


def _device(device, fallback):
    return torch.device(device) if device is not None else fallback


def _mean(values, index):
    return sum(value[index] for value in values) / len(values)
