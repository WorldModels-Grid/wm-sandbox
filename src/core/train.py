"""1) encodeur + mu ensemble (si l'encodeur s'entraîne) ; 2) encodeur gelé, mu réentraîné."""
import torch

from . import diagnostics
from .predictor import Predictor
from .regularizers import REGULARIZERS


def joint_pretrain(encoder, train, val, cfg, log=print):
    """Entraîne l'encodeur avec prédiction + régularisation. Renvoie le suivi des diagnostics."""
    reg = REGULARIZERS[cfg["regularizer"]]
    lam = 0.0 if cfg["regularizer"] == "none" else cfg["lambda_reg"]
    s, a, s_next = train
    vs, va, vs_next = val
    action_dim = a.shape[-1] if a.ndim > 1 else 1
    predictor = Predictor(encoder.dim, action_dim=action_dim)
    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)
    steps, history = cfg["joint_steps"], []
    for step in range(1, steps + 1):
        i = torch.randint(len(s), (cfg["batch"],))
        z, z_next = encoder(s[i]), encoder(s_next[i])
        pred_loss = (predictor(z, a[i]) - z_next).pow(2).mean()
        loss = (1 - lam) * pred_loss + lam * 0.5 * (reg(z) + reg(z_next))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % (steps // 4) == 0:
            with torch.no_grad():
                z, z_next, pred = encoder(vs), encoder(vs_next), predictor(encoder(vs), va)
                row = dict(step=step, **diagnostics.spread(z))
                # < 1 : mu fait mieux que « z ne change pas »
                row["erreur_vs_immobile"] = float((pred - z_next).pow(2).sum() / (z - z_next).pow(2).sum().clamp(min=1e-20))
                zt = encoder(s[:4000])
            probe = diagnostics.fit_probe(zt, s[:4000], 500)
            row["r2_sonde"] = diagnostics.r2(probe(z), vs)
            history.append(row)
            log(f"    pas {step}: std_min={row['std_min']:.3g} rang={row['rang_effectif']:.2f} "
                f"R2 sonde={[round(x, 4) for x in row['r2_sonde']]} erreur/immobile={row['erreur_vs_immobile']:.3g}")
    return history


def fit_predictor(z, a, z_next, cfg, seed):
    """mu sur des représentations fixes ; cible = déplacement normalisé."""
    torch.manual_seed(seed)
    action_dim = a.shape[-1] if a.ndim > 1 else 1
    predictor = Predictor(z.shape[1], action_dim=action_dim)
    delta = z_next - z
    predictor.scale.copy_(delta.std(0).pow(2).mean().sqrt().clamp(min=1e-8))
    target = delta / predictor.scale
    opt = torch.optim.AdamW(predictor.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["predictor_steps"])
    for _ in range(cfg["predictor_steps"]):
        i = torch.randint(len(z), (cfg["batch"],))
        loss = (predictor.delta(z[i], a[i]) - target[i]).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return predictor.requires_grad_(False)
