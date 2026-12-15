"""Surveillance de l'effondrement, à calculer sur des données de validation."""
import torch

from .predictor import mlp


def spread(z):
    """Écart-type minimal des dimensions et rang effectif de la covariance."""
    ev = torch.linalg.eigvalsh(torch.atleast_2d(torch.cov(z.T))).clamp(min=0)
    p = ev / ev.sum().clamp(min=1e-12)
    rank = torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum())
    return dict(
        std_min=float(z.std(0).min().detach().cpu()),
        rang_effectif=float(rank.detach().cpu()),
    )


def fit_probe(z, s, steps, seed=0):
    """Petit MLP z -> état. Les entrées sont standardisées (une échelle minuscule n'est pas pénalisée)."""
    torch.manual_seed(seed)
    zm, zs = z.mean(0), z.std(0).clamp(min=1e-8)
    sm, ss = s.mean(0), s.std(0)
    net = mlp(z.shape[1], s.shape[1], width=64).to(z.device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    x, y = (z - zm) / zs, (s - sm) / ss
    for _ in range(steps):
        i = torch.randint(len(x), (256,), device=x.device)
        loss = (net(x[i]) - y[i]).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.requires_grad_(False)
    def readout(q):
        return net((q - zm) / zs) * ss + sm

    # The probe is deliberately kept on the same device as its calibration
    # tensors. Consumers such as the Sobol monitor may evaluate it alongside a
    # model living on another device, so expose the target device explicitly.
    readout.device = z.device
    return readout


def r2(pred, target):
    err = (pred - target).pow(2).sum(0)
    var = (target - target.mean(0)).pow(2).sum(0)
    return (1 - err / var).detach().cpu().tolist()
