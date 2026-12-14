"""Règle : z_cf(a') = z_next + mu(z, a') - mu(z, a). Fonctionne aussi après un readout."""


def transport(observed, pred_factual, pred_alternative):
    return observed + pred_alternative - pred_factual
