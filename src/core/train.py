"""Compatibility facade for the generic training engine."""

from .training import (
    encode_dataset,
    fit_predictor,
    joint_pretrain,
    predict_batches,
    reset_peak_memory,
)

__all__ = [
    "encode_dataset",
    "fit_predictor",
    "joint_pretrain",
    "predict_batches",
    "reset_peak_memory",
]
