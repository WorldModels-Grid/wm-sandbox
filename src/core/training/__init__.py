"""Generic training engine and checkpoint-observer interfaces."""

from .batches import encode_dataset, make_loader, move_batch, predict_batches
from .engine import fit_predictor, joint_pretrain
from .events import CheckpointEvent, CompositeObserver, HistoryObserver, TrainingObserver
from .memory import release, reset_peak_memory, snapshot

__all__ = [
    "CheckpointEvent",
    "CompositeObserver",
    "HistoryObserver",
    "TrainingObserver",
    "fit_predictor",
    "joint_pretrain",
    "encode_dataset",
    "make_loader",
    "move_batch",
    "predict_batches",
    "reset_peak_memory",
    "snapshot",
    "release",
]
