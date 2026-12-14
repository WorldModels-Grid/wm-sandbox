"""Small, bounded-memory batch helpers for training and inference."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(
    tensors: tuple[torch.Tensor, ...],
    batch_size: int,
    *,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    """Create a CPU-backed loader whose batches can be copied to ``device``."""
    if not tensors:
        raise ValueError("at least one tensor is required")
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise ValueError("training datasets must remain on the CPU")
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def move_batch(batch: Iterable[torch.Tensor], device: torch.device):
    """Move one CPU batch to the training device."""
    non_blocking = device.type == "cuda"
    return tuple(tensor.to(device, non_blocking=non_blocking) for tensor in batch)


def next_batch(loader, iterator):
    """Return the next batch, restarting the loader after an epoch."""
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def encode_dataset(
    encoder,
    observations: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode observations in batches and keep the resulting representation on CPU."""
    loader = make_loader(
        (observations,), batch_size, shuffle=False, device=device
    )
    encoded = []
    was_training = encoder.training
    encoder.eval()
    with torch.inference_mode():
        for (batch,) in loader:
            encoded.append(encoder(move_batch((batch,), device)[0]).cpu())
    encoder.train(was_training)
    return torch.cat(encoded)


def predict_batches(
    predictor,
    representations: torch.Tensor,
    actions: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run a predictor in batches and keep predictions on CPU."""
    loader = make_loader(
        (representations, actions), batch_size, shuffle=False, device=device
    )
    predictions = []
    was_training = predictor.training
    predictor.eval()
    with torch.inference_mode():
        for batch in loader:
            z, action = move_batch(batch, device)
            predictions.append(predictor(z, action).cpu())
    predictor.train(was_training)
    return torch.cat(predictions)
