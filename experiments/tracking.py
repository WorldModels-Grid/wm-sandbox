"""Experiment tracking adapters kept outside the use-case-agnostic core."""
from __future__ import annotations

from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from core.training.events import CheckpointEvent


class TensorBoardObserver:
    """Write training events, latent histograms, and embeddings to TensorBoard."""

    def __init__(self, log_dir: str | Path, state_names=(), embedding_every=1):
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.state_names = tuple(state_names)
        self.embedding_every = max(1, embedding_every)

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        prefix = event.stage
        for name, value in event.metrics.items():
            if isinstance(value, (list, tuple)):
                labels = self.state_names if len(value) == len(self.state_names) else range(len(value))
                for label, scalar in zip(labels, value):
                    self.writer.add_scalar(f"{prefix}/{name}/{label}", float(scalar), event.step)
            else:
                self.writer.add_scalar(f"{prefix}/{name}", float(value), event.step)

        for name, representation in event.representations.items():
            tensor = representation.detach().float().cpu()
            self.writer.add_histogram(f"latent/{name}", tensor, event.step)
            if event.step % self.embedding_every == 0 and tensor.ndim == 2:
                self.writer.add_embedding(
                    tensor[:1000],
                    global_step=event.step,
                    tag=f"latent/{event.stage}/{name}",
                )
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()
