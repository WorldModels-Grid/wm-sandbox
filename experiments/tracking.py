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


class SobolTensorBoardObserver:
    """Write batch and cumulative Sobol/descriptive statistics."""

    def __init__(self, log_dir: str | Path):
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def on_batch(self, record, state_names=(), factor_names=()) -> None:
        step = record["total_samples"]
        self.writer.add_scalar(
            "study/progress",
            record["batch"] / record.get("n_batches", record["batch"]),
            step,
        )
        self.writer.add_scalar("study/samples", step, step)
        self.writer.add_scalar("study/elapsed_seconds", record.get("elapsed_seconds", 0.0), step)
        self.writer.add_scalar("study/eta_seconds", record.get("eta_seconds", 0.0), step)
        for scope, statistics in record["statistics"].items():
            for metric, values in statistics.items():
                if metric == "n":
                    continue
                for coordinate, value in zip(state_names, values):
                    if value is not None:
                        self.writer.add_scalar(
                            f"descriptive/{scope}/{metric}/{coordinate}",
                            float(value),
                            step,
                        )
        for scope, sobol in record["sobol"].items():
            for index_name, matrix in sobol.items():
                for coordinate_index, coordinate in enumerate(state_names):
                    for factor_index, factor in enumerate(factor_names):
                        value = matrix[coordinate_index][factor_index]
                        if value is not None:
                            self.writer.add_scalar(
                                f"sobol/{scope}/{index_name}/{coordinate}/{factor}",
                                float(value),
                                step,
                            )
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


class ScreeningTensorBoardObserver:
    """Write Cartesian-grid screening results and progress to TensorBoard."""

    def __init__(self, log_dir: str | Path):
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def on_point(self, record) -> None:
        step = record["point"]
        total = record["total_points"]
        self.writer.add_scalar("grid/progress", step / total, step)
        self.writer.add_scalar("grid/points", step, step)
        self.writer.add_scalar("grid/elapsed_seconds", record["elapsed_seconds"], step)
        self.writer.add_scalar("grid/eta_seconds", record["eta_seconds"], step)
        for row in record["rows"]:
            metric = row["metric"]
            coordinate = row.get("coordinate", "value")
            self.writer.add_scalar(
                f"grid/{metric}/{coordinate}", float(row["value"]), step
            )
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()
