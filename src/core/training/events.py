"""Framework-neutral training checkpoint events."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch


@dataclass
class CheckpointEvent:
    """Metrics and optional tensors emitted at a training checkpoint."""

    stage: str
    step: int
    metrics: dict[str, float | list[float]]
    representations: dict[str, torch.Tensor] = field(default_factory=dict)
    modules: dict[str, torch.nn.Module] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-safe part of the event."""
        return {"stage": self.stage, "step": self.step, **self.metrics}


class TrainingObserver(Protocol):
    """Consumer of framework-neutral training checkpoint events."""

    def on_checkpoint(self, event: CheckpointEvent) -> None: ...


class HistoryObserver:
    """Collect checkpoint metrics for the existing JSON artifacts."""

    def __init__(self):
        self.history: list[dict[str, Any]] = []

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        self.history.append(event.as_dict())


class CompositeObserver:
    """Forward events to multiple observers."""

    def __init__(self, *observers: TrainingObserver | None):
        self.observers = tuple(observer for observer in observers if observer is not None)

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        for observer in self.observers:
            observer.on_checkpoint(event)
