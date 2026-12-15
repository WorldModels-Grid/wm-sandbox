"""Gradient-based local sensitivity observers for differentiable models."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

from ..training.events import CheckpointEvent, TrainingObserver


GradientBuilder = Callable[
    [CheckpointEvent], tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]]
]


@dataclass
class GradientRecord:
    """One local sensitivity estimate at a training checkpoint."""

    stage: str
    step: int
    estimate: dict

    def as_dict(self):
        return {"stage": self.stage, "step": self.step, **self.estimate}


class GradientMonitor(TrainingObserver):
    """Compute batched input-output Jacobian summaries at checkpoints.

    The builder must return differentiable output tensors and the input tensors
    with respect to which they should be differentiated. The probe is owned by
    the builder and should remain fixed across checkpoints.
    """

    def __init__(
        self,
        output_builder: GradientBuilder,
        *,
        input_labels: Mapping[str, tuple[str, ...]] | None = None,
        output_names: tuple[str, ...] | None = None,
        json_path: str | Path | None = None,
        sinks=(),
    ):
        self.output_builder = output_builder
        self.input_labels = dict(input_labels or {})
        self.output_names = output_names
        self.json_path = Path(json_path) if json_path is not None else None
        self.sinks = tuple(sinks)
        self.records: list[dict] = []

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        if not event.modules and event.stage != "final":
            return
        outputs, inputs = self.output_builder(event)
        if self.output_names is not None:
            outputs = {
                name: outputs[name] for name in self.output_names if name in outputs
            }
        if not outputs:
            return
        estimate = estimate_gradients(outputs, inputs, self.input_labels)
        record = GradientRecord(event.stage, event.step, estimate).as_dict()
        self.records.append(record)
        for sink in self.sinks:
            sink.on_gradients(record)
        self._write_json()

    def finalize(self, modules: dict, step: int = 0) -> None:
        """Evaluate the final model after the training observers finish."""
        self.on_checkpoint(
            CheckpointEvent(stage="final", step=step, metrics={}, modules=modules)
        )

    def _write_json(self):
        if self.json_path is None:
            return
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "input_labels": self.input_labels,
            "outputs": self.output_names,
            "records": self.records,
        }
        self.json_path.write_text(json.dumps(payload, indent=2))


def estimate_gradients(outputs, inputs, input_labels=None) -> dict:
    """Return signed, absolute, RMS, and maximum Jacobian summaries.

    For an output of shape ``(batch, coordinates)`` and an input of shape
    ``(batch, features)``, each returned matrix has shape
    ``(output_coordinates, input_features)``.
    """
    input_labels = dict(input_labels or {})
    names = []
    tensors = []
    for input_name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            raise ValueError(f"gradient input {input_name!r} must have shape (batch, features)")
        labels = input_labels.get(input_name)
        if labels is None:
            labels = tuple(
                input_name if tensor.shape[1] == 1 else f"{input_name}_{index}"
                for index in range(tensor.shape[1])
            )
        if len(labels) != tensor.shape[1]:
            raise ValueError(f"labels for gradient input {input_name!r} have the wrong size")
        names.extend(labels)
        tensors.append(tensor)

    estimates = {}
    for output_name, output in outputs.items():
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise ValueError(f"gradient output {output_name!r} must have shape (batch, coordinates)")
        if output.shape[0] == 0:
            raise ValueError("gradient probes must contain at least one sample")
        blocks = {key: [] for key in ("signed_mean", "mean_abs", "rms", "max_abs")}
        for coordinate in range(output.shape[1]):
            row_blocks = {key: [] for key in blocks}
            scalar_output = output[:, coordinate].sum()
            for tensor in tensors:
                if not scalar_output.requires_grad:
                    gradient = torch.zeros_like(tensor)
                else:
                    gradient = torch.autograd.grad(
                        scalar_output,
                        tensor,
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                    if gradient is None:
                        gradient = torch.zeros_like(tensor)
                gradient = gradient.detach().float()
                row_blocks["signed_mean"].append(gradient.mean(0))
                row_blocks["mean_abs"].append(gradient.abs().mean(0))
                row_blocks["rms"].append(gradient.square().mean(0).sqrt())
                row_blocks["max_abs"].append(gradient.abs().amax(0))
            for key in blocks:
                blocks[key].append(torch.cat(row_blocks[key]))
        estimates[output_name] = {
            key: torch.stack(values).cpu().numpy().tolist()
            for key, values in blocks.items()
        }

    return {
        "input_names": names,
        "outputs": estimates,
    }
