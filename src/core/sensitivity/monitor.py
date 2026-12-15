"""Training observer that recomputes a fixed Sobol study at checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from ..training.events import CheckpointEvent, TrainingObserver
from .design import SobolDesign
from .estimators import estimate_problem
from .problem import SobolProblem


OutputBuilder = Callable[
    [np.ndarray, CheckpointEvent, dict[str, np.ndarray]], Mapping[str, np.ndarray]
]


@dataclass
class SobolRecord:
    """One complete estimate associated with one training checkpoint."""

    stage: str
    step: int
    estimate: dict

    def as_dict(self):
        return {"stage": self.stage, "step": self.step, **self.estimate}


class SobolMonitor(TrainingObserver):
    """Evaluate a fixed named Sobol problem during training.

    ``output_builder`` may cache static simulator responses in ``cache``. This
    is how the pendulum monitor evaluates physical truth once and reuses it at
    later checkpoints while recomputing only model-dependent outputs.
    """

    def __init__(
        self,
        problem: SobolProblem,
        design: SobolDesign,
        output_builder: OutputBuilder,
        *,
        output_names: tuple[str, ...] | None = None,
        json_path: str | Path | None = None,
        sinks=(),
    ):
        self.problem = problem
        self.design = design
        self.output_builder = output_builder
        self.output_names = output_names
        self.json_path = Path(json_path) if json_path is not None else None
        self.sinks = tuple(sinks)
        self.cache: dict[str, np.ndarray] = {}
        self.records: list[dict] = []

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        if not event.modules and event.stage != "final":
            return

        def outputs(points):
            raw = self.output_builder(points, event, self.cache)
            if self.output_names is not None:
                raw = {name: raw[name] for name in self.output_names if name in raw}
            return raw

        estimate = estimate_problem(
            SobolProblem(factors=self.problem.factors, outputs=outputs), self.design
        )
        record = SobolRecord(event.stage, event.step, estimate).as_dict()
        record["factor_names"] = list(self.problem.factor_names)
        self.records.append(record)
        for sink in self.sinks:
            sink.on_sobol(record)
        self._write_json()

    def finalize(self, modules: dict, step: int = 0) -> None:
        """Run the final state-space/readout study after training."""
        self.on_checkpoint(CheckpointEvent(
            stage="final",
            step=step,
            metrics={},
            modules=modules,
        ))

    def _write_json(self):
        if self.json_path is None:
            return
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "factors": self.problem.factors,
            "n": self.design.n,
            "replicates": self.design.replicates,
            "seed": self.design.seed,
            "records": self.records,
        }
        self.json_path.write_text(json.dumps(payload, indent=2))
