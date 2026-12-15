"""Experiment tracking adapters kept outside the use-case-agnostic core."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from core.training.events import CheckpointEvent


class TensorBoardObserver:
    """Write a readable, reproducible view of a learned experiment."""

    def __init__(
        self,
        log_dir: str | Path,
        state_names=(),
        embedding_every=1,
        histogram_every=4,
        metadata=None,
    ):
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.state_names = tuple(state_names)
        self.embedding_every = max(1, embedding_every)
        self.histogram_every = max(1, histogram_every)
        self._checkpoint_count = 0
        self._hparams = {}
        if metadata:
            self.log_metadata(metadata)

    def log_metadata(self, metadata) -> None:
        """Publish run metadata as text and TensorBoard hyperparameters."""
        self._hparams = _flatten_hparams(metadata)
        self.writer.add_text(
            "metadata/summary",
            _metadata_markdown(metadata),
            global_step=0,
        )
        self.writer.add_text(
            "metadata/json",
            f"```json\n{json.dumps(metadata, indent=2, default=str)}\n```",
            global_step=0,
        )
        for name, value in self._hparams.items():
            if isinstance(value, (bool, int, float)) and not isinstance(value, bool):
                self.writer.add_scalar(f"hparams/{name}", float(value), 0)
        # The HParams plugin gives TensorBoard a dedicated metadata view. The
        # final metrics are logged separately because they are nested per use case.
        self.writer.add_hparams(self._hparams, {})
        self.writer.flush()

    def log_final_metrics(self, result) -> None:
        """Expose scalar leaves from the final result in a compact namespace."""
        for name, value in _flatten_numeric(result):
            self.writer.add_scalar(f"final/{name}", value, 0)
        self.writer.add_text(
            "final/summary",
            _final_metrics_markdown(result, self.state_names),
            global_step=0,
        )
        self.writer.flush()

    def log_final_aggregate(self, results) -> None:
        """Write a mean/std/count table for final metrics across seeds."""
        aggregate = {}
        for result in results:
            for row in _final_metric_rows(result, self.state_names):
                key = (row["group"], row["method"], row["coordinate"])
                aggregate.setdefault(key, []).append(row["value"])
        table = [
            "| Groupe | Méthode | Coordonnée | Moyenne | Écart-type | Seeds |",
            "|---|---|---|---:|---:|---:|",
        ]
        for key in sorted(aggregate):
            values = np.asarray(aggregate[key], dtype=float)
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            group, method, coordinate = key
            table.append(
                f"| {group} | {method} | {coordinate} | "
                f"{values.mean():.6g} | {std:.6g} | {len(values)} |"
            )
        self.writer.add_text("final/aggregate", "\n".join(table), global_step=0)
        self.writer.flush()

    def log_model_summary(self, modules, step=0) -> None:
        """Write model representations and parameter counts."""
        for name, module in modules.items():
            if module is None:
                continue
            parameters = list(module.parameters())
            total = sum(parameter.numel() for parameter in parameters)
            trainable = sum(
                parameter.numel() for parameter in parameters if parameter.requires_grad
            )
            gradient_terms = [
                parameter.grad.detach().float().norm().pow(2)
                for parameter in parameters
                if parameter.grad is not None
            ]
            gradient_norm = (
                float(torch.stack(gradient_terms).sum().sqrt())
                if gradient_terms
                else 0.0
            )
            self.writer.add_scalar(f"model/{name}/parameters_total", total, step)
            self.writer.add_scalar(f"model/{name}/parameters_trainable", trainable, step)
            self.writer.add_scalar(f"model/{name}/gradient_norm", gradient_norm, step)
            self.writer.add_text(
                f"model/{name}/architecture",
                f"```text\n{module}\n```",
                global_step=step,
            )
            for parameter_name, parameter in module.named_parameters():
                value = parameter.detach().float()
                self.writer.add_scalar(
                    f"model/{name}/parameters/{_tag_name(parameter_name)}/norm",
                    float(value.norm()),
                    step,
                )
                if self._checkpoint_count % self.histogram_every == 0:
                    self.writer.add_histogram(
                        f"model/{name}/weights/{_tag_name(parameter_name)}",
                        value.cpu(),
                        step,
                    )

    def log_validation_summary(
        self,
        targets,
        predictions,
        latent=None,
        states=None,
        coordinate_names=(),
        step=0,
        max_points=512,
    ) -> None:
        """Add compact final validation tables instead of figures."""
        targets = _as_array(targets)[:max_points]
        predictions = _as_array(predictions)[:max_points]
        if targets.ndim == 1:
            targets = targets[:, None]
        if predictions.ndim == 1:
            predictions = predictions[:, None]
        if targets.shape != predictions.shape:
            raise ValueError(
                "targets and predictions must have the same shape, "
                f"got {targets.shape} and {predictions.shape}"
            )
        self.writer.add_text(
            "final/validation_summary",
            _validation_summary_markdown(
                targets, predictions, coordinate_names or self.state_names
            ),
            global_step=step,
        )
        if latent is not None:
            latent = _as_array(latent)[:max_points]
            if latent.ndim == 1:
                latent = latent[:, None]
            if latent.ndim == 2 and latent.shape[1] > 0:
                states = targets if states is None else _as_array(states)[:max_points]
                self.writer.add_text(
                    "final/latent_summary",
                    _latent_summary_markdown(latent),
                    global_step=step,
                )
                self._latent_figure(states, latent, coordinate_names, step)
        self.writer.flush()

    def log_validation_visuals(self, *args, **kwargs) -> None:
        """Backward-compatible alias for :meth:`log_validation_summary`."""
        self.log_validation_summary(*args, **kwargs)

    def _latent_figure(self, states, latent, coordinate_names, step):
        plt = _matplotlib()
        if plt is None or latent.ndim != 2 or latent.shape[1] == 0:
            return
        if states is None or states.ndim != 2 or len(states) != len(latent):
            color = np.arange(len(latent))
        else:
            color = states[:, 0]
        if latent.shape[1] == 1:
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.scatter(color, latent[:, 0], c=color, s=12, alpha=0.5)
            axis.set_xlabel(_coordinate_names(coordinate_names, 1)[0])
            axis.set_ylabel("z0")
        else:
            figure, axis = plt.subplots(figsize=(6, 5))
            scatter = axis.scatter(latent[:, 0], latent[:, 1], c=color, s=12, alpha=0.5)
            figure.colorbar(scatter, ax=axis, label=_coordinate_names(coordinate_names, 1)[0])
            axis.set_xlabel("z0")
            axis.set_ylabel("z1")
        axis.set_title("Final latent space")
        figure.tight_layout()
        self.writer.add_figure("final/latent_space", figure, step)
        plt.close(figure)

    def on_checkpoint(self, event: CheckpointEvent) -> None:
        self._checkpoint_count += 1
        prefix = f"training/{event.stage}"
        for name, value in event.metrics.items():
            if isinstance(value, (list, tuple)):
                labels = self.state_names if len(value) == len(self.state_names) else range(len(value))
                for label, scalar in zip(labels, value):
                    self.writer.add_scalar(f"{prefix}/{name}/{label}", float(scalar), event.step)
            else:
                self.writer.add_scalar(f"{prefix}/{name}", float(value), event.step)

        for name, representation in event.representations.items():
            tensor = representation.detach().float().cpu()
            self.writer.add_histogram(
                f"representations/{event.stage}/{name}", tensor, event.step
            )
            if event.step % self.embedding_every == 0 and tensor.ndim == 2:
                self.writer.add_embedding(
                    tensor[:1000],
                    global_step=event.step,
                    tag=f"representations/{event.stage}/{name}",
                )
        self.log_model_summary(event.modules, event.step)
        self.writer.flush()

    def on_sobol(self, record) -> None:
        """Write one named Sobol estimate produced by a training monitor."""
        step = int(record["step"])
        for output_name, output in record["outputs"].items():
            for metric in ("mean", "variance", "first_order", "total_order"):
                values = output[metric]["mean"]
                if metric in {"first_order", "total_order"}:
                    for coordinate, row in enumerate(values):
                        for factor_index, (factor, value) in enumerate(
                            zip(record["factor_names"], row)
                        ):
                            tag = f"sobol/{output_name}/{metric}/{coordinate}/{factor}"
                            self.writer.add_scalar(tag, float(value), step)
                            self.writer.add_scalar(
                                f"{tag}/ci95_low",
                                float(output[metric]["ci95"]["low"][coordinate][factor_index]),
                                step,
                            )
                            self.writer.add_scalar(
                                f"{tag}/ci95_high",
                                float(output[metric]["ci95"]["high"][coordinate][factor_index]),
                                step,
                            )
                else:
                    for coordinate, value in enumerate(values):
                        tag = f"sobol/{output_name}/{metric}/{coordinate}"
                        self.writer.add_scalar(tag, float(value), step)
                        self.writer.add_scalar(
                            f"{tag}/ci95_low",
                            float(output[metric]["ci95"]["low"][coordinate]),
                            step,
                        )
                        self.writer.add_scalar(
                            f"{tag}/ci95_high",
                            float(output[metric]["ci95"]["high"][coordinate]),
                            step,
                        )
            for metric in ("first_order", "total_order"):
                for factor, value in zip(
                    record["factor_names"], output["generalized"][metric]["mean"]
                ):
                    self.writer.add_scalar(
                        f"sobol/{output_name}/generalized_{metric}/{factor}",
                        float(value),
                        step,
                    )
            self._sobol_heatmap(
                output_name, output, step, "first_order", record["factor_names"]
            )
            self._sobol_heatmap(
                output_name, output, step, "total_order", record["factor_names"]
            )
        self.writer.flush()

    def on_gradients(self, record) -> None:
        """Write local Jacobian summaries and heatmaps."""
        step = int(record["step"])
        input_names = record["input_names"]
        for output_name, output in record["outputs"].items():
            for metric, matrix in output.items():
                matrix = np.asarray(matrix, dtype=float)
                for coordinate, row in enumerate(matrix):
                    for input_name, value in zip(input_names, row):
                        self.writer.add_scalar(
                            f"gradients/{output_name}/{metric}/{coordinate}/{input_name}",
                            float(value),
                            step,
                        )
            self._gradient_heatmap(output_name, output, input_names, step)
        self.writer.flush()

    def _gradient_heatmap(self, output_name, output, input_names, step):
        plt = _matplotlib()
        if plt is None:
            return
        matrix = np.asarray(output["mean_abs"], dtype=float)
        finite = matrix[np.isfinite(matrix)]
        if finite.size == 0:
            return
        figure, axis = plt.subplots(figsize=(max(6, 0.9 * len(input_names)), 3))
        image = axis.imshow(matrix, aspect="auto", vmin=0.0, cmap="viridis")
        axis.set_title(f"{output_name}: mean absolute input gradient")
        axis.set_xticks(range(len(input_names)), input_names, rotation=35, ha="right")
        axis.set_yticks(
            range(matrix.shape[0]),
            _coordinate_names(self.state_names, matrix.shape[0]),
        )
        axis.set_xlabel("input")
        axis.set_ylabel("output coordinate")
        figure.colorbar(image, ax=axis, label="mean |gradient|")
        figure.tight_layout()
        self.writer.add_figure(f"gradient_heatmap/{output_name}", figure, step)
        plt.close(figure)

    def _sobol_heatmap(self, output_name, output, step, metric, factor_names):
        plt = _matplotlib()
        if plt is None:
            return
        matrix = np.asarray(output[metric]["mean"], dtype=float)
        finite = matrix[np.isfinite(matrix)]
        if finite.size == 0:
            return
        if metric == "first_order":
            limit = max(1.0, float(np.max(np.abs(finite))))
            vmin, vmax, cmap = -limit, limit, "coolwarm"
        else:
            vmin, vmax, cmap = 0.0, 1.0, "viridis"
        figure, axis = plt.subplots(figsize=(6, 3))
        image = axis.imshow(matrix, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
        axis.set_title(f"{output_name}: {metric}")
        axis.set_xticks(range(len(factor_names)), factor_names, rotation=35, ha="right")
        axis.set_yticks(
            range(matrix.shape[0]),
            _coordinate_names(self.state_names, matrix.shape[0]),
        )
        axis.set_xlabel("factor")
        axis.set_ylabel("coordinate")
        figure.colorbar(image, ax=axis, label="Sobol index")
        figure.tight_layout()
        self.writer.add_figure(f"sobol_heatmap/{output_name}/{metric}", figure, step)
        plt.close(figure)

    def close(self) -> None:
        self.writer.close()


def _flatten_hparams(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for name, child in value.items():
            child_prefix = f"{prefix}.{name}" if prefix else str(name)
            result.update(_flatten_hparams(child, child_prefix))
    elif isinstance(value, (list, tuple)):
        result[prefix] = json.dumps(value, default=str)
    elif value is None:
        result[prefix] = "None"
    elif isinstance(value, (str, bool, int, float)):
        result[prefix] = value
    else:
        result[prefix] = str(value)
    return result


def _flatten_numeric(value, prefix=""):
    if prefix == "sobol" or prefix.startswith("sobol/"):
        return
    if prefix == "suivi" or prefix.startswith("suivi/"):
        return
    if prefix == "gradients" or prefix.startswith("gradients/"):
        return
    if isinstance(value, dict):
        for name, child in value.items():
            child_prefix = f"{prefix}/{name}" if prefix else str(name)
            yield from _flatten_numeric(child, child_prefix)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _flatten_numeric(child, f"{prefix}/{index}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if np.isfinite(value):
            yield prefix, float(value)


def _metadata_markdown(metadata):
    rows = ["| Field | Value |", "|---|---|"]
    for name, value in _flatten_hparams(metadata).items():
        text = str(value).replace("|", "\\|")
        if len(text) > 240:
            text = text[:237] + "..."
        rows.append(f"| `{name}` | `{text}` |")
    return "\n".join(rows)


def _final_metric_rows(result, state_names):
    """Normalize final result fields into rows suitable for Markdown tables."""
    rows = []
    state_names = tuple(state_names)
    for group, value in result.items():
        if group in {"seed", "suivi", "sobol", "gradients"}:
            continue
        if not isinstance(value, dict):
            value = {"value": value}
        for method, metric in value.items():
            if isinstance(metric, (list, tuple)):
                coordinates = state_names if len(metric) == len(state_names) else range(len(metric))
                for coordinate, scalar in zip(coordinates, metric):
                    if isinstance(scalar, (int, float)) and np.isfinite(scalar):
                        rows.append({
                            "group": group,
                            "method": method,
                            "coordinate": str(coordinate),
                            "value": float(scalar),
                        })
            elif isinstance(metric, (int, float)) and not isinstance(metric, bool):
                if np.isfinite(metric):
                    rows.append({
                        "group": group,
                        "method": method,
                        "coordinate": "—",
                        "value": float(metric),
                    })
    return rows


def _final_metrics_markdown(result, state_names):
    rows = [
        "| Groupe | Méthode | Coordonnée | Valeur |",
        "|---|---|---|---:|",
    ]
    for row in _final_metric_rows(result, state_names):
        rows.append(
            f"| {row['group']} | {row['method']} | {row['coordinate']} | "
            f"{row['value']:.6g} |"
        )
    return "\n".join(rows)


def _validation_summary_markdown(targets, predictions, coordinate_names):
    """Render coordinate-level validation errors as a Markdown table."""
    names = _coordinate_names(coordinate_names, targets.shape[1])
    rows = [
        "| Coordonnée | Cible (moy.) | Prédiction (moy.) | Biais | MAE | RMSE | R² | Corrélation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, name in enumerate(names):
        target = targets[:, index]
        prediction = predictions[:, index]
        residual = prediction - target
        target_mean = float(target.mean())
        prediction_mean = float(prediction.mean())
        mae = float(np.abs(residual).mean())
        rmse = float(np.sqrt(np.square(residual).mean()))
        variance = float(np.square(target - target_mean).sum())
        r2 = 1.0 - float(np.square(residual).sum()) / variance if variance > 0 else np.nan
        target_std = float(target.std())
        prediction_std = float(prediction.std())
        correlation = (
            float(np.corrcoef(target, prediction)[0, 1])
            if target_std > 0 and prediction_std > 0
            else np.nan
        )
        rows.append(
            "| {name} | {target_mean:.6g} | {prediction_mean:.6g} | "
            "{bias:.6g} | {mae:.6g} | {rmse:.6g} | {r2} | {correlation} |".format(
                name=name,
                target_mean=target_mean,
                prediction_mean=prediction_mean,
                bias=float(residual.mean()),
                mae=mae,
                rmse=rmse,
                r2=_format_optional_metric(r2),
                correlation=_format_optional_metric(correlation),
            )
        )
    return "\n".join(rows)


def _latent_summary_markdown(latent):
    """Render per-dimension latent statistics as a Markdown table."""
    rows = [
        "| Dimension latente | Moyenne | Écart-type | Min | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for index in range(latent.shape[1]):
        values = latent[:, index]
        rows.append(
            f"| z{index} | {values.mean():.6g} | {values.std():.6g} | "
            f"{values.min():.6g} | {values.max():.6g} |"
        )
    return "\n".join(rows)


def _format_optional_metric(value):
    return f"{value:.6g}" if np.isfinite(value) else "—"


def _tag_name(name):
    return name.replace(".", "/")


def _as_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _coordinate_names(names, size):
    names = tuple(names)
    return names if len(names) == size else tuple(f"z{index}" for index in range(size))


def _matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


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
