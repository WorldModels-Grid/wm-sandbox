import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))

from tracking import (
    TensorBoardObserver,
    _final_metrics_markdown,
    _final_metric_rows,
    _latent_summary_markdown,
    _validation_summary_markdown,
)


def test_final_metrics_are_rendered_as_coordinate_labeled_table():
    result = {
        "seed": 0,
        "risque_relatif": {"method": [0.2, 0.4]},
        "effondrement": {"r2_readout": [0.8, 0.9]},
        "sobol": [{"step": 1}],
    }

    rows = _final_metric_rows(result, ("theta", "omega"))
    table = _final_metrics_markdown(result, ("theta", "omega"))

    assert len(rows) == 4
    assert "| risque_relatif | method | theta | 0.2 |" in table
    assert "| effondrement | r2_readout | omega | 0.9 |" in table
    assert "sobol" not in table


def test_validation_results_are_rendered_as_tables_without_figures(monkeypatch):
    class FakeWriter:
        def __init__(self, log_dir):
            self.text = {}
            self.figures = []

        def add_text(self, tag, value, global_step):
            self.text[tag] = value

        def add_figure(self, *args, **kwargs):
            self.figures.append(args[0])

        def flush(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr("tracking.SummaryWriter", FakeWriter)
    observer = TensorBoardObserver("unused", state_names=("theta", "omega"))
    observer.log_validation_summary(
        np.array([[1.0, 2.0], [2.0, 4.0]]),
        np.array([[1.5, 1.0], [2.5, 5.0]]),
        latent=np.array([[0.0, 1.0], [2.0, 3.0]]),
    )

    assert set(observer.writer.text) == {
        "final/validation_summary",
        "final/latent_summary",
    }
    assert observer.writer.figures == ["final/latent_space"]
    assert "| theta |" in observer.writer.text["final/validation_summary"]
    assert "| z1 |" in observer.writer.text["final/latent_summary"]


def test_validation_table_helpers_report_prediction_errors():
    targets = np.array([[0.0], [1.0], [2.0]])
    predictions = np.array([[0.0], [2.0], [2.0]])

    table = _validation_summary_markdown(targets, predictions, ("x",))
    latent = _latent_summary_markdown(np.array([[1.0], [3.0]]))

    assert "| x | 1 | 1.33333 | 0.333333 | 0.333333 | 0.57735 |" in table
    assert "| z0 | 2 | 1 | 1 | 3 |" in latent
