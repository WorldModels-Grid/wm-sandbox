"""Sobol design, estimators, named problems, and legacy compatibility."""

from .problem import SobolProblem
from .estimators import estimate_problem
from .design import SobolDesign, SobolSample
from .monitor import SobolMonitor, SobolRecord
from .gradients import GradientMonitor, GradientRecord, estimate_gradients
from .legacy import run_sobol_study

__all__ = [
    "SobolDesign",
    "SobolSample",
    "SobolProblem",
    "SobolMonitor",
    "SobolRecord",
    "GradientMonitor",
    "GradientRecord",
    "estimate_gradients",
    "estimate_problem",
    "run_sobol_study",
]
