"""Device selection shared by experiment runners."""
from __future__ import annotations

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``, ``cpu`` or ``cuda`` to an available Torch device.

    ``auto`` prefers CUDA when it is available. An explicit ``cuda`` request
    fails with a helpful error instead of silently falling back to the CPU.
    """
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unknown device {requested!r}; expected auto, cpu, or cuda")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available. Check the NVIDIA driver "
            "and the PyTorch installation, or use --device cpu."
        )
    return torch.device(requested)
