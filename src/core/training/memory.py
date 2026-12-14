"""Process and CUDA memory snapshots for training checkpoints."""
from __future__ import annotations

import gc
from pathlib import Path

import torch


def _rss_bytes() -> int | None:
    """Return current resident memory on Linux without another dependency."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return None


def reset_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak counters at the beginning of a seed."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def snapshot(device: torch.device) -> dict[str, float]:
    """Return JSON- and TensorBoard-friendly memory metrics in MiB."""
    metrics = {}
    rss = _rss_bytes()
    if rss is not None:
        metrics["ram_rss_mb"] = rss / 2**20
    if device.type == "cuda":
        metrics.update(
            gpu_allocated_mb=torch.cuda.memory_allocated(device) / 2**20,
            gpu_reserved_mb=torch.cuda.memory_reserved(device) / 2**20,
            gpu_peak_allocated_mb=torch.cuda.max_memory_allocated(device) / 2**20,
            gpu_peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 2**20,
        )
    return metrics


def release(device: torch.device) -> None:
    """Release unreachable Python objects and unused CUDA allocator blocks."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
