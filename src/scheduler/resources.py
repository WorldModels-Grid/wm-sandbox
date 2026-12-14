"""Local CPU, RAM and GPU resource discovery and reservations."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    free_mb: int
    total_mb: int


class ResourceManager:
    def __init__(self):
        self.cpu_total = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.visible_gpu_tokens = (
            [token.strip() for token in visible.split(",") if token.strip()]
            if visible is not None
            else None
        )
        self.reserved_cpus = 0
        self.reserved_ram_mb = 0
        self.reserved_gpus: set[int] = set()

    def gpus(self) -> list[GPU]:
        try:
            import torch

            result = []
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Can't initialize NVML")
                device_count = torch.cuda.device_count()
            for index in range(device_count):
                free, total = torch.cuda.mem_get_info(index)
                result.append(
                    GPU(
                        index=index,
                        name=torch.cuda.get_device_name(index),
                        free_mb=int(free / 2**20),
                        total_mb=int(total / 2**20),
                    )
                )
            return result
        except (ImportError, RuntimeError):
            return []

    def ram_available_mb(self) -> int:
        return int(psutil.virtual_memory().available / 2**20)

    def gpu_token(self, logical_index: int) -> str:
        """Map a scheduler-visible CUDA index back to the process environment."""
        if self.visible_gpu_tokens is None:
            return str(logical_index)
        return self.visible_gpu_tokens[logical_index]

    def allocate(self, job) -> int | None | bool:
        if job.cpus < 1 or self.reserved_cpus + job.cpus > self.cpu_total:
            return False
        if job.ram_mb > 0 and self.reserved_ram_mb + job.ram_mb > self.ram_available_mb():
            return False

        gpu_id = None
        if job.gpu not in {"none", "any"}:
            try:
                requested = int(job.gpu)
            except ValueError:
                return False
            if requested not in {gpu.index for gpu in self.gpus()}:
                return False
            if requested in self.reserved_gpus:
                return False
            gpu_id = requested
        elif job.gpu == "any":
            available = [gpu.index for gpu in self.gpus() if gpu.index not in self.reserved_gpus]
            if not available:
                return False
            gpu_id = available[0]

        self.reserved_cpus += job.cpus
        self.reserved_ram_mb += job.ram_mb
        if gpu_id is not None:
            self.reserved_gpus.add(gpu_id)
        return gpu_id

    def release(self, job, gpu_id: int | None) -> None:
        self.reserved_cpus = max(0, self.reserved_cpus - job.cpus)
        self.reserved_ram_mb = max(0, self.reserved_ram_mb - job.ram_mb)
        if gpu_id is not None:
            self.reserved_gpus.discard(gpu_id)

    def snapshot(self) -> dict:
        return {
            "cpu_total": self.cpu_total,
            "cpu_reserved": self.reserved_cpus,
            "cpu_available": max(0, self.cpu_total - self.reserved_cpus),
            "ram_available_mb": self.ram_available_mb(),
            "ram_reserved_mb": self.reserved_ram_mb,
            "gpus": [
                {
                    "index": gpu.index,
                    "name": gpu.name,
                    "free_mb": gpu.free_mb,
                    "total_mb": gpu.total_mb,
                    "reserved": gpu.index in self.reserved_gpus,
                }
                for gpu in self.gpus()
            ],
        }
