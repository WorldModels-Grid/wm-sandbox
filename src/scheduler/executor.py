"""Subprocess lifecycle and log handling for scheduled jobs."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path


def normalize_command(command: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Allow ``scheduler submit script.py ...`` as shorthand for Python."""
    command = tuple(command)
    if command and command[0].endswith(".py"):
        return (sys.executable, *command)
    return command


def start(job, gpu_id: int | None, gpu_token: str | None = None):
    log_path = Path(job.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(job.env)
    if job.gpu == "none":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_id is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu_token or str(gpu_id)
    stream = log_path.open("a", encoding="utf-8", buffering=1)
    try:
        process = subprocess.Popen(
            normalize_command(job.command),
            cwd=job.cwd,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
    except Exception:
        stream.close()
        raise
    return process, stream


def terminate(process_or_pid, grace_seconds: float = 3.0) -> None:
    send_signal(process_or_pid, signal.SIGTERM)
    if hasattr(process_or_pid, "wait"):
        try:
            process_or_pid.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            kill(process_or_pid)


def send_signal(process_or_pid, signum) -> None:
    pid = process_or_pid.pid if hasattr(process_or_pid, "pid") else process_or_pid
    if pid is None:
        return
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        return
    except AttributeError:
        os.kill(pid, signum)


def kill(process_or_pid) -> None:
    send_signal(process_or_pid, signal.SIGKILL)
