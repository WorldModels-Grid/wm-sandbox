"""Foreground scheduler loop for local experiment jobs."""
from __future__ import annotations

import fcntl
import signal
import time
from dataclasses import dataclass
from pathlib import Path

from . import executor
from .database import JobDatabase
from .resources import ResourceManager


@dataclass
class Running:
    job: object
    process: object
    stream: object
    gpu_id: int | None


class Scheduler:
    def __init__(self, database: JobDatabase, poll_seconds: float = 1.0):
        self.database = database
        self.poll_seconds = poll_seconds
        self.resources = ResourceManager()
        self.running: dict[int, Running] = {}

    def recover_interrupted(self) -> None:
        """Mark old jobs failed before starting a new scheduler loop."""
        for job in self.database.recover_running():
            if job.pid:
                executor.terminate(job.pid)

    def run(self, once: bool = False) -> None:
        lock_path = self.database.path.with_suffix(self.database.path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_stream = lock_path.open("w")
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_stream.close()
            raise RuntimeError(f"another scheduler is already running: {lock_path}") from exc
        try:
            # A request left by a previous, already stopped scheduler is stale.
            self.database.clear_shutdown()
            self.recover_interrupted()
            while True:
                self._reap_finished()
                self._honor_cancellations()
                grace = self.database.shutdown_request()
                if grace is not None:
                    self.shutdown(grace)
                    return
                started = self._start_ready_jobs()
                if once and not self.running:
                    pending = self.database.pending()
                    if not pending:
                        return
                    if started == 0:
                        raise RuntimeError(
                            "pending jobs cannot be scheduled with the available resources"
                        )
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            self.stop()
            raise
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
            lock_stream.close()

    def shutdown(self, grace_seconds: float) -> None:
        """Stop accepting work and terminate active jobs with a grace period."""
        self.database.cancel_pending()
        self.database.request_cancel_running()
        for running in self.running.values():
            executor.send_signal(running.process, signal.SIGTERM)

        deadline = time.monotonic() + max(0.0, grace_seconds)
        while self.running and time.monotonic() < deadline:
            self._reap_finished()
            if self.running:
                time.sleep(0.1)

        for running in list(self.running.values()):
            executor.kill(running.process)
        while self.running:
            self._reap_finished()
            if self.running:
                time.sleep(0.05)
        self.database.clear_shutdown()

    def stop(self) -> None:
        for running in list(self.running.values()):
            executor.terminate(running.process)
            running.stream.close()
            self.database.finish(running.job.id, -15, "scheduler stopped")
            self.resources.release(running.job, running.gpu_id)
        self.running.clear()

    def _start_ready_jobs(self) -> int:
        started = 0
        for job in self.database.pending():
            allocation = self.resources.allocate(job)
            if allocation is False:
                continue
            gpu_id = allocation
            try:
                gpu_token = (
                    self.resources.gpu_token(gpu_id)
                    if gpu_id is not None
                    else None
                )
                process, stream = executor.start(job, gpu_id, gpu_token)
                self.database.mark_running(job.id, process.pid, gpu_id)
            except Exception as exc:
                self.resources.release(job, gpu_id)
                self.database.finish(job.id, -1, str(exc))
                continue
            self.running[job.id] = Running(job, process, stream, gpu_id)
            started += 1
        return started

    def _reap_finished(self) -> None:
        for job_id, running in list(self.running.items()):
            return_code = running.process.poll()
            if return_code is None:
                continue
            running.stream.close()
            self.database.finish(job_id, return_code)
            self.resources.release(running.job, running.gpu_id)
            del self.running[job_id]

    def _honor_cancellations(self) -> None:
        for job_id, running in list(self.running.items()):
            job = self.database.get(job_id)
            if job and job.cancel_requested and running.process.poll() is None:
                executor.terminate(running.process)
