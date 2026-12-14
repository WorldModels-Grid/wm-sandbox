"""SQLite control plane for the local experiment scheduler."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


TERMINAL_STATES = {"completed", "failed", "cancelled"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class Job:
    id: int
    command: tuple[str, ...]
    cwd: str
    env: dict[str, str]
    name: str
    priority: int
    cpus: int
    ram_mb: int
    gpu: str
    status: str
    submitted_at: str
    started_at: str | None
    finished_at: str | None
    pid: int | None
    gpu_id: int | None
    return_code: int | None
    log_path: str
    error: str | None
    cancel_requested: bool


class JobDatabase:
    """Persistent job metadata; tensors and logs are deliberately not stored here."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _initialize(self):
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command_json TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    env_json TEXT NOT NULL,
                    name TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    cpus INTEGER NOT NULL DEFAULT 1,
                    ram_mb INTEGER NOT NULL DEFAULT 0,
                    gpu TEXT NOT NULL DEFAULT 'any',
                    status TEXT NOT NULL DEFAULT 'pending',
                    submitted_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    pid INTEGER,
                    gpu_id INTEGER,
                    return_code INTEGER,
                    log_path TEXT NOT NULL,
                    error TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS jobs_pending_order
                    ON jobs(status, priority DESC, id ASC);
                CREATE INDEX IF NOT EXISTS jobs_status
                    ON jobs(status);
                CREATE TABLE IF NOT EXISTS scheduler_control (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def submit(
        self,
        command: list[str] | tuple[str, ...],
        cwd: str | Path,
        env: dict[str, str] | None,
        name: str,
        priority: int,
        cpus: int,
        ram_mb: int,
        gpu: str,
        log_path: str | Path,
    ) -> int:
        submitted_at = _now()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO jobs (
                    command_json, cwd, env_json, name, priority, cpus, ram_mb,
                    gpu, status, submitted_at, log_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    json.dumps(list(command)),
                    str(Path(cwd).resolve()),
                    json.dumps(env or {}, sort_keys=True),
                    name,
                    priority,
                    cpus,
                    ram_mb,
                    gpu,
                    submitted_at,
                    str(log_path),
                ),
            )
            return int(cursor.lastrowid)

    def get(self, job_id: int) -> Job | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _job(row) if row else None

    def pending(self) -> list[Job]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'pending' AND cancel_requested = 0
                ORDER BY priority DESC, id ASC
                """
            ).fetchall()
        return [_job(row) for row in rows]

    def running(self) -> list[Job]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE status = 'running' ORDER BY id"
            ).fetchall()
        return [_job(row) for row in rows]

    def list(self, status: str | None = None, limit: int = 50) -> list[Job]:
        with self._connect() as connection:
            if status:
                rows = connection.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_job(row) for row in rows]

    def mark_running(self, job_id: int, pid: int, gpu_id: int | None) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'running', started_at = ?, pid = ?, gpu_id = ?
                WHERE id = ? AND status = 'pending'
                """,
                (_now(), pid, gpu_id, job_id),
            )

    def set_log_path(self, job_id: int, log_path: str | Path) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET log_path = ? WHERE id = ?",
                (str(log_path), job_id),
            )

    def finish(self, job_id: int, return_code: int, error: str | None = None) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            status = "cancelled" if row and row[0] else (
                "completed" if return_code == 0 else "failed"
            )
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, finished_at = ?, return_code = ?, error = ?, pid = NULL
                WHERE id = ?
                """,
                (status, _now(), return_code, error, job_id),
            )

    def cancel(self, job_id: int) -> Job | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            if row[0] == "pending":
                connection.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?",
                    (_now(), job_id),
                )
            elif row[0] == "running":
                connection.execute(
                    "UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,)
                )
        return self.get(job_id)

    def cancel_pending(self) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'cancelled', finished_at = ?, cancel_requested = 1
                WHERE status = 'pending'
                """,
                (_now(),),
            )
            return cursor.rowcount

    def request_cancel_running(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET cancel_requested = 1 WHERE status = 'running'"
            )

    def request_shutdown(self, grace_seconds: float) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO scheduler_control(key, value) VALUES ('shutdown', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(max(0.0, grace_seconds)),),
            )

    def shutdown_request(self) -> float | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM scheduler_control WHERE key = 'shutdown'"
            ).fetchone()
        return float(row[0]) if row else None

    def clear_shutdown(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM scheduler_control WHERE key = 'shutdown'"
            )

    def recover_running(self) -> list[Job]:
        """Mark jobs from a previous scheduler process as interrupted."""
        jobs = self.running()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'failed', finished_at = ?,
                    error = 'scheduler stopped before job completion', pid = NULL
                WHERE status = 'running'
                """,
                (_now(),),
            )
        return jobs

    def maintenance(self, older_than_days: int = 90, vacuum: bool = False) -> int:
        """Prune terminal metadata and compact the SQLite journal/database."""
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=older_than_days)
        ).isoformat().replace("+00:00", "Z")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT log_path FROM jobs
                WHERE status IN ('completed', 'failed', 'cancelled')
                  AND finished_at IS NOT NULL
                  AND finished_at < ?
                """,
                (cutoff,),
            ).fetchall()
            connection.execute(
                """
                DELETE FROM jobs
                WHERE status IN ('completed', 'failed', 'cancelled')
                  AND finished_at IS NOT NULL
                  AND finished_at < ?
                """,
                (cutoff,),
            )
            connection.commit()
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if vacuum:
                connection.execute("VACUUM")
        for row in rows:
            Path(row["log_path"]).unlink(missing_ok=True)
        return len(rows)

    def size_bytes(self) -> int:
        return sum(
            path.stat().st_size
            for path in (
                self.path,
                Path(f"{self.path}-wal"),
                Path(f"{self.path}-shm"),
            )
            if path.exists()
        )


def _job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        command=tuple(json.loads(row["command_json"])),
        cwd=row["cwd"],
        env=json.loads(row["env_json"]),
        name=row["name"],
        priority=row["priority"],
        cpus=row["cpus"],
        ram_mb=row["ram_mb"],
        gpu=row["gpu"],
        status=row["status"],
        submitted_at=row["submitted_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        pid=row["pid"],
        gpu_id=row["gpu_id"],
        return_code=row["return_code"],
        log_path=row["log_path"],
        error=row["error"],
        cancel_requested=bool(row["cancel_requested"]),
    )
