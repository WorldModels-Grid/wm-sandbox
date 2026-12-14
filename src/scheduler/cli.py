"""Command-line interface for the local scheduler."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .database import JobDatabase
from .resources import ResourceManager
from .service import Scheduler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "artifacts" / "scheduler.db"
DEFAULT_LOG_DIR = ROOT / "artifacts" / "scheduler" / "jobs"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="action", required=True)

    submit = sub.add_parser("submit", help="submit a command")
    submit.add_argument("--name", default=None)
    submit.add_argument("--priority", type=int, default=0)
    submit.add_argument("--cpus", type=int, default=1)
    submit.add_argument("--ram-mb", type=int, default=0)
    submit.add_argument(
        "--gpu",
        default="any",
        help="GPU index, any, or none (default: any)",
    )
    submit.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    submit.add_argument("command", nargs=argparse.REMAINDER)

    jobs = sub.add_parser("jobs", help="list jobs")
    jobs.add_argument("--status")
    jobs.add_argument("--limit", type=int, default=50)

    sub.add_parser("resources", help="show local resources")

    cancel = sub.add_parser("cancel", help="cancel a job")
    cancel.add_argument("job_id", type=int)

    start = sub.add_parser("start", help="run the scheduler loop")
    start.add_argument("--poll", type=float, default=1.0)
    start.add_argument("--once", action="store_true")

    maintenance = sub.add_parser("maintenance", help="prune old jobs and logs")
    maintenance.add_argument("--older-than-days", type=int, default=90)
    maintenance.add_argument("--vacuum", action="store_true")

    shutdown = sub.add_parser("shutdown", help="stop the scheduler and active jobs")
    shutdown.add_argument("--grace-seconds", type=float, default=10.0)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    database = JobDatabase(args.db)

    if args.action == "submit":
        command = list(args.command)
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            raise SystemExit("submit requires a command; use -- before command arguments")
        env = _parse_env(args.env)
        name = args.name or Path(command[0]).name
        job_id = database.submit(
            command=command,
            cwd=Path.cwd(),
            env=env,
            name=name,
            priority=args.priority,
            cpus=args.cpus,
            ram_mb=args.ram_mb,
            gpu=args.gpu,
            log_path=DEFAULT_LOG_DIR / f"pending_{uuid.uuid4().hex}.log",
        )
        database.set_log_path(job_id, DEFAULT_LOG_DIR / f"job_{job_id}.log")
        print(job_id)
        return 0

    if args.action == "jobs":
        for job in database.list(args.status, args.limit):
            print(
                f"{job.id:5d} {job.status:10s} priority={job.priority:3d} "
                f"gpu={job.gpu:4s} cpus={job.cpus:2d} {job.name}"
            )
        return 0

    if args.action == "resources":
        print(json.dumps(ResourceManager().snapshot(), indent=2))
        return 0

    if args.action == "cancel":
        job = database.cancel(args.job_id)
        if job is None:
            print(f"unknown job: {args.job_id}", file=sys.stderr)
            return 1
        print(f"{job.id}: cancellation requested")
        return 0

    if args.action == "start":
        try:
            Scheduler(database, poll_seconds=max(0.1, args.poll)).run(once=args.once)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.action == "maintenance":
        deleted = database.maintenance(args.older_than_days, args.vacuum)
        print(f"deleted_jobs={deleted} database_mb={database.size_bytes() / 2**20:.2f}")
        return 0

    if args.action == "shutdown":
        database.cancel_pending()
        database.request_cancel_running()
        database.request_shutdown(args.grace_seconds)
        print("shutdown requested; pending jobs cancelled")
        return 0

    return 2


def _parse_env(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"invalid --env value: {value!r}; expected KEY=VALUE")
        key, env_value = value.split("=", 1)
        result[key] = env_value
    return result
