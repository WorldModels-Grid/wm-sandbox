from scheduler.database import JobDatabase
from scheduler.executor import normalize_command


def test_scheduler_database_persists_job_lifecycle(tmp_path):
    database = JobDatabase(tmp_path / "scheduler.db")
    job_id = database.submit(
        command=["example.py", "--seed", "1"],
        cwd=tmp_path,
        env={},
        name="example",
        priority=3,
        cpus=2,
        ram_mb=128,
        gpu="none",
        log_path=tmp_path / "job.log",
    )

    assert database.get(job_id).status == "pending"
    database.mark_running(job_id, 1234, None)
    assert database.get(job_id).status == "running"
    database.finish(job_id, 0)
    job = database.get(job_id)
    assert job.status == "completed"
    assert job.return_code == 0


def test_scheduler_can_cancel_pending_job(tmp_path):
    database = JobDatabase(tmp_path / "scheduler.db")
    job_id = database.submit(
        command=["example.py"],
        cwd=tmp_path,
        env={},
        name="example",
        priority=0,
        cpus=1,
        ram_mb=0,
        gpu="none",
        log_path=tmp_path / "job.log",
    )

    assert database.cancel(job_id).status == "cancelled"


def test_python_script_commands_are_normalized():
    command = normalize_command(("experiments/run.py", "--usecase", "pendulum"))
    assert command[0].endswith("python")
    assert command[1:] == ("experiments/run.py", "--usecase", "pendulum")


def test_shutdown_request_is_persistent(tmp_path):
    database = JobDatabase(tmp_path / "scheduler.db")
    database.request_shutdown(7.5)
    assert database.shutdown_request() == 7.5
    database.clear_shutdown()
    assert database.shutdown_request() is None
