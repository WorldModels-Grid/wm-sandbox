# Local experiment scheduler

The repository contains a small local scheduler for running experiments one at
a time or across the GPUs visible to a host. It is deliberately self-contained:
it does not require Slurm, Flux, Redis, or another external service.

The scheduler is a control plane. It stores job metadata in SQLite, reserves
local resources, launches subprocesses, and manages their logs. It never stores
simulation tensors in the database.

## Architecture

```text
CLI
 │
 ▼
SQLite control plane  ── job states, priorities, resource requests, PIDs
 │
 ▼
Scheduler loop
 ├── CPU/RAM reservations
 ├── exclusive GPU reservations
 └── subprocess lifecycle
      ├── simulation / data generation
      └── PyTorch training
```

The current implementation runs all subprocesses on the same host as the
scheduler. CPU simulation and GPU training therefore remain inside the command
submitted by the user. A future streaming mode can connect CPU producers and a
GPU learner through a bounded in-memory transport; the scheduler does not yet
implement that data-plane transport.

The components are:

| Component | Role |
| --- | --- |
| `scheduler.py` | command-line entry point |
| `src/scheduler/database.py` | SQLite job metadata and state transitions |
| `src/scheduler/resources.py` | CPU, RAM, and CUDA resource discovery and reservations |
| `src/scheduler/executor.py` | subprocess creation, environment, logs, and signals |
| `src/scheduler/service.py` | persistent scheduling loop |
| `src/scheduler/cli.py` | command parsing |

SQLite is configured in WAL mode and contains only control metadata. Logs are
written under `artifacts/scheduler/jobs/`, while experiment outputs remain in
the usual `artifacts/<usecase>/` directories.

## Start the scheduler

From the repository root, start the scheduler in a terminal:

```bash
uv run python scheduler.py start
```

The scheduler stays in the foreground and polls the queue every second. A
shorter interval can be selected with:

```bash
uv run python scheduler.py start --poll 0.5
```

For batch usage, `--once` drains the queue and exits when no pending or running
jobs remain:

```bash
uv run python scheduler.py start --once
```

Only one scheduler loop can run for a given database. A lock file prevents two
instances from launching the same pending job.

## Submit jobs

Scheduler options come before `--`; everything after `--` is the command to
execute. A Python script can also be submitted without explicitly writing the
Python executable, but using `uv run python` makes the environment explicit.

```bash
uv run python scheduler.py submit --gpu 0 --cpus 4 -- \
  uv run python experiments/run.py \
  --usecase pendulum \
  --encoder mlp \
  --regularizer sigreg \
  --seeds 0
```

The command prints the new `JOB_ID`. The scheduler records:

- command and working directory;
- optional environment overrides (`--env KEY=VALUE`);
- priority (`--priority`, higher values first);
- requested CPU count (`--cpus`);
- requested RAM reservation (`--ram-mb`);
- requested GPU (`--gpu`);
- log path and process ID.

CPU-only jobs must explicitly opt out of GPU reservation:

```bash
uv run python scheduler.py submit --gpu none --cpus 2 -- \
  uv run python experiments/screen.py --usecase pendulum
```

The default `--gpu any` waits until a visible GPU is available. A numeric
value reserves a specific scheduler-visible GPU.

## GPU selection

The scheduler sees the GPUs exposed by `CUDA_VISIBLE_DEVICES`. If it is not
set, GPU indices normally match the host indices reported by `nvidia-smi`:

```bash
nvidia-smi
uv run python scheduler.py resources
```

To expose only physical GPU `2` to the scheduler:

```bash
CUDA_VISIBLE_DEVICES=2 uv run python scheduler.py start
```

That physical GPU is then logical GPU `0` inside the scheduler. Submit jobs
with `--gpu 0`; the original physical mapping is preserved for the child
process:

```bash
uv run python scheduler.py submit --gpu 0 -- \
  uv run python experiments/run.py \
  --usecase pendulum --encoder mlp --device cuda --seeds 0
```

GPU reservations are exclusive between jobs managed by the same scheduler.
They do not prevent unrelated processes launched outside the scheduler from
using the device.

## Inspect jobs and resources

List recent jobs:

```bash
uv run python scheduler.py jobs
uv run python scheduler.py jobs --status running
uv run python scheduler.py jobs --status completed
```

The first column is the `JOB_ID`. The states are:

```text
pending      waiting for resources
running      subprocess is active
completed    subprocess returned code 0
failed       subprocess returned a non-zero code or was interrupted
cancelled    cancellation or shutdown was requested
```

Inspect CPU, RAM, and visible GPUs:

```bash
uv run python scheduler.py resources
```

Each job has a separate log:

```bash
tail -f artifacts/scheduler/jobs/job_<JOB_ID>.log
```

Experiment checkpoints, TensorBoard files, and summaries are written by the
experiment itself under `artifacts/<usecase>/`.

## Cancellation and shutdown

Cancel one job:

```bash
uv run python scheduler.py cancel JOB_ID
```

This leaves the scheduler running and affects only the selected job.

Stop the scheduler and all its work:

```bash
uv run python scheduler.py shutdown --grace-seconds 10
```

Shutdown performs the following sequence:

1. cancel pending jobs;
2. stop accepting new jobs;
3. send `SIGTERM` to running job process groups;
4. wait for the grace period;
5. send `SIGKILL` to jobs that are still alive;
6. record the final states in SQLite and exit the scheduler loop.

`Ctrl+C` also stops a foreground scheduler. The explicit `shutdown` command is
preferred when the scheduler runs in another terminal. A job cancellation does
not stop the scheduler itself.

## Database and maintenance

The default database is:

```text
artifacts/scheduler.db
```

The scheduler uses SQLite WAL mode and writes only job metadata. To prevent
unbounded growth, completed, failed, and cancelled jobs older than 90 days can
be removed together with their scheduler logs:

```bash
uv run python scheduler.py maintenance --older-than-days 90
```

Add `--vacuum` during a maintenance window to compact the database:

```bash
uv run python scheduler.py maintenance \
  --older-than-days 90 \
  --vacuum
```

Do not run maintenance concurrently with the scheduler. The database, WAL,
and shared-memory files are ignored by Git.

## Troubleshooting

If a job remains `pending`, inspect:

```bash
uv run python scheduler.py resources
```

Typical causes are:

- requesting a GPU when no GPU is visible;
- requesting a specific GPU index that does not exist;
- requesting more CPUs than are available;
- requesting more RAM than the current reservation allows;
- another scheduler already holding the database lock.

If a job is `failed`, inspect its scheduler log first. The scheduler stores the
return code and error metadata in SQLite, while the experiment stores its own
diagnostic artifacts separately.
