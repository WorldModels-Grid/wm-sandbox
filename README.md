<p align="center">
  <img src="docs/wm-sandbox.jpeg" alt="World Models Sandbox" width="360">
</p>

<h1 align="center">Individual Counterfactuals with a JEPA</h1>

<p align="center">
  A reusable research sandbox for counterfactual world models.
</p>

<p align="center">
  <a href="https://worldmodels-grid.github.io/wm-sandbox/">Documentation</a>
  ·
  <a href="https://github.com/WorldModels-Grid/wm-sandbox/actions">GitHub Actions</a>
</p>

[![Documentation](https://img.shields.io/badge/docs-online-76c7dc)](https://worldmodels-grid.github.io/wm-sandbox/)
[![Docs build](https://github.com/WorldModels-Grid/wm-sandbox/actions/workflows/docs.yml/badge.svg)](https://github.com/WorldModels-Grid/wm-sandbox/actions/workflows/docs.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-17324f)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-f2c85b.svg)](LICENSE)

## Overview

Independent implementation of the counterfactual rule proposed by
[Randall Balestriero, Yann LeCun, and Kerda Varaku](https://arxiv.org/abs/2611.24778):

$\mathrm{cf} = \mathrm{observation} + \mu(z, a_{\mathrm{alternative}}) - \mu(z, a_{\mathrm{factual}})$

This repository is a reusable research sandbox rather than a pendulum-specific
application. The `core` package implements the counterfactual rule
independently of any world; pendulum and boat are reference use cases used to
exercise the same interfaces. The paper uses pretrained and frozen encoders;
training an MLP encoder with SIGReg or VICReg is therefore an experimental
extension.

## Installation (uv)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following at the project root:

    uv sync

This creates `.venv`, installs the project and its dependencies, and uses the versions locked in `uv.lock` (Python 3.12 or newer; uv can download Python if needed).
On Linux x86_64, the default `torch` package includes CUDA, so the download can be large.

After changing `pyproject.toml`, regenerate the lockfile and environment with:

    uv lock
    uv sync

## Running the project

    uv run pytest -q

### Simulator screenings

Screenings evaluate the simulator without training an encoder or predictor.
They enumerate the factors declared in the selected YAML file and measure the
exact-mean counterfactual correction:

    uv run python experiments/screen.py --usecase pendulum        # pendulum simulator screening
    uv run python experiments/screen.py --usecase boat            # boat simulator screening

The default grids are defined under `screening` in
`configs/config_pendulum.yaml` and `configs/config_boat.yaml`. A smaller run
is useful for checking a new use case or configuration:

    uv run python experiments/screen.py --usecase boat \
      --eval-parents 20 --eval-disturbances 32

To monitor a quantitative parameter study incrementally, run the batched Sobol
screening:

    uv run python experiments/screen.py --usecase pendulum --sobol
    uv run python experiments/screen.py --usecase boat --sobol

The study writes cumulative and per-batch means, variances, first-order Sobol
indices, and total-order Sobol indices to `screen.json`. TensorBoard events are
written alongside the run by default:

    uv run tensorboard --logdir artifacts/pendulum/screening

Use `--sobol-batches` and `--sobol-batch-size` to make the update frequency
more suitable for a quick test, for example:

    uv run python experiments/screen.py --usecase pendulum --sobol \
      --sobol-batches 4 --sobol-batch-size 16

Sobol factors are quantitative intervals configured under `screening.sobol`.
Categorical factors such as the simulator `law` are held fixed and reported in
`excluded_factors`; they are not encoded as numeric Sobol variables.

To monitor the learned pendulum during training with one fixed replicated
quasi-random design, enable `monitoring.sobol` in
`configs/config_pendulum.yaml`, then run the learned experiment normally:

    uv run python experiments/run.py --usecase pendulum --encoder mlp --seeds 0

The monitor writes checkpoint estimates to TensorBoard and to
`artifacts/pendulum/runs/<run_id>/sobol/seed_<seed>.json`. The final
seed-aggregated estimates are included in `summary.json`.

## Documentation

The complete documentation is available online at
<https://worldmodels-grid.github.io/wm-sandbox/>.

The [learning modes](docs/training.md) describe the available offline
workflow and the planned online loop. The [sensitivity monitoring guide](docs/sensitivity.md)
explains how to follow Sobol indices and gradients during pendulum training,
and how to screen simulator parameters for both use cases.

The generic pipeline, terminology, evaluation protocol, and artifact format
are described in [docs/pipeline.md](docs/pipeline.md).

That page also documents the SIGReg and VICReg objectives, their configuration,
and their implementation in the core training code.

The mathematical formulation of individual counterfactuals is described in
[docs/counterfactual.md](docs/counterfactual.md).

The use-case-specific documentation is kept separately:

- [Pendulum](docs/usecases/pendulum.md): dynamics, perturbation laws, RK4,
  and reference results;
- [Boat](docs/usecases/boat.md): hidden current, memory, spatial rotation,
  walls, and history.

To preview the documentation locally:

    uv sync --group docs
    uv run mkdocs build --strict
    uv run mkdocs serve --dev-addr 127.0.0.1:8001

Then open <http://127.0.0.1:8001/>. The server reloads automatically when a
Markdown file changes.

## Learned experiments

The learned experiment commands are:

    uv run python experiments/run.py --usecase pendulum                  # default config (identity)
    uv run python experiments/run.py --usecase pendulum --encoder mlp    # JEPA + SIGReg
    uv run python experiments/run.py --usecase pendulum --encoder mlp --regularizer none
    uv run python experiments/run.py --usecase boat --encoder identity   # boat use case
    uv run python experiments/run.py --usecase boat --encoder mlp --regularizer sigreg
    uv run sh experiments/run_all.sh                             # all configurations (Unix shell)

The generic learned runner accepts `--usecase pendulum` or `--usecase boat`
alongside the shared options and use-case-specific simulator overrides.
The `--device` option accepts `auto`, `cpu`, or `cuda`; `auto` selects CUDA
when PyTorch detects a compatible GPU and otherwise uses the CPU. The selected
device is recorded in the run manifest.

Training events are written for TensorBoard by default. To inspect the runs:

    uv run tensorboard --logdir artifacts/pendulum/runs

Use `--no-tensorboard` for a lightweight run without event files.

To force GPU training:

    uv run python experiments/run.py --usecase pendulum \
      --encoder mlp --regularizer sigreg --device cuda

When several GPUs are available, select the physical device with
`CUDA_VISIBLE_DEVICES`. The indices are those shown by `nvidia-smi`:

    nvidia-smi
    CUDA_VISIBLE_DEVICES=2 uv run python experiments/run.py \
      --usecase pendulum --encoder mlp --regularizer sigreg --device cuda

Inside the process, the selected physical device is exposed as `cuda:0`.
This also works for the boat use case. The runner currently accepts `cuda`
as its device value; `CUDA_VISIBLE_DEVICES` is the way to select a specific
GPU.

To check CUDA availability in the current environment:

    uv run python -c "import torch; print(torch.cuda.is_available())"

Every execution creates a timestamped and hashed directory under
`artifacts/<usecase>/`. Learned runs use `runs/`; screenings use `screening/`.
The `artifacts/` directory is generated and ignored by Git.

Training datasets stay in CPU memory and are transferred to the selected
device batch by batch through a bounded `DataLoader`. This keeps the complete
dataset out of GPU memory. RAM and, when applicable, CUDA allocation metrics
are recorded at every training checkpoint and exposed in TensorBoard under the
corresponding training stage.

For learned runs, per-step training and validation metrics are stored in the
`suivi` field of each per-seed JSON file and aggregated under `training` in
`summary.json`. TensorBoard event files are written to
`artifacts/<usecase>/runs/<run_id>/tensorboard/seed_<seed>/`.

Each TensorBoard seed run also contains a `metadata` dashboard with the
configuration, Git commit, device, seed, simulator details, and model
hyperparameters. Training curves use the `training/<stage>/...` namespace;
model parameter counts and weight histograms are under `model/`. Final
validation results are summarized as Markdown tables under
`final/validation_summary` and, when available, `final/latent_summary`; final
latent figures are under `final/latent_space`, and final scalar metrics are
shown under `final/summary`. The `aggregate` TensorBoard run shows their mean
and standard deviation across seeds.

The gradient observer is enabled by `monitoring.gradients` in the default
pendulum configuration. It evaluates a fixed calibration probe and writes
local Jacobian summaries under `gradients/`, heatmaps under
`gradient_heatmap/`, and per-seed records under
`artifacts/pendulum/runs/<run_id>/gradients/seed_<seed>.json`.

## Local experiment scheduler

The repository includes a lightweight local scheduler backed by SQLite. It
keeps job metadata in `artifacts/scheduler.db`, reserves CPU/RAM/GPU resources,
runs commands as isolated subprocesses, and writes one log per job. The
scheduler database never stores simulation tensors.

Start the scheduler in one terminal:

    uv run python scheduler.py start

Submit an experiment from another terminal. Scheduler options come before
`--`; everything after `--` is the command to execute:

    uv run python scheduler.py submit --gpu 0 --cpus 4 -- \
      uv run python experiments/run.py --usecase pendulum \
      --encoder mlp --regularizer sigreg --seeds 0

For a CPU-only job, use `--gpu none`:

    uv run python scheduler.py submit --gpu none --cpus 2 -- \
      uv run python experiments/screen.py --usecase pendulum

The submit command prints the `JOB_ID`. Use it to inspect and follow the job:

    uv run python scheduler.py jobs
    uv run python scheduler.py jobs --status running
    uv run python scheduler.py resources
    tail -f artifacts/scheduler/jobs/job_<JOB_ID>.log

The scheduler supports priorities, CPU/RAM/GPU reservations, persistent job
states, and cancellation:

    uv run python scheduler.py cancel JOB_ID

Stop the scheduler and its active jobs with a grace period:

    uv run python scheduler.py shutdown --grace-seconds 10

For batch usage, `--once` processes the pending queue and exits when no jobs
remain:

    uv run python scheduler.py start --once

When several GPUs are available, `--gpu any` (the default) selects a visible
GPU when one becomes free. To select a physical GPU explicitly, first restrict
the devices visible to the scheduler:

    nvidia-smi
    CUDA_VISIBLE_DEVICES=2 uv run python scheduler.py start

The physical GPU `2` is then scheduler-visible as logical GPU `0`, so submit
with `--gpu 0`. Experiment outputs, checkpoints, and TensorBoard files remain
under the usual `artifacts/<usecase>/` directories.

For example, after submitting a training job, inspect its TensorBoard events
with:

    uv run tensorboard --logdir artifacts/pendulum/runs

Completed, failed, and cancelled jobs can be removed after a retention period:

    uv run python scheduler.py maintenance --older-than-days 90
    uv run python scheduler.py maintenance --older-than-days 90 --vacuum

Do not run maintenance concurrently with the scheduler.

## License

This project is licensed under the GNU General Public License, version 3
(GPL-3.0-only). See [LICENSE](LICENSE) for the complete license text.

## Citation

This project builds on:

> Randall Balestriero, Yann LeCun, and Kerda Varaku. “Counterfactual World
> Models: JEPAs That Reason About ‘What If’.” arXiv:2611.24778, 2026.

```bibtex
@article{balestriero2026counterfactual,
  title         = {Counterfactual World Models: JEPAs That Reason About "What If"},
  author        = {Balestriero, Randall and LeCun, Yann and Varaku, Kerda},
  year          = {2026},
  eprint        = {2611.24778},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.24778}
}
```

The generic screening grid, output normalization, and artifact format are
described in [docs/pipeline.md](docs/pipeline.md). Use `--config` to provide
an alternative YAML file.

## Exploring the results

Run at least one experiment or screening first. The notebook
[notebooks/01_explore_results.ipynb](notebooks/01_explore_results.ipynb) then
loads the artifacts and produces:

- logarithmic heatmaps of relative risks;
- per-seed comparisons with means;
- simulator-screening plots over the factors of each use case;
- training diagnostics for representation collapse.

For simulator anatomy, use the dedicated notebooks or the corresponding
use-case documentation:

- [notebooks/02_inspect_pendulum.ipynb](notebooks/02_inspect_pendulum.ipynb)
  explains the pendulum equations, disturbance laws, RK4 resolution, and
  one-step counterfactual pairs;
- [notebooks/03_inspect_boat.ipynb](notebooks/03_inspect_boat.ipynb) explains
  the boat dynamics, hidden current, current memory, spatial rotation, walls,
  and paired counterfactual transitions.

These notebooks run the simulators directly and do not train an encoder or a
predictor. They are intended as a first diagnostic step when changing a
simulator or adding a new use case.

Open it with:

    uv run jupyter lab notebooks/01_explore_results.ipynb
    uv run jupyter lab notebooks/02_inspect_pendulum.ipynb
    uv run jupyter lab notebooks/03_inspect_boat.ipynb

## Repository structure

    src/core/                 reusable core independent of any use case
      interfaces.py           Simulator and Encoder contracts
      counterfactual.py       counterfactual transport
      predictor.py            mu(z, a) model
      regularizers.py         SIGReg, VICReg, and no regularization
      training/               generic training engine and event system
        batches.py            bounded DataLoader and batch inference helpers
        engine.py             training loops
        events.py             checkpoint events and observers
        memory.py             RAM and CUDA memory snapshots
      train.py                training facade
      diagnostics.py          probing and collapse diagnostics
      metrics.py              relative-risk metrics
      reporting.py            artifact loading and tabular reporting
      screening.py            parameter-grid screening orchestration
      sensitivity/             Sobol designs, estimators, problems, monitors
    src/usecases/<name>/      simulator, data, encoders, screening, experiment
      pendulum/               reference pendulum implementation
      boat/                   reference boat implementation
    configs/                  YAML configurations for the use cases
    experiments/              reproducible command-line entry points
      run.py                  generic learned runner
      tracking.py             TensorBoard observer
      common.py               artifact lifecycle helpers
      screen.py               simulator screenings
      run_all.sh              sequential reference experiment matrix
    src/scheduler/             SQLite-backed local job scheduler
      database.py              persistent job metadata and lifecycle
      resources.py             CPU, RAM, and GPU reservations
      executor.py              subprocess and log management
      service.py               scheduler loop
      cli.py                   scheduler commands
    scheduler.py               scheduler command-line entry point
    notebooks/                result exploration
    docs/                     generic and use-case documentation
    tests/                    unit and integration tests
    pyproject.toml            metadata, packaging, and pytest configuration
    uv.lock                   locked dependency versions

Core code is imported through the `core` namespace, for example
`from core.predictor import Predictor`.

To add a new use case:

1. Implement a `Simulator` and an `Encoder` conforming to
   `src/core/interfaces.py`.
2. Add the simulator data, encoder, and learned runner under
   `src/usecases/<name>/` and `experiments/`.
3. Add `src/usecases/<name>/experiment.py` with the generic experiment adapter
   interface used by `experiments/run.py`.
4. Add `src/usecases/<name>/screening.py` with a
   `screen(config, log=...)` function, an optional `sobol(config, ...)`
   function, and a `STATE_NAMES` declaration.
5. If learned-model monitoring is needed, add
   `src/usecases/<name>/monitoring.py` to construct a named `SobolProblem`
   from the simulator and current model modules.
6. Add its YAML path to the runner registries and add focused tests.

The reusable core remains use-case agnostic: it enumerates parameter grids and
converts scalar/vector metrics into labeled rows. Use-case modules own
simulator construction, factors, and domain-specific metrics.

For score definitions and interpretation, see [docs/pipeline.md](docs/pipeline.md).
