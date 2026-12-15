# Generic pipeline

This document describes the parts of the project that are independent of a
particular simulated world.

For the full mathematical definitions and the distinction between mean and
individual counterfactuals, see [counterfactual.md](counterfactual.md).

The analysis of representation sensitivity and latent-space structure is
described in [Latent-space analysis](latent-analysis.md).

The distinction between the available offline workflow and the planned online
workflow is described in [Training modes](training.md).

## Counterfactual transport

The pipeline estimates the effect of replacing the factual action with an
alternative action while keeping the observed outcome available:

$$
\mathrm{cf}
= \mathrm{observation}
+ \mu(z, a_{\mathrm{alternative}})
- \mu(z, a_{\mathrm{factual}})
$$

The main concepts are:

- `s`: observed state;
- `a`: factual action;
- `a_alt`: alternative action;
- `epsilon` or another disturbance variable: hidden environment perturbation;
- `y`: factual next observation;
- `mu`: predicted change in representation or state.

The disturbance is not an action. It belongs to the environment and is not
provided to the learned predictor.

## Execution flow

For each transition, the generic flow is:

```text
state + action + hidden disturbance
                    |
                simulator
                    |
             next observation
                    |
          encoder and predictor
                    |
          counterfactual transport
```

The core package provides the simulator and encoder interfaces, prediction,
counterfactual transport, metrics, regularization, diagnostics, reporting,
and screening orchestration. A use case supplies the simulator, data
generation, encoder, factors, and domain-specific metrics.

## Representation regularization

Regularization is applied during joint encoder/predictor pre-training. Its
shared objective is to prevent the latent representation from collapsing to a
constant or to a set of redundant dimensions.

The implementation is in [`src/core/regularizers.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/core/regularizers.py),
and it is combined with the prediction loss in
[`src/core/train.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/core/train.py#L11):

$$
\mathcal{L}
= (1-\lambda_{\mathrm{reg}})\,\mathcal{L}_{\mathrm{pred}}
+ \frac{\lambda_{\mathrm{reg}}}{2}
\left(\mathcal{R}(z) + \mathcal{R}(z_{t+1})\right)
$$

The default value is `lambda_reg: 0.05` in the use-case configurations. With
`regularizer: none`, the code sets the effective regularization weight to zero.

### SIGReg

`sigreg` is implemented in [`src/core/regularizers.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/core/regularizers.py#L5).
It draws random normalized directions and projects the latent representation
onto them. The distribution of each projection is compared with a standard
normal distribution through its empirical characteristic function.

Its objective is distributional: it encourages the representation to remain
spread out and approximately Gaussian across many directions. The current
implementation uses 64 random projections, 17 points between -5 and 5, and
an Epps--Pulley-style integrated error.

### VICReg

`vicreg` is implemented in [`src/core/regularizers.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/core/regularizers.py#L16).
The code first centers the batch, then combines a variance floor with an
off-diagonal covariance penalty:

$$
\mathcal{R}_{\mathrm{var}}
= \frac{1}{d}\sum_{j=1}^{d}
\max\left(0, 1 - \sqrt{\operatorname{Var}(z_j)+10^{-4}}\right)
$$

$$
\mathcal{R}_{\mathrm{cov}}
= \frac{0.04}{d}\sum_{i\ne j}
\operatorname{Cov}(z_i,z_j)^2
$$

The total regularizer is
$\mathcal{R}_{\mathrm{VICReg}} = \mathcal{R}_{\mathrm{var}} + \mathcal{R}_{\mathrm{cov}}$.
Its objective is to maintain variance in every latent dimension and reduce
redundancy between dimensions.

This repository uses a simplified VICReg-style objective: the implementation
contains variance and covariance terms, but no explicit invariance term.

### Configuration and diagnostics

The available choices are:

| Configuration | Function | Objective |
|---|---|---|
| `sigreg` | `regularizers.sigreg` | regularize the distribution of latent projections |
| `vicreg` | `regularizers.vicreg` | maintain variance and reduce latent redundancy |
| `none` | `regularizers.none` | unregularized baseline |

The choice is read from `regularizer` and the weight from `lambda_reg`, for
example in [`configs/config_pendulum.yaml`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/configs/config_pendulum.yaml#L15)
or [`configs/config_boat.yaml`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/configs/config_boat.yaml#L21).

Training diagnostics are collected in
[`src/core/diagnostics.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/core/diagnostics.py). In particular,
`std_min` detects low variance in at least one dimension and `rang_effectif`
measures how many non-redundant dimensions remain. A high probe $R^2$ alone is
not sufficient to rule out collapse, because the probe standardizes its input.

## Learned runs

The generic learned runner is selected by use case:

```bash
uv run python experiments/run.py --usecase pendulum
uv run python experiments/run.py --usecase boat
```

`experiments/run.py` owns the common lifecycle: configuration loading, CLI
overrides, seed iteration, logging, manifests, summaries, and artifact
writing. Each use case provides an experiment adapter under
`src/usecases/<name>/experiment.py` for its data shapes, simulator parameters,
evaluation logic, and result summary. This keeps the runner generic without
forcing the pendulum and boat to share their domain-specific data handling.

The learned pipeline can train an encoder and then fit the predictor `mu`.
The identity encoder provides a direct state-space baseline. MLP runs can use
SIGReg, VICReg, or no regularization.

The runner exposes `--device auto|cpu|cuda`. With the default `auto`, training
uses CUDA when PyTorch detects a compatible GPU and otherwise falls back to the
CPU. An explicit `--device cuda` request fails if CUDA is unavailable, so an
accidental CPU run is not hidden. The selected device is recorded in the run
manifest, while simulator generation and final NumPy evaluation remain on the
CPU.

Each run is stored under `artifacts/<usecase>/runs/` with:

```text
manifest.json       configuration, metadata, and run status
summary.json        aggregate results across seeds
seeds/              per-seed results
logs/run.log        console and training output
```

Training checkpoints are stored in each `seeds/seed_*.json` under `suivi` and
aggregated in `summary.json` under `training`. The tracked metrics include:

- `train_loss` and `val_loss` for the joint encoder/predictor stage;
- `train_prediction_loss` and `val_prediction_loss`;
- `train_regularization_loss` and `val_regularization_loss`;
- `std_min`, `rang_effectif`, and `r2_sonde` for representation diagnostics;
- `train_loss` and `val_loss` for the frozen-encoder predictor stage.

The final evaluation remains separate from training and validation. It reports
relative risks for the counterfactual methods on an independent paired set.

### Batch and memory management

Simulator data is generated as CPU tensors. The training engine wraps the
training and validation tensors in bounded `DataLoader` instances and moves
only the current batch to the selected device. Encoded representations and
evaluation predictions are also produced in batches and kept on the CPU after
inference. This avoids placing the complete dataset on the GPU.

The reference `run_all.sh` matrix runs configurations sequentially, so two
experiments do not compete for the same GPU or duplicate their working memory.
The default loader uses `batch=256`, `num_workers=0`, and pinned memory only for
CUDA runs. A larger dataset therefore increases CPU memory, but not the amount
of training data resident on the GPU at once.

At each checkpoint, the JSON history and TensorBoard include `ram_rss_mb` and,
for CUDA runs, `gpu_allocated_mb`, `gpu_reserved_mb`,
`gpu_peak_allocated_mb`, and `gpu_peak_reserved_mb`. The peak counters are
reset at the beginning of each seed. Use `nvidia-smi` and `free -h` to inspect
the host and device from outside the process.

The manifest contains the use-case configuration. When a simulator exposes a
law catalog, it is stored in `law_details`; learned runs also record the
`selected_law`.

### TensorBoard monitoring

The generic runner writes TensorBoard event files in a separate directory for
each seed:

```text
artifacts/<usecase>/runs/<run_id>/tensorboard/seed_<seed>/
└── events.out.tfevents....
```

The events include training and validation losses, regularization terms,
latent spread and rank diagnostics, probe scores, latent histograms, and
validation embeddings. They also expose a `metadata` dashboard containing the
configuration, Git commit, device, seed, simulator details, and model
hyperparameters. Model parameter counts and weight histograms are grouped
under `model/`. Final validation errors and latent statistics are rendered as
Markdown tables under `final/validation_summary` and
`final/latent_summary`; the final latent figure is under
`final/latent_space`, and final metrics are rendered under `final/summary`.
The separate `aggregate` run contains mean, standard deviation, and seed count
across the configured seeds. Start TensorBoard with:

```bash
uv run tensorboard --logdir artifacts/pendulum/runs
```

The `--no-tensorboard` option disables event generation for lightweight runs.
TensorBoard is an experiment adapter; the core training engine only emits
framework-neutral checkpoint events. JSON metrics remain available for reports
and notebooks.

The pendulum also provides an optional `monitoring.gradients` observer. It
computes local Jacobian summaries for `latent_delta` and `model_delta` on a
fixed probe. Scalar tags are written under `gradients/`, heatmaps under
`gradient_heatmap/`, and JSON records under the run's `gradients/` directory.
This is a local differential analysis and complements the global Sobol study;
it is disabled by default because it adds an autograd pass at each checkpoint.

### Local scheduler

The repository also provides a lightweight local scheduler for serializing or
resource-aware experiment execution. It uses SQLite as a control plane only:
job commands, states, resource requirements, and log paths are persisted, but
simulation tensors are never stored in the database.

Start it in one terminal and submit commands from another:

```bash
uv run python scheduler.py start
uv run python scheduler.py submit --gpu 0 --cpus 4 -- \
  python experiments/run.py --usecase pendulum \
  --encoder mlp --regularizer sigreg --seeds 0
```

Use `--gpu none` for CPU-only jobs. The scheduler reserves GPUs exclusively,
tracks `pending`, `running`, `completed`, `failed`, and `cancelled` states,
captures per-job logs, and supports the `jobs`, `resources`, `cancel`,
`shutdown`, and `maintenance` commands. `shutdown` cancels pending jobs and
gives running jobs a grace period before forcefully terminating them.
`start --once` drains the pending queue and exits.
The queue is local to the scheduler process; the current implementation runs
commands as subprocesses on the same host.
## Incremental Sobol screening

In addition to the Cartesian screening grid, the generic screening command can
run a quantitative parameter study in batches:

```bash
uv run python experiments/screen.py --usecase pendulum --sobol
uv run python experiments/screen.py --usecase boat --sobol
```

The legacy simulator-only study is implemented in
`src/core/sensitivity/legacy.py` and remains available through the same
`run_sobol_study` API. It is useful for screening simulator parameters, but it
does not monitor a learned model during training.
For every sample, it draws two parameter vectors, `A` and `B`, uniformly from
the configured factor intervals. It then evaluates the pick-freeze vectors

$$
E_i = (A_1, \ldots, A_{i-1}, B_i, A_{i+1}, \ldots, A_d)
$$

for each factor $i$. The resulting rows are passed to the iterative Jansen
estimator from `iterative-stats`. The same deterministic sample seed is used
for `A`, `B`, and all `E_i` evaluations, which applies common random numbers
when the simulator itself contains a disturbance.

Each study batch produces two views of the results:

- `batch`: statistics computed only from the current batch;
- `cumulative`: statistics computed from all batches seen so far.

Both views contain the number of samples, the component-wise arithmetic mean,
and the sample variance of the output metric. The Sobol view contains the
first-order index $S_i$ and total-order index $S_{T_i}$ for every output
coordinate and quantitative factor. Roughly, $S_i$ measures the direct
contribution of a factor, while $S_{T_i}$ also includes its interactions with
the other factors. The estimates are expected to stabilize as cumulative
sample count increases; early batches can be noisy.

The output is saved in the usual screening artifact:

```text
artifacts/<usecase>/screening/<run_id>/
├── manifest.json
├── screen.json
├── screen.partial.json
├── progress.json
├── logs/events.jsonl
├── logs/run.log
└── tensorboard/
    └── events.out.tfevents....
```

The JSON schema records one entry per batch under `batches`. Each entry has
`statistics.batch`, `statistics.cumulative`, `sobol.batch`, and
`sobol.cumulative`. `None` is used until an estimator has enough observations
to produce a finite value.

The corresponding TensorBoard tags are:

```text
descriptive/{batch|cumulative}/{mean|variance}/<state>
sobol/{batch|cumulative}/{first_order|total_order}/<state>/<factor>
study/samples
study/progress
grid/{metric}/<state>
grid/progress
```

The screening runner also writes progress and machine-readable events after
each grid point or Sobol batch. `screen.partial.json` is therefore available
if a job is interrupted before the final `screen.json` is written;
`progress.json` and `manifest.json` expose the latest point or batch, elapsed
time, and estimated completion time. The grid screening uses the same
TensorBoard directory and writes tags under `grid/`.

TensorBoard is flushed after every batch, so a running study can be observed
with:

```bash
uv run tensorboard --logdir artifacts/pendulum/screening
```

Use `--sobol-batches N` and `--sobol-batch-size N` to override the YAML
settings from the command line. The legacy command samples independent
uniform pseudo-random points. Learned training runs can instead use the fixed,
replicated quasi-random monitor described below. Factors must be numeric intervals.
Categorical quantities such as `law` are held fixed by the use case and listed
as excluded in the output rather than being assigned arbitrary numeric codes.

## Sobol monitoring during learned runs

The pendulum monitor separates the Sobol design and estimators in
`src/core/sensitivity/`, named responses in
`src/usecases/pendulum/monitoring.py`, and TensorBoard/JSON sinks in
`experiments/tracking.py`. It uses one fixed scrambled Saltelli design for a
run, with independent scramblings used as replicates for confidence intervals.

The default factor plan is `(theta, omega, a, a_alt, epsilon)`. A response
that does not depend on a factor has a zero Sobol effect for that factor.
State-space and latent responses are computed at every checkpoint; the
state-space model responses use a readout fitted specifically for that
checkpoint.

Enable it in `configs/config_pendulum.yaml`:

```yaml
monitoring:
  sobol:
    enabled: true
    n: 2048
    replicates: 8
    seed: 999
    calibration_n: 2048
    calibration_seed: 12345
    readout_steps: 200
    outputs: [truth_delta, latent_anatomy, floor_latent, residual]
```

Each checkpoint uses a fresh estimator on the same design. JSON records are
written to `runs/<run_id>/sobol/seed_<seed>.json`, and seed-aggregated rows are
stored under `sobol` in `summary.json`. For latent outputs, compare generalized
Sobol indices and absolute latent-coordinate variances across seeds; individual
latent coordinates may rotate between independently trained models. The
monitor always adds `latent_state` to publish `Var(z_j)` alongside the latent
increment responses. Optional final-state outputs include `model_delta`,
`action_effect_truth`, and `action_effect_model`.

At every checkpoint, a fresh readout is fitted on the fixed calibration set
using the current encoder. The readout is frozen before evaluating the Sobol
responses and its random state is restored afterwards, so monitoring does not
change the training trajectory.

## Simulator screenings

Screenings evaluate a simulator without training an encoder or predictor.
They enumerate a Cartesian product of factors declared in the selected YAML
configuration and normalize scalar or per-coordinate metrics into tabular
rows.

Screenings are stored under `artifacts/<usecase>/screening/`:

```text
manifest.json       configuration and run metadata
screen.json         factors and normalized metric rows
logs/run.log        screening output
```

The generic screening schema is:

```json
{
  "schema_version": 1,
  "usecase": "<name>",
  "factors": {"factor": ["value-1", "value-2"]},
  "n_points": 2,
  "rows": [
    {"factor": "value-1", "metric": "metric_name",
     "coordinate": "state_name", "value": 0.12}
  ]
}
```

## Scores

Relative risk is the squared prediction error divided by the variance caused
by the disturbance, with state and action fixed. A score of `1` is the best
predictor that does not observe the factual outcome; values below `1` mean
that the correction uses useful information from that observation. Lower is
better, although nonlinear systems can produce values above `1`.

The screening metric `cf_moyenne_exacte` is an oracle baseline computed from
the empirical conditional mean on the evaluation sample. It diagnoses the
difficulty and numerical behavior of a use case; it is not a learned-model
score. Counterfactual scores are used for evaluation and should not be used
to tune hyperparameters.
