# Sensitivity monitoring and analysis

Sensitivity analysis measures how changes in inputs affect an output. It
provides a way to follow what a model learns at checkpoints and to study a
simulator before training. These are separate workflows:

| Workflow | Question | Availability |
|---|---|---|
| Training monitoring | How do state, action, and disturbance affect physical and learned responses at each checkpoint? | Pendulum offline runs |
| Simulator Sobol screening | How do simulator parameters affect the relative risk of the exact-mean counterfactual correction? | Pendulum and boat, without training |

Both use Sobol indices for global sensitivity. Training monitoring also
provides local gradients. See [Latent-space analysis](latent-analysis.md) for
the response definitions and interpretation.

## Sensitivity during pendulum training

The default `configs/config_pendulum.yaml` enables both monitors. Run a
learned experiment with:

```bash
uv run python experiments/run.py --usecase pendulum --encoder mlp --seeds 0
```

The following excerpt selects a subset of the default responses:

```yaml
monitoring:
  sobol:
    enabled: true
    n: 2048
    replicates: 8
    seed: 999
    outputs: [truth_delta, latent_anatomy, floor_latent, residual]
  gradients:
    enabled: true
    n_probe: 512
    outputs: [latent_delta, model_delta]
```

Set either `enabled` value to `false` to disable that monitor. Pass a modified
configuration with `--config <path>`. `n` is the number of base samples per
Sobol replicate and must be a power of two of at least two. With five factors,
each checkpoint evaluates `(5 + 2) * n` points per replicate. Reduce `n` or
`replicates` for a faster exploratory run; smaller designs give less stable
estimates. `train.checkpoint_every` controls the monitoring frequency during
training. With the default settings this design contains 114,688 points per
checkpoint across the eight replicates, in addition to gradient and readout
work.

The Sobol inputs are `theta`, `omega`, `a`, `a_alt`, and the hidden
disturbance `epsilon`, using the pendulum simulator's factor bounds. The
gradient monitor differentiates model outputs with respect to state and
action at fixed probe points. The monitors reuse their samples at checkpoints
so that results can be compared during training. Sobol monitoring uses a
fixed scrambled Saltelli design, with independent scramblings as replicates.
A fresh estimator is computed at each checkpoint; the final model is also
evaluated after training. For MLP encoders, a physical-state readout is fitted
on a fixed calibration set at each checkpoint and frozen for that evaluation.
The final evaluation uses the final fitted readout.

Read curves by stage: `joint_pretrain` updates the encoder and predictor,
while `predictor` fits a newly initialized predictor with the encoder frozen.
The step count restarts for the second stage. Identity-encoder runs skip the
first stage.

Results are written under `artifacts/pendulum/runs/<run_id>/`:

- `sobol/seed_<seed>.json`: Sobol estimates by stage and checkpoint.
- `gradients/seed_<seed>.json`: local gradient summaries by stage and checkpoint.
- `summary.json`: results aggregated across seeds under `sobol` and `gradients`.
- `tensorboard/seed_<seed>/`: curves and heatmaps when TensorBoard is enabled.

View the runs with:

```bash
uv run tensorboard --logdir artifacts/pendulum/runs
```

The corresponding tags start with `sobol/`, `sobol_heatmap/`, `gradients/`,
and `gradient_heatmap/`. Passing `--no-tensorboard` disables TensorBoard
logging; the JSON monitor records are still written.

## Reading the results

First-order Sobol indices measure each factor's direct contribution to output
variance; total-order indices also include interactions. Their interpretation
depends on the chosen factor ranges and input distributions. Finite-sample
estimates can be noisy and lie outside the theoretical range. Training
monitoring uses independently scrambled designs and reports approximate 95%
intervals based on replicate variability; a single replicate gives no useful
estimate of that variability.

Gradients describe local changes around the probe and depend on input units.
For latent vectors, generalized Sobol indices are useful for comparisons
across seeds because individual latent coordinates can rotate or be permuted.
See [Latent-space analysis](latent-analysis.md#how-to-interpret-the-results)
for further guidance.

A practical way to read the checkpoint curves is:

| Question | Compare | Interpretation |
|---|---|---|
| Which factors shape the physical dynamics? | `truth_delta` indices | A baseline for the configured simulator and factor ranges |
| What has the representation retained? | `latent_anatomy`, `latent_state`, and latent variances | Sensitivity indicates dependence, not necessarily a useful representation |
| What does the predictor capture or miss? | `floor_latent` and `residual` | Look for factor dependence in the predicted and unexplained latent changes |
| Are there interactions? | First-order and total-order indices for the same factor and response | A gap can indicate interactions; check estimate variability |
| Is the trend credible? | Checkpoints, replicate intervals, seeds, validation loss, and latent rank | A change in an index alone is not a quality score or an automatic alert |

These are diagnostics for offline experiments; there is no online drift
detection, alert threshold, or automatic retraining in the current project.

## Sobol screening of simulator parameters

Run a study without training a model:

```bash
uv run python experiments/screen.py --usecase pendulum --sobol
uv run python experiments/screen.py --usecase boat --sobol
```

The configured quantitative factors are `h` for the pendulum and `rho`,
`kappa`, and `wall` for the boat. Their intervals, the number of batches, and
the batch size are set under `screening.sobol` in the corresponding file in
`configs/`. The simulator law is fixed by `simulator.law` and reported under
`excluded_factors`; run separate studies to compare laws.

For a smaller exploratory run:

```bash
uv run python experiments/screen.py --usecase pendulum --sobol \
  --sobol-batches 4 --sobol-batch-size 16 \
  --eval-parents 20 --eval-disturbances 32
```

Each batch reports means, variances, and first- and total-order indices for
the current batch and for all batches so far. Results are stored in
`artifacts/<usecase>/screening/<run_id>/screen.json`; the incremental
`screen.partial.json` is available during a run. To inspect TensorBoard:

```bash
uv run tensorboard --logdir artifacts/pendulum/screening
```

See [Screening estimator and artifacts](#screening-estimator-and-artifacts)
for the estimator, artifact schema, and TensorBoard tags.

## Screening estimator and artifacts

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

Use `--sobol-batches N` and `--sobol-batch-size N` to override the YAML
settings from the command line. The legacy command samples independent
uniform pseudo-random points. Learned training runs can instead use the fixed,
replicated quasi-random monitor described above. Factors must be numeric
intervals.
Categorical quantities such as `law` are held fixed by the use case and listed
as excluded in the output rather than being assigned arbitrary numeric codes.

