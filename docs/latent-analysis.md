# Latent-space analysis

This page describes how the learned representation is inspected under
variation in the state, action, and hidden environmental disturbance. The
analysis is concerned with sensitivity and representation structure. It is
not a Bayesian estimate of neural-network parameter uncertainty.

For commands, configuration, and artifact locations for both simulator and
model studies, start with [Sensitivity analysis](sensitivity.md).

## What is analysed?

The encoder maps an observed state to a latent representation:

$$
z_t = \phi(s_t).
$$

The predictor then estimates the next latent state from the current latent
state and action:

$$
\hat z_{t+1} = \mu(z_t, a_t).
$$

The monitoring code compares the true latent transition
`phi(s_{t+1}) - phi(s_t)` with the predicted transition `hat z_{t+1} - z_t`.
This makes it possible to distinguish the structure captured by the encoder
from the part learned by the predictor.

For the pendulum, the default analysis varies:

```text
theta, omega, a, a_alt, epsilon
```

Here `epsilon` is the hidden disturbance applied by the simulator. It is not
provided to the learned predictor.

## Global sensitivity with Sobol indices

The global analysis uses a fixed, scrambled Saltelli design. It evaluates two
base samples, `A` and `B`, together with pick-freeze samples in which one
factor at a time is replaced. The resulting evaluations are used with a
Jansen estimator.

For a factor $i$:

- the first-order index $S_i$ measures its direct contribution;
- the total-order index $S_{T_i}$ also includes interactions with other
  factors.

Several independently scrambled designs are used as replicates. Their
dispersion provides a 95% confidence interval for the estimated sensitivity.
These intervals describe estimator variability, not posterior uncertainty
about the model.

### Responses

The monitor can analyse the following responses:

| Response | Meaning |
|---|---|
| `truth_delta` | True change in physical state |
| `latent_state` | Latent representation `z` |
| `latent_anatomy` | True latent change `phi(s') - phi(s)` |
| `floor_latent` | Predicted latent change |
| `residual` | `latent_anatomy - floor_latent` |
| `model_delta` | Predicted change after the physical readout |
| `action_effect_truth` | True effect of replacing `a` by `a_alt` |
| `action_effect_model` | Predicted effect of replacing `a` by `a_alt` |

The `residual` response is particularly useful for identifying the part of
the latent dynamics that remains unexplained by the conditional-mean
predictor, including effects caused by the hidden disturbance.

For vector-valued responses, generalized Sobol indices use the sum of the
coordinate variances. They should be preferred when comparing independently
trained models because latent coordinates can rotate or be permuted between
seeds.

## Local sensitivity with gradients

The gradient monitor evaluates local Jacobians on a fixed calibration probe.
It differentiates `latent_delta` and, when available, `model_delta` with
respect to the state and action inputs.

For every output and input pair it records:

- signed mean gradient;
- mean absolute gradient;
- root-mean-square gradient;
- maximum absolute gradient.

Gradients answer a local question: how much does a small change near the
probe affect the output? Sobol indices answer a global question over the
configured factor ranges. The two analyses are complementary.

## Monitoring during training

The same Sobol design and calibration probe are reused at every checkpoint.
Model-dependent responses are recomputed for the current encoder and
predictor. For an MLP encoder, a readout from latent space to physical state
is fitted at each checkpoint and frozen during the corresponding evaluation;
the final evaluation uses the final fitted readout.
The monitor preserves the random state of the training process, so observing
the model does not change its training trajectory.

The main configuration is:

```yaml
monitoring:
  sobol:
    enabled: true
    n: 2048
    replicates: 8
    outputs: [truth_delta, latent_anatomy, floor_latent, residual]
  gradients:
    enabled: true
    n_probe: 512
    outputs: [latent_delta, model_delta]
```

Records are written to the run artifacts:

```text
runs/<run_id>/sobol/seed_<seed>.json
runs/<run_id>/gradients/seed_<seed>.json
```

The same information is available in TensorBoard under `sobol/`,
`gradients/`, and `gradient_heatmap/`.

## How to interpret the results

The analysis can answer questions such as:

- Which input or disturbance contributes most to latent variation?
- Does the predictor reproduce the true latent transition?
- Which factors explain the residual latent dynamics?
- Are sensitivities stable during training and across random seeds?
- Is the latent space using several independent dimensions?

A large sensitivity does not by itself indicate a useful representation. It
only indicates dependence on a factor. Latent variances, minimum per-dimension
standard deviation, and effective rank should be considered alongside the
Sobol and gradient results. Individual latent coordinates should not be
compared across seeds without accounting for possible rotations.

