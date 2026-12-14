# Generic pipeline

This document describes the parts of the project that are independent of a
particular simulated world.

For the full mathematical definitions and the distinction between mean and
individual counterfactuals, see [counterfactual.md](counterfactual.md).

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

The learned pipeline can train an encoder and then fit the predictor `mu`.
The identity encoder provides a direct state-space baseline. MLP runs can use
SIGReg, VICReg, or no regularization.

Each run is stored under `artifacts/<usecase>/runs/` with:

```text
manifest.json       configuration, metadata, and run status
summary.json        aggregate results across seeds
seeds/              per-seed results
logs/run.log        console and training output
```

The manifest contains the use-case configuration. When a simulator exposes a
law catalog, it is stored in `law_details`; learned runs also record the
`selected_law`.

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
