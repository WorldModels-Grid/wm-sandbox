# Individual Counterfactuals with a JEPA

Independent implementation of the counterfactual rule proposed by Balestriero, LeCun, and Varaku:

```text
cf = observation + mu(z, alternative_action) - mu(z, factual_action)
```

The reusable `core` package implements this rule independently of any specific world. The pendulum is currently the reference use case, using either an identity encoder or an MLP encoder trained with SIGReg or VICReg. The paper uses pretrained and frozen encoders; training the MLP encoder is therefore an experimental extension.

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
    uv run python experiments/screen.py                          # simulator only
    uv run python experiments/run.py                             # default config (identity)
    uv run python experiments/run.py --encoder mlp               # JEPA + SIGReg
    uv run python experiments/run.py --encoder mlp --regularizer none   # collapse baseline
    uv run sh experiments/run_all.sh                             # all configurations (Unix shell)

The main configuration is `configs/config_pendulum.yaml`. Command-line options can override the law, integration step, encoder, latent dimension, regularizer, and random seeds.
Detailed results are written to `results/*.json`. This directory is generated and ignored by Git.

## Repository structure

    src/core/                 reusable core independent of any use case
      interfaces.py           Simulator and Encoder contracts
      counterfactual.py       counterfactual transport
      predictor.py            mu(z, a) model
      regularizers.py         SIGReg, VICReg, and no regularization
      train.py                joint pretraining and mu fitting
      diagnostics.py          probing and collapse diagnostics
      metrics.py              relative-risk metrics
    src/usecases/pendulum/    reference pendulum use case
    configs/                  YAML configurations
    experiments/              reproducible entry points
    tests/                    unit tests
    pyproject.toml            metadata, packaging, and pytest configuration
    uv.lock                   locked dependency versions

Core code is imported through the `core` namespace, for example `from core.predictor import Predictor`.
A new use case must provide a `Simulator` and an `Encoder` conforming to the interfaces in `src/core/interfaces.py`.
The reusable core is intended to be use-case agnostic. The current pendulum experiment runner still assumes a two-dimensional state and a scalar action; these assumptions must be generalized before adding other experiment runners.

## Reading the scores

Relative risk = error / variance caused by the disturbance, with state and action fixed.
1 = best predictor without observing the outcome; values below 1 mean that the correction provides useful information.

## Pendulum reference results (h = 0.5, 3 seeds, theta / omega)

| Law, encoder | JEPA without correction | Correction after readout | Correction in z | Exact mean |
|---|---|---|---|---|
| additive, identity | 1.00 / 1.00 | 0.002 / 0.002 | same | 3e-7 / 2e-6 |
| saturation, identity | 1.00 / 1.00 | 0.068 / 0.068 | same | 0.066 / 0.066 |
| damping, identity | 1.01 / 1.00 | 0.067 / 0.13 | same | 0.059 / 0.13 |
| gain, identity | 1.00 / 1.00 | 1.91 / 1.91 | same | 1.91 / 1.90 |
| additive, mlp2 SIGReg | 1.15 / 1.01 | 0.23 / 0.011 | 1.66 / 0.038 | |
| additive, mlp4 SIGReg | 1.32 / 1.04 | 0.19 / 0.033 | 3.84 / 0.61 | |
| additive, mlp8 SIGReg | 1.30 / 1.03 | 0.24 / 0.033 | 4.33 / 0.47 | |
| additive, mlp4 VICReg | 1.17 / 1.05 | 0.17 / 0.073 | 0.19 / 0.095 | |
| additive, mlp4 no regularization | 80 / 11 | 50 / 8.8 | 73 / 13 | |
| gain, mlp4 SIGReg | 2.26 / 1.05 | 3.34 / 1.97 | 22.5 / 2.8 | |

## Representation collapse (additive, mlp4)

| Regularization | minimum standard deviation | effective rank (out of 4) | probe R² | mu error / “static” baseline |
|---|---|---|---|---|
| SIGReg | 0.89-0.93 | 3.96-3.98 | > 0.9998 | 0.06-0.07 |
| VICReg | 0.98-1.00 | 1.01 | > 0.999 | 0.002-0.004 |
| none | 2e-5 to 4e-5 | 1.4-2.0 | > 0.989 | 2-7 |

R² remains high even when the representation has collapsed because the probe standardizes `z`. Monitor both the minimum standard deviation and the effective rank.
With the current, untuned VICReg weights, the four dimensions are almost redundant.

Counterfactual scores are used for evaluation and should not be used to tune hyperparameters.
