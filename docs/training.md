# Training modes

The repository supports an offline training workflow. Data is generated before
training, the learned models are fitted on this fixed dataset, and evaluation
uses a separate validation set. An online workflow is a planned extension and
is described here to make the intended distinction explicit.

## Common workflow

Both modes are organized around transition data:

```text
state + action + hidden disturbance
                |
                v
          next observation
                |
                v
       encoder and predictor
                |
                v
          evaluation and monitoring
```

The encoder represents observations in the latent space. The predictor learns
the latent transition associated with an action. Checkpoint observers can
report losses, representation diagnostics, sensitivity analyses, and resource
usage during training.

## Offline learning

Offline learning uses a dataset generated before the optimization starts.
For the reference use cases, the simulator samples transitions and the
resulting tensors are split into training and validation data.

The learned workflow has two stages:

1. joint pre-training of the encoder and predictor, including the selected
   latent-space regularizer;
2. fitting of the predictor on the encoded transitions, with the encoder
   frozen.

Run an offline experiment with:

```bash
uv run python experiments/run.py --usecase pendulum
uv run python experiments/run.py --usecase boat
```

The encoder can be configured as an identity or MLP encoder. MLP runs can use
SIGReg, VICReg, or no regularization. The use-case YAML files define dataset
sizes, optimization steps, checkpoint frequency, seeds, and monitoring.

The offline workflow is deterministic up to the configured random seeds and
is well suited to comparing encoders, regularizers, latent dimensions, and
simulator settings. Because the training data is fixed, validation metrics
remain comparable throughout the run.

## Online learning

Online learning would update the model while collecting new transitions from
the simulator or an environment. A typical loop would be:

```text
interact with environment
        |
        v
store transition in replay buffer
        |
        v
sample a training batch
        |
        v
update encoder and predictor
        |
        v
evaluate and continue interacting
```

This mode is not currently implemented in the repository. In particular,
there is no online command, replay-buffer implementation, or persistent
environment interaction loop yet. The current training functions consume
fixed tensors and should therefore not be interpreted as online training.

An eventual online implementation should retain raw transitions in the
replay buffer and encode them when a batch is sampled. Storing only latent
representations would make older samples inconsistent whenever the encoder is
updated.

## Offline and online compared

| Aspect | Offline | Online |
|---|---|---|
| Data | Fixed dataset | Transitions collected progressively |
| Sampling | Dataset batches | Environment interaction and replay |
| Model updates | After or alongside dataset generation | During data collection |
| Validation | Fixed held-out dataset | Fixed probe plus periodic evaluation |
| Reproducibility | Usually high with fixed seeds | Depends on the interaction trajectory |
| Current status | Available | Planned |

## Checkpoints and monitoring

Training checkpoints expose framework-neutral events containing the current
stage, step, metrics, representations, and model modules. The same observer
mechanism is used for training history, TensorBoard logging, Sobol sensitivity,
and local gradient monitoring.

Offline runs store their artifacts below:

```text
artifacts/<usecase>/runs/<run_id>/
```

Depending on the configuration, this includes JSON summaries, TensorBoard
events, validation reports, latent-space figures, Sobol records, and gradient
records. An online workflow should additionally record environment steps,
gradient-update steps, replay-buffer statistics, and evaluation episodes.

## Choosing a mode

Use offline learning when the objective is controlled comparison of model
architectures, regularizers, or simulator conditions. Online learning is the
appropriate target when the model must adapt to a changing environment or
collect its own training data, but it requires additional safeguards such as
warm-up data, replay management, and an evaluation set that is independent of
the interaction stream.

