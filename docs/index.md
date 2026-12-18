# Individual Counterfactuals with a JEPA

<div class="wm-hero" markdown>

![World Models Sandbox](wm-sandbox.jpeg)

</div>

This project is a reusable research sandbox for studying individual
counterfactuals with simulated environments.

$$
\mathrm{cf}
= \mathrm{observation}
+ \mu(z, a_{\mathrm{alternative}})
- \mu(z, a_{\mathrm{factual}})
$$

## Approach: learn, then monitor

```text
Simulator -> fixed transition dataset -> offline training -> evaluation
                                             |
                                             v
                         checkpoint monitoring: losses, latent diagnostics,
                         Sobol indices and local gradients

Planned: environment interaction -> replay buffer -> online model updates
```

**Offline learning is available** for the pendulum and boat: data is generated
before training and a separate evaluation set measures counterfactual quality.
**Online learning is planned**; the repository does not yet collect transitions
and update the model in an interaction loop. See
[Offline and online learning](training.md) for the two workflows.

The sensitivity monitors track how model responses change with the state,
action, and hidden disturbance at training checkpoints. This monitoring is
currently implemented for the pendulum, during offline runs. Independent Sobol
screening is also available for both simulators. Start with
[Sensitivity monitoring](sensitivity.md), then use
[Latent-space interpretation](latent-analysis.md) to understand the responses.

## Reference simulators

=== "Pendulum"

    A nonlinear pendulum with additive, multiplicative, saturation, and
    damping perturbation laws.

    [Explore the pendulum documentation](usecases/pendulum.md){ .md-button }

=== "Boat"

    A 2D boat with a hidden, possibly persistent current and optional walls.

    [Explore the boat documentation](usecases/boat.md){ .md-button }

## Start here

Install the project and run the tests:

```bash
uv sync
uv run pytest -q
```

Run an offline pendulum experiment with sensitivity monitoring:

```bash
uv run python experiments/run.py --usecase pendulum --encoder mlp --seeds 0
```

The default monitors add work at every checkpoint; the
[sensitivity guide](sensitivity.md#sensitivity-during-pendulum-training)
explains how to adjust their cost and inspect their output.

Run a small simulator screening:

```bash
uv run python experiments/screen.py \
  --usecase pendulum \
  --eval-parents 20 \
  --eval-disturbances 32
```

Read the conceptual background in
[Individual counterfactuals](counterfactual.md), then see the generic
[pipeline documentation](pipeline.md).

## Preview locally

Install the documentation dependency group and start the local server:

```bash
uv sync --group docs
uv run mkdocs build --strict
uv run mkdocs serve --dev-addr 127.0.0.1:8001
```

The site is then available at `http://127.0.0.1:8001/`. The server reloads
automatically when a Markdown file changes.
