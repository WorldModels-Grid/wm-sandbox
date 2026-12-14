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

The repository contains a generic counterfactual core and two reference
simulators:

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
