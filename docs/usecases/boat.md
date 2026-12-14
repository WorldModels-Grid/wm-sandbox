# Boat use case

The boat is a four-dimensional reference simulator with observed state
`(x, y, vx, vy)` and a hidden two-dimensional current `w`.

Its dynamics are:

$$
\frac{\mathrm{d}p}{\mathrm{d}t} = v,
\qquad
\frac{\mathrm{d}v}{\mathrm{d}t}
= u - \mathrm{drag}\,\lVert v \rVert v
$$

The current is constant during one transition and follows the Gaussian
Markov law:

$$
w_{t+1}
= \rho w_t + \sqrt{1 - \rho^2}\,\sigma\,\xi_t,
\qquad
\xi_t \sim \mathcal{N}(0, I)
$$

The pair `(state, current)` is Markovian. The observed state alone is not
Markovian when `rho > 0`.

## Perturbation laws

| Law | Command `u` | Perturbation effect |
|---|---|---|
| `current` | $u = a + R\!\left(\kappa(x+y)\right)w$ | adds a 2D current, optionally rotated according to position |
| `gain` | $u = a \odot (1+w)$ | applies a perturbed gain to each command component |

The current is an environment variable, not an action. During paired
evaluation, the factual and alternative actions use the same current `w`.

## Configuration

The main parameters are defined in [configs/config_boat.yaml](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/configs/config_boat.yaml):

- `law`: `current` or `gain`;
- `rho`: temporal memory of the current, from `0` to `1`;
- `sigma`: stationary standard deviation of the current;
- `kappa`: spatial variation of the rotation angle;
- `wall`: elastic walls at `|x|, |y| = wall` when positive;
- `history`: number of past states provided to the predictor.

The simulator screening varies `law`, `rho`, `kappa`, and `wall`. The hidden
current is not returned by the data-generation functions; the predictor must
use the observed history when history is enabled.

For direct simulator inspection, see [notebooks/03_inspect_boat.ipynb](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/notebooks/03_inspect_boat.ipynb).
