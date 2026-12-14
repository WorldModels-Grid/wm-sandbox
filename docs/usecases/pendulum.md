# Pendulum use case

The pendulum is a two-dimensional reference simulator with state
`(theta, omega)`. Its equation is:

$$
\ddot{\theta}
= -\sin(\theta) - 0.2\,c\,\dot{\theta} + u
$$

Here $\theta$ is the angle and $\omega = \dot{\theta}$ is the angular
velocity. The simulator integrates the equivalent first-order system:

$$
\dot{\theta} = \omega,
\qquad
\dot{\omega} = -\sin(\theta) - 0.2\,c\,\omega + u
$$

In this formulation, $\ddot{\theta}=\dot{\omega}$ is the angular
acceleration, $-\sin(\theta)$ is gravity, $-0.2\,c\,\omega$ is friction,
and $u$ is the command. The simulator state is therefore
$s=(\theta,\omega)$, and a transition goes from
$(\theta_t,\omega_t)$ to $(\theta_{t+h},\omega_{t+h})$ while $u$ and $c$
remain constant during the transition.

## Numerical integration

Transitions are integrated with RK4, the **fourth-order Runge--Kutta
method**, over a transition duration `h`. RK4 is a numerical method for solving
ordinary differential equations. At each substep, it evaluates four estimates
of the derivative, $k_1$, $k_2$, $k_3$, and $k_4$, and combines them as:

$$
s_{t+\Delta t}
= s_t + \frac{\Delta t}{6}
\left(k_1 + 2k_2 + 2k_3 + k_4\right)
$$

The total transition interval `h` is divided into `rk4_steps` smaller
substeps, with $\Delta t = h / \texttt{rk4\_steps}$. Using several substeps
improves numerical accuracy, especially for the nonlinear pendulum dynamics.
The implementation is in
[`src/usecases/pendulum/simulator.py`](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/src/usecases/pendulum/simulator.py#L62).

## Perturbation laws

The perturbation `epsilon` is sampled uniformly from
`[-disturbance_max, disturbance_max]` and changes the effective command or
damping coefficient:

| Law | Command `u` | Perturbation effect |
|---|---|---|
| `additive` | $u = a + \varepsilon$, $c = 1$ | adds a bias to the command |
| `gain` | $u = a(1 + \varepsilon)$, $c = 1$ | changes the command gain |
| `saturation` | $u = 1.2\,\tanh\!\left(\frac{a + \varepsilon}{1.2}\right)$, $c = 1$ | adds the perturbation, then smoothly bounds the command |
| `damping` | $u = a$, $c = 1 + 1.5\,\varepsilon$ | perturbs damping |

The perturbation is an environment variable, not an action. During paired
evaluation, the factual and alternative actions use the same sampled
`epsilon`.

## Configuration

The main parameters are defined in [configs/config_pendulum.yaml](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/configs/config_pendulum.yaml):

- `law`: one of the four perturbation laws;
- `h`: duration of one simulator transition;
- `rk4_steps`: number of RK4 substeps used within that transition;
- `theta_max`, `omega_max`: state-sampling bounds;
- `action_max`, `disturbance_max`: action and perturbation ranges.

The simulator screening varies `law` and `h`. The screening grid is configured
under `screening` in the YAML file.

## Reference results

The following results use `h = 0.5`, three seeds, and report coordinates in
the order `theta / omega`.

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

For the additive law with an MLP encoder, representation diagnostics were:

| Regularization | Minimum standard deviation | Effective rank (out of 4) | Probe R² | `mu` error / static baseline |
|---|---|---|---|---|
| SIGReg | 0.89-0.93 | 3.96-3.98 | > 0.9998 | 0.06-0.07 |
| VICReg | 0.98-1.00 | 1.01 | > 0.999 | 0.002-0.004 |
| none | 2e-5 to 4e-5 | 1.4-2.0 | > 0.989 | 2-7 |

R² remains high even when the representation has collapsed because the probe
standardizes `z`. Monitor both the minimum standard deviation and effective
rank. With the current untuned VICReg weights, the four dimensions are almost
redundant.

For direct simulator inspection, see [notebooks/02_inspect_pendulum.ipynb](https://github.com/WorldModels-Grid/wm-sandbox/blob/main/notebooks/02_inspect_pendulum.ipynb).
