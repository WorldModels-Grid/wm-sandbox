# Individual counterfactuals

Notation follows Randall Balestriero, Yann LeCun, and Kerda Varaku in
[*Counterfactual World Models: JEPAs That Reason About “What If”*]
([arXiv:2611.24778](https://arxiv.org/abs/2611.24778)). The terms *effective
command* and the map `g` are introduced here to compare the simulator laws;
they are not terms from the paper.

## Definitions

| Term | Symbol | Definition |
|---|---|---|
| State | $s_t$ | physical situation before acting |
| Action | $a_t$ | what the agent chooses and observes |
| Environment disturbance | $\varepsilon_t$ | what the agent neither chooses nor observes, but which affects the outcome |
| Effective command | $u_t$ | what the system actually receives |
| Command map | $g$ | $u_t = g(a_t, \varepsilon_t)$ |
| Physics | $G$ | $s_{t+1} = G(s_t, u_t)$ |
| Transition | $F$ | $s_{t+1} = F(s_t, a_t, \varepsilon_t) = G(s_t, g(a_t, \varepsilon_t))$ |
| Mean prediction | $\mu$ | $\mu(s, a) = \mathbb{E}_{\varepsilon}[F(s, a, \varepsilon)]$ |

The generic decomposition is:

```text
(a_t, epsilon_t) --g--> u_t          then   (s_t, u_t) --G--> s_{t+1}
```

The mean prediction takes the action `a`, not the effective command `u`:
`u` contains the disturbance, which is not observed. The map `mu` is learned
from transitions $(s_t, a_t, s_{t+1})$, with actions chosen independently of
the disturbance.

For the pendulum `damping` law, the disturbance changes friction rather than
the command. In that case, the physical input is a pair:

$$
g(a_t, \varepsilon_t) = (u_t, c_t)
$$

The notation $u_t$ is therefore shorthand for the part of the physical input
that is directly interpreted as command; more generally, one can write
$q_t = g(a_t, \varepsilon_t)$ and $s_{t+1}=G(s_t,q_t)$.

## Individual counterfactual

An individual counterfactual asks what would have happened *this time* under
another action $a'$, with the same state and the same disturbance:

$$
s_{t+1}(a') = F(s_t, a', \varepsilon_t)
$$

This differs from the mean prediction $\mu(s_t,a')$, which averages over all
possible disturbances. The rule estimates the individual counterfactual
without observing $\varepsilon_t$:

$$
\widehat{s}_{t+1}(a')
= s_{t+1}
+ \mu(s_t,a')
- \mu(s_t,a_t)
$$

It is exact, for an exact $\mu$, when the effect of changing the action does
not depend on the disturbance:

$$
F(s,a',\varepsilon)-F(s,a,\varepsilon)
= \mu(s,a')-\mu(s,a)
$$

The paper states the rule on the representation $z$, with $\mu$ conditioned
on a context $H_t$ containing past frames and actions. In the implementation,
the corresponding rule is:

$$
\widehat{z}_{t+1}(a')
= z_{t+1}
+ \mu(z_t,H_t,a')
- \mu(z_t,H_t,a_t)
$$

For the pendulum, the context is trivial. For the boat, $H_t$ contains the
configured history of past states and actions. The state-level notation above
is used when the representation is the identity.

## Example

Consider the toy physics $G(s,u)=s+u$, with $s=0$, zero-mean disturbance,
$a=0.5$, $a'=-0.5$, and $\varepsilon=0.2$:

| Law | $\mu(s,a)$ | Observed | Corrected estimate | True counterfactual |
|---|---:|---:|---:|---:|
| additive: $u=a+\varepsilon$ | $0.5$ | $0.7$ | $0.7 - 1 = \mathbf{-0.3}$ | $-0.3$ |
| gain: $u=a(1+\varepsilon)$ | $0.5$ | $0.6$ | $0.6 - 1 = \mathbf{-0.4}$ | $-0.6$ |

Both laws have the same mean prediction but not the same individual
counterfactual. Mean predictions do not reveal how the disturbance acts.

## When to trust the estimate

The estimate is generally more reliable when:

- the disturbance adds to the command rather than multiplying it;
- the transition is short;
- there is no contact or saturation;
- logged actions cover the alternative action $a'$.

These are guidelines, not guarantees. An additive disturbance is only
approximately exact when $G$ is nonlinear, as for the pendulum, and the
saturation law can still give good results in this simulator.

## Reference

```bibtex
@article{balestriero2026counterfactual,
  title         = {Counterfactual World Models: JEPAs That Reason About "What If"},
  author        = {Balestriero, Randall and LeCun, Yann and Varaku, Kerda},
  year          = {2026},
  eprint        = {2611.24778},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.24778}
}
```
