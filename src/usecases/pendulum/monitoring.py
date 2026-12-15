"""Pendulum-specific Sobol responses used by the training monitor."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from core import diagnostics
from core.sensitivity import SobolProblem
from core.sensitivity.design import SobolDesign
from core.sensitivity.gradients import GradientMonitor
from core.sensitivity.monitor import SobolMonitor
from core.training.events import CheckpointEvent
from usecases.pendulum.encoders import IdentityEncoder


FACTOR_NAMES = ("theta", "omega", "a", "a_alt", "epsilon")
DEFAULT_OUTPUTS = (
    "truth_delta", "latent_anatomy", "floor_latent", "residual",
    "action_effect_truth", "action_effect_model",
)
DEFAULT_GRADIENT_OUTPUTS = ("latent_delta", "model_delta")


def make_monitor(sim, cfg, *, seed, json_path=None, sinks=()):
    settings = cfg.get("monitoring", {}).get("sobol", {})
    factors = sim.factor_bounds()
    factors["a_alt"] = factors["a"]
    factors = {name: factors[name] for name in FACTOR_NAMES}
    design = SobolDesign(
        bounds=np.asarray(list(factors.values()), dtype=np.float64),
        n=int(settings.get("n", 2048)),
        replicates=int(settings.get("replicates", 8)),
        seed=int(settings.get("seed", 999)),
    )
    problem = SobolProblem(factors=factors, outputs=lambda points: {})
    requested_outputs = list(settings.get("outputs", DEFAULT_OUTPUTS))
    if "latent_state" not in requested_outputs:
        requested_outputs.append("latent_state")
    monitor = PendulumSobolMonitor(
        sim,
        cfg,
        problem,
        design,
        calibration=_calibration(sim, settings),
        output_names=tuple(requested_outputs),
        json_path=json_path,
        sinks=sinks,
    )
    return monitor


def make_gradient_monitor(sim, cfg, *, seed, json_path=None, sinks=()):
    """Build a local-gradient observer on a fixed pendulum calibration probe."""
    settings = cfg.get("monitoring", {}).get("gradients", {})
    calibration_settings = dict(settings)
    calibration_settings["calibration_n"] = int(settings.get("n_probe", 512))
    calibration = _calibration(sim, calibration_settings)
    requested_outputs = tuple(
        settings.get("outputs", DEFAULT_GRADIENT_OUTPUTS)
    )
    return PendulumGradientMonitor(
        sim,
        cfg,
        calibration=calibration,
        output_names=requested_outputs,
        json_path=json_path,
        sinks=sinks,
    )


class PendulumSobolMonitor(SobolMonitor):
    """Build physical and latent responses from the current model modules.

    ``latent_anatomy`` is the true latent increment for the sampled hidden
    disturbance, ``floor_latent`` is the predictor increment (the learned
    conditional-mean target), and ``residual`` is their difference. Physical
    truth responses are available at every checkpoint; the readout-dependent
    model responses use the checkpoint-specific probe.
    """

    def __init__(
        self,
        sim,
        cfg,
        problem,
        design,
        *,
        calibration,
        output_names,
        json_path,
        sinks,
    ):
        self.sim = sim
        self.cfg = cfg
        self.encoder = IdentityEncoder() if cfg.get("encoder") == "identity" else None
        self.predictor = None
        self.readout = (lambda q: q) if cfg.get("encoder") == "identity" else None
        self.calibration = calibration
        self.readout_steps = int(
            cfg.get("monitoring", {}).get("sobol", {}).get("readout_steps", 200)
        )
        self._readout_event = None
        self._external_final_readout = False
        super().__init__(
            problem,
            design,
            self._outputs,
            output_names=output_names,
            json_path=json_path,
            sinks=sinks,
        )

    def set_readout(self, readout):
        self.readout = readout
        self._external_final_readout = True

    def _outputs(self, points, event: CheckpointEvent, cache):
        self.encoder = event.modules.get("encoder", self.encoder)
        self.predictor = event.modules.get("predictor", self.predictor)
        self._fit_checkpoint_readout(event)
        s = points[:, :2]
        a = points[:, 2]
        a_alt = points[:, 3]
        epsilon = points[:, 4]
        key = _array_key(points)
        truth = cache.get(key)
        if truth is None:
            truth = self.sim.step(s, a, epsilon)
            cache[key] = truth
        truth_delta = truth - s
        outputs = {"truth_delta": truth_delta}
        truth_alt = self.sim.step(s, a_alt, epsilon)
        outputs["action_effect_truth"] = truth_alt - truth

        if self.encoder is None or self.predictor is None:
            return outputs

        z = _encode(self.encoder, s)
        z_truth = _encode(self.encoder, truth)
        outputs["latent_state"] = z
        z_truth_delta = z_truth - z
        z_model = _predict(self.encoder, self.predictor, s, a)
        z_model_delta = z_model - z
        outputs.update({
            "latent_anatomy": z_truth_delta,
            "floor_latent": z_model_delta,
            "residual": z_truth_delta - z_model_delta,
        })

        if self.readout is not None:
            y_model = _readout(self.readout, z_model, _device(self.predictor))
            outputs["model_delta"] = y_model - s
            z_model_alt = _predict(self.encoder, self.predictor, s, a_alt)
            action_effect_model = (
                _readout(self.readout, z_model_alt, _device(self.predictor)) - y_model
            )
            outputs["action_effect_model"] = action_effect_model
        return outputs

    def _fit_checkpoint_readout(self, event):
        event_key = (event.stage, event.step)
        if event_key == self._readout_event:
            return
        if event.stage == "final" and self._external_final_readout:
            self._readout_event = event_key
            return
        if self.encoder is None:
            return
        if self.cfg.get("encoder") == "identity":
            self.readout = lambda q: q
            self._readout_event = event_key
            return

        states, next_states, _ = self.calibration
        z = _encode_tensor(self.encoder, states)
        z_next = _encode_tensor(self.encoder, next_states)
        self.readout = _fit_readout(
            z,
            z_next,
            states,
            next_states,
            self.readout_steps,
            seed=int(self.cfg.get("monitoring", {}).get("sobol", {}).get(
                "readout_seed", 12345
            )),
        )
        self._readout_event = event_key


class PendulumGradientMonitor(GradientMonitor):
    """Local Jacobian observer for the differentiable pendulum model."""

    def __init__(self, sim, cfg, *, calibration, output_names, json_path, sinks):
        self.sim = sim
        self.cfg = cfg
        self.encoder = IdentityEncoder() if cfg.get("encoder") == "identity" else None
        self.predictor = None
        self.readout = (lambda q: q) if cfg.get("encoder") == "identity" else None
        self.calibration = calibration
        settings = cfg.get("monitoring", {}).get("gradients", {})
        self.readout_steps = int(settings.get("readout_steps", 200))
        self._readout_event = None
        self._external_final_readout = False
        super().__init__(
            self._outputs,
            input_labels={"state": ("theta", "omega"), "action": ("action",)},
            output_names=output_names,
            json_path=json_path,
            sinks=sinks,
        )

    def set_readout(self, readout):
        self.readout = readout
        self._external_final_readout = True

    def _outputs(self, event: CheckpointEvent):
        self.encoder = event.modules.get("encoder", self.encoder)
        self.predictor = event.modules.get("predictor", self.predictor)
        self._fit_checkpoint_readout(event)
        if self.encoder is None or self.predictor is None:
            return {}, {}

        states, _, actions = self.calibration
        device = _device(self.predictor)
        states = states.to(device).detach().requires_grad_(True)
        actions = actions.to(device).reshape(-1, 1).detach().requires_grad_(True)
        z = self.encoder(states)
        z_model = self.predictor(z, actions)
        outputs = {"latent_delta": z_model - z}
        if self.readout is not None:
            y_model = _readout_tensor(self.readout, z_model)
            outputs["model_delta"] = y_model - states.to(y_model.device)
        return outputs, {"state": states, "action": actions}

    def _fit_checkpoint_readout(self, event):
        event_key = (event.stage, event.step)
        if event_key == self._readout_event:
            return
        if event.stage == "final" and self._external_final_readout:
            self._readout_event = event_key
            return
        if self.encoder is None:
            return
        if self.cfg.get("encoder") == "identity":
            self.readout = lambda q: q
            self._readout_event = event_key
            return

        states, next_states, _ = self.calibration
        z = _encode_tensor(self.encoder, states)
        z_next = _encode_tensor(self.encoder, next_states)
        settings = self.cfg.get("monitoring", {}).get("gradients", {})
        self.readout = _fit_readout(
            z,
            z_next,
            states,
            next_states,
            self.readout_steps,
            seed=int(settings.get("readout_seed", 12345)),
        )
        self._readout_event = event_key


def _array_key(array):
    digest = hashlib.sha1(array.tobytes()).hexdigest()
    return f"truth:{array.shape}:{digest}"


def _calibration(sim, settings):
    n = int(settings.get("calibration_n", 2048))
    rng = np.random.default_rng(int(settings.get("calibration_seed", 12345)))
    states = sim.sample_state(n, rng)
    actions = sim.sample_action(n, rng)
    disturbances = sim.sample_disturbance(n, rng)
    next_states = sim.step(states, actions, disturbances)
    return (
        torch.as_tensor(states, dtype=torch.float32),
        torch.as_tensor(next_states, dtype=torch.float32),
        torch.as_tensor(actions, dtype=torch.float32),
    )


def _fit_readout(z, z_next, states, next_states, steps, seed):
    """Fit a probe without changing the caller's random state."""
    device = z.device
    targets = torch.cat((states.to(device), next_states.to(device)))
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        return diagnostics.fit_probe(
            torch.cat((z, z_next)),
            targets,
            steps,
            seed=seed,
        )
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def _device(module):
    return next(module.parameters(), next(module.buffers(), torch.tensor(0))).device


def _encode(encoder, states):
    device = _device(encoder)
    with torch.inference_mode():
        return encoder(torch.as_tensor(states, dtype=torch.float32, device=device)).cpu().numpy()


def _encode_tensor(encoder, states):
    device = _device(encoder)
    was_training = encoder.training
    encoder.eval()
    with torch.inference_mode():
        result = encoder(states.to(device))
    encoder.train(was_training)
    return result


def _predict(encoder, predictor, states, actions):
    device = _device(predictor)
    with torch.inference_mode():
        s = torch.as_tensor(states, dtype=torch.float32, device=device)
        a = torch.as_tensor(actions, dtype=torch.float32, device=device)[:, None]
        z = encoder(s)
        return predictor(z, a).cpu().numpy()


def _readout(readout, latent, device):
    readout_device = getattr(readout, "device", device)
    with torch.inference_mode():
        value = readout(
            torch.as_tensor(latent, dtype=torch.float32, device=readout_device)
        )
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _readout_tensor(readout, latent):
    """Apply a differentiable readout while preserving the computation graph."""
    readout_device = getattr(readout, "device", latent.device)
    return readout(latent.to(readout_device))
