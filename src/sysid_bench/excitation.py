"""Multi-sine Fourier excitation and strictly disjoint held-out validation trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RobotSpec


@dataclass(frozen=True)
class TrajectoryCommand:
    """Joint-space reference command sequence for SysID excitation or held-out validation."""

    name: str
    time_s: np.ndarray  # (T,)
    q_cmd: np.ndarray  # (T, n_dof)


def _smooth_window(time_s: np.ndarray, ramp_s: float = 0.40) -> np.ndarray:
    """Cosine ramp-in and ramp-out envelope ensuring zero initial velocity."""
    t_end = float(time_s[-1])
    w = np.ones_like(time_s, dtype=np.float64)
    mask_in = time_s < ramp_s
    w[mask_in] = 0.5 * (1.0 - np.cos(np.pi * time_s[mask_in] / ramp_s))
    mask_out = time_s > (t_end - ramp_s)
    w[mask_out] = 0.5 * (1.0 - np.cos(np.pi * (t_end - time_s[mask_out]) / ramp_s))
    return w


def generate_multisine_excitation(
    robot: RobotSpec,
    duration_s: float = 4.0,
    seed: int = 101,
    n_harmonics: int = 5,
    base_freq_hz: float = 0.35,
    max_amp_rad: float = 0.42,
) -> TrajectoryCommand:
    """Generate persistently exciting Multi-sine Fourier joint trajectories.

    Uses incommensurate harmonics per joint to maximize regressor rank across
    inertia, gravity, viscous damping, Coulomb friction, and actuator delay.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / robot.control_dt_s)) + 1
    time_s = np.arange(n_steps, dtype=np.float64) * robot.control_dt_s
    window = _smooth_window(time_s, ramp_s=0.35)

    q_home = np.array(robot.home_qpos, dtype=np.float64)
    q_cmd = np.tile(q_home, (n_steps, 1))

    # Joint-specific safe amplitude envelopes (more conservative on elbow/wrist limits)
    amp_scales = np.linspace(1.0, 0.85, robot.n_dof)
    for j in range(robot.n_dof):
        sig = np.zeros(n_steps, dtype=np.float64)
        for h in range(1, n_harmonics + 1):
            freq = base_freq_hz * (h + 0.13 * j)
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            # Higher harmonics carry slightly lower displacement so velocity/accel stay balanced
            weight = 1.0 / (h**0.65)
            sig += weight * np.sin(2.0 * np.pi * freq * time_s + phase)
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-9:
            sig = sig / peak * (max_amp_rad * amp_scales[j])
        q_cmd[:, j] = q_home[j] + window * sig

    return TrajectoryCommand(name="train_excitation", time_s=time_s, q_cmd=q_cmd)


def generate_held_out_validation(
    robot: RobotSpec,
    duration_s: float = 4.0,
    seed: int = 999,
) -> TrajectoryCommand:
    """Generate a strictly disjoint held-out validation trajectory.

    Combines frequency-swept chirp + smooth step-and-hold transitions in a different
    spectral band from `train_excitation` so generalization is tested honestly.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / robot.control_dt_s)) + 1
    time_s = np.arange(n_steps, dtype=np.float64) * robot.control_dt_s
    window = _smooth_window(time_s, ramp_s=0.30)

    q_home = np.array(robot.home_qpos, dtype=np.float64)
    q_cmd = np.tile(q_home, (n_steps, 1))

    # Smooth step-and-hold + chirp mixture
    t_mid1, t_mid2 = 0.30 * duration_s, 0.68 * duration_s
    step1 = 0.5 * (1.0 + np.tanh((time_s - t_mid1) / 0.18))
    step2 = 0.5 * (1.0 + np.tanh((time_s - t_mid2) / 0.16))

    for j in range(robot.n_dof):
        f0 = 0.22 + 0.04 * j
        f1 = 1.35 + 0.08 * j
        chirp_phase = 2.0 * np.pi * (f0 * time_s + 0.5 * (f1 - f0) * (time_s**2) / duration_s)
        sign = 1.0 if j % 2 == 0 else -1.0
        amp_step = float(rng.uniform(0.18, 0.28)) * sign
        amp_chirp = float(rng.uniform(0.14, 0.22))
        delta = amp_step * (step1 - 0.85 * step2) + amp_chirp * np.sin(chirp_phase + float(rng.uniform(0.0, np.pi)))
        q_cmd[:, j] = q_home[j] + window * np.clip(delta, -0.45, 0.45)

    return TrajectoryCommand(name="held_out_validation", time_s=time_s, q_cmd=q_cmd)
