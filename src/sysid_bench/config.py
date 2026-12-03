"""Robot-agnostic schemas and default Franka Emika Panda specification for SysID."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PARAM_NAMES: tuple[str, ...] = (
    "damping_scale",
    "frictionloss_scale",
    "armature_scale",
    "mass_scale",
    "kp_scale",
    "actuator_delay_ms",
)

PARAM_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.30, 3.00),  # damping_scale
    (0.20, 3.50),  # frictionloss_scale
    (0.30, 3.00),  # armature_scale
    (0.70, 1.40),  # mass_scale
    (0.50, 1.60),  # kp_scale
    (0.00, 32.00),  # actuator_delay_ms
)


@dataclass(frozen=True)
class SysIdParams:
    """6-axis physical & actuator parameters identified by the SysID pipeline."""

    damping_scale: float = 1.0
    frictionloss_scale: float = 1.0
    armature_scale: float = 1.0
    mass_scale: float = 1.0
    kp_scale: float = 1.0
    actuator_delay_ms: float = 0.0

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.damping_scale,
                self.frictionloss_scale,
                self.armature_scale,
                self.mass_scale,
                self.kp_scale,
                self.actuator_delay_ms,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> SysIdParams:
        return cls(
            damping_scale=float(vec[0]),
            frictionloss_scale=float(vec[1]),
            armature_scale=float(vec[2]),
            mass_scale=float(vec[3]),
            kp_scale=float(vec[4]),
            actuator_delay_ms=float(vec[5]),
        )

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class RobotSpec:
    """Robot-agnostic MJCF descriptor enabling SysID on any articulated manipulator."""

    name: str
    scene_xml: Path
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    home_qpos: tuple[float, ...]
    nominal_kp: tuple[float, ...]
    nominal_kd: tuple[float, ...]
    nominal_damping: tuple[float, ...]
    nominal_frictionloss: tuple[float, ...]
    nominal_armature: tuple[float, ...]
    control_dt_s: float = 0.01  # 100 Hz telemetry/control rate
    physics_dt_s: float = 0.002  # 500 Hz MuJoCo integrator
    camera_name: str = "sysid_overview"

    @property
    def n_dof(self) -> int:
        return len(self.joint_names)


def default_panda_scene_path() -> Path:
    """Return path to official Franka Emika Panda scene.xml fetched into third_party/."""
    return (
        Path(__file__).resolve().parents[2]
        / "third_party"
        / "mujoco_menagerie"
        / "franka_emika_panda"
        / "scene.xml"
    )


def default_panda_spec(scene_xml: Path | None = None) -> RobotSpec:
    """7-DoF Franka Emika Panda compliant joint-impedance SysID specification."""
    return RobotSpec(
        name="franka_emika_panda",
        scene_xml=scene_xml or default_panda_scene_path(),
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"),
        actuator_names=("actuator1", "actuator2", "actuator3", "actuator4", "actuator5", "actuator6", "actuator7"),
        home_qpos=(0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853),
        # Realistic compliant impedance PD gains (N*m/rad, N*m*s/rad) so physical dynamics are observable
        nominal_kp=(220.0, 220.0, 180.0, 180.0, 110.0, 110.0, 80.0),
        nominal_kd=(18.0, 18.0, 14.0, 14.0, 9.0, 9.0, 7.0),
        nominal_damping=(2.2, 2.2, 1.8, 1.8, 1.2, 1.0, 0.8),
        nominal_frictionloss=(1.6, 1.8, 1.4, 1.4, 1.0, 0.9, 0.7),
        nominal_armature=(0.18, 0.18, 0.15, 0.15, 0.10, 0.10, 0.08),
        control_dt_s=0.01,
        physics_dt_s=0.002,
    )
