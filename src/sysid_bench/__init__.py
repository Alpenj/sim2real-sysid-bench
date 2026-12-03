"""Robot-agnostic Automated System Identification (SysID) benchmark in MuJoCo."""

from .benchmark import DEFAULT_TRUE_PARAMS, run_sysid_ablation_benchmark
from .config import PARAM_BOUNDS, PARAM_NAMES, RobotSpec, SysIdParams, default_panda_spec
from .excitation import TrajectoryCommand, generate_held_out_validation, generate_multisine_excitation
from .optimizer import OptimizationResult, run_hybrid_sysid
from .simulator import build_robot_model, compute_telemetry_rmse, export_calibrated_mjcf, rollout_trajectory
from .telemetry import (
    TelemetryLog,
    export_as_lerobot_jsonl,
    load_lerobot_csv_or_jsonl,
    load_telemetry_jsonl,
    save_telemetry_jsonl,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_TRUE_PARAMS",
    "OptimizationResult",
    "PARAM_BOUNDS",
    "PARAM_NAMES",
    "RobotSpec",
    "SysIdParams",
    "TelemetryLog",
    "TrajectoryCommand",
    "build_robot_model",
    "compute_telemetry_rmse",
    "default_panda_spec",
    "export_as_lerobot_jsonl",
    "export_calibrated_mjcf",
    "generate_held_out_validation",
    "generate_multisine_excitation",
    "load_lerobot_csv_or_jsonl",
    "load_telemetry_jsonl",
    "rollout_trajectory",
    "run_hybrid_sysid",
    "run_sysid_ablation_benchmark",
    "save_telemetry_jsonl",
]
