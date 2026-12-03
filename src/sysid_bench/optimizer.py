"""2-Stage Hybrid Multi-Core SysID Optimizer (Differential Evolution + Trust-Region Least Squares)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .config import PARAM_BOUNDS, PARAM_NAMES, RobotSpec, SysIdParams
from .excitation import TrajectoryCommand
from .simulator import (
    ModelBaseSnapshot,
    apply_params_inplace,
    build_robot_model,
    capture_base_snapshot,
    rollout_trajectory,
)
from .telemetry import TelemetryLog

# Process-local worker cache for multiprocessing Differential Evolution
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(robot: RobotSpec, traj: TrajectoryCommand, target_log: TelemetryLog, w_dq: float) -> None:
    model = build_robot_model(robot, SysIdParams())
    snap = capture_base_snapshot(model, robot)
    q_scale = float(np.maximum(np.std(target_log.q_meas), 0.15))
    dq_scale = float(np.maximum(np.std(target_log.dq_meas), 0.40))
    _WORKER_STATE["robot"] = robot
    _WORKER_STATE["traj"] = traj
    _WORKER_STATE["target_log"] = target_log
    _WORKER_STATE["model"] = model
    _WORKER_STATE["snap"] = snap
    _WORKER_STATE["q_scale"] = q_scale
    _WORKER_STATE["dq_scale"] = dq_scale
    _WORKER_STATE["w_dq"] = w_dq


def _residual_vector(
    vec: np.ndarray,
    model: mujoco.MjModel,
    snap: ModelBaseSnapshot,
    robot: RobotSpec,
    traj: TrajectoryCommand,
    target_log: TelemetryLog,
    q_scale: float,
    dq_scale: float,
    w_dq: float,
) -> np.ndarray:
    params = SysIdParams.from_vector(vec)
    apply_params_inplace(model, snap, robot, params)
    pred, _ = rollout_trajectory(model, snap, robot, traj, delay_ms=params.actuator_delay_ms)
    r_q = (pred.q_meas - target_log.q_meas).ravel() / q_scale
    r_dq = w_dq * (pred.dq_meas - target_log.dq_meas).ravel() / dq_scale
    return np.concatenate([r_q, r_dq])


def _de_objective_worker(vec: np.ndarray) -> float:
    res = _residual_vector(
        vec,
        _WORKER_STATE["model"],
        _WORKER_STATE["snap"],
        _WORKER_STATE["robot"],
        _WORKER_STATE["traj"],
        _WORKER_STATE["target_log"],
        _WORKER_STATE["q_scale"],
        _WORKER_STATE["dq_scale"],
        _WORKER_STATE["w_dq"],
    )
    return float(np.sqrt(np.mean(res**2)))


@dataclass(frozen=True)
class OptimizationResult:
    """Output of 2-stage SysID optimization including Jacobian identifiability diagnostics."""

    params: SysIdParams
    stage1_loss: float
    stage2_loss: float
    stage1_nfev: int
    stage2_nfev: int
    jacobian_condition_number: float
    param_sensitivity_norms: dict[str, float]
    max_collinear_pair: tuple[str, str, float]


def _analyze_identifiability(jac: np.ndarray) -> tuple[float, dict[str, float], tuple[str, str, float]]:
    """Compute column-normalized Jacobian condition number, sensitivities, and collinearity."""
    # Scale columns by parameter range so delay_ms (0..32) and scale (~1) are comparable
    ranges = np.array([hi - lo for lo, hi in PARAM_BOUNDS], dtype=np.float64)
    j_scaled = jac * ranges[None, :]
    col_norms = np.linalg.norm(j_scaled, axis=0)
    sens = {name: round(float(col_norms[i]), 3) for i, name in enumerate(PARAM_NAMES)}

    # Normalized cosine similarity matrix between Jacobian columns (collinearity)
    safe_norms = np.maximum(col_norms, 1e-12)
    j_unit = j_scaled / safe_norms[None, :]
    svals = np.linalg.svd(j_unit, compute_uv=False)
    cond = float(svals[0] / max(svals[-1], 1e-12))

    corr = np.abs(j_unit.T @ j_unit)
    best_pair = (PARAM_NAMES[0], PARAM_NAMES[1], 0.0)
    for i in range(len(PARAM_NAMES)):
        for j in range(i + 1, len(PARAM_NAMES)):
            if float(corr[i, j]) > best_pair[2]:
                best_pair = (PARAM_NAMES[i], PARAM_NAMES[j], round(float(corr[i, j]), 4))
    return round(cond, 2), sens, best_pair


def run_hybrid_sysid(
    robot: RobotSpec,
    train_traj: TrajectoryCommand,
    target_train_log: TelemetryLog,
    seed: int = 42,
    workers: int | None = None,
    de_maxiter: int = 18,
    de_popsize: int = 8,
    ls_max_nfev: int = 45,
    w_dq: float = 0.65,
) -> OptimizationResult:
    """Run Stage 1 (multi-core Differential Evolution) + Stage 2 (Trust-Region Least Squares)."""
    n_workers = workers if workers is not None else min(8, max(1, (os.cpu_count() or 2) // 2))
    lb = np.array([b[0] for b in PARAM_BOUNDS], dtype=np.float64)
    ub = np.array([b[1] for b in PARAM_BOUNDS], dtype=np.float64)

    # Stage 1: Global search via Differential Evolution
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(robot, train_traj, target_train_log, w_dq),
        ) as pool:
            de_res = differential_evolution(
                _de_objective_worker,
                bounds=list(PARAM_BOUNDS),
                seed=seed,
                maxiter=de_maxiter,
                popsize=de_popsize,
                tol=1e-3,
                polish=False,
                updating="deferred",
                workers=pool.map,
            )
    else:
        _init_worker(robot, train_traj, target_train_log, w_dq)
        de_res = differential_evolution(
            _de_objective_worker,
            bounds=list(PARAM_BOUNDS),
            seed=seed,
            maxiter=de_maxiter,
            popsize=de_popsize,
            tol=1e-3,
            polish=False,
            updating="immediate",
            workers=1,
        )

    x0 = np.clip(np.asarray(de_res.x, dtype=np.float64), lb + 1e-6, ub - 1e-6)
    stage1_loss = float(de_res.fun)
    stage1_nfev = int(de_res.nfev)

    # Stage 2: Local Gauss-Newton / Trust-Region Reflective polish
    model = build_robot_model(robot, SysIdParams())
    snap = capture_base_snapshot(model, robot)
    q_scale = float(np.maximum(np.std(target_train_log.q_meas), 0.15))
    dq_scale = float(np.maximum(np.std(target_train_log.dq_meas), 0.40))

    def _ls_fun(vec: np.ndarray) -> np.ndarray:
        return _residual_vector(vec, model, snap, robot, train_traj, target_train_log, q_scale, dq_scale, w_dq)

    ls_res = least_squares(
        _ls_fun,
        x0=x0,
        bounds=(lb, ub),
        method="trf",
        diff_step=np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 5e-2], dtype=np.float64),
        ftol=1e-5,
        xtol=1e-5,
        max_nfev=ls_max_nfev,
    )
    stage2_loss = float(np.sqrt(np.mean(ls_res.fun**2)))
    cond, sens, max_pair = _analyze_identifiability(ls_res.jac)

    return OptimizationResult(
        params=SysIdParams.from_vector(ls_res.x),
        stage1_loss=round(stage1_loss, 6),
        stage2_loss=round(stage2_loss, 6),
        stage1_nfev=stage1_nfev,
        stage2_nfev=int(ls_res.nfev),
        jacobian_condition_number=cond,
        param_sensitivity_norms=sens,
        max_collinear_pair=max_pair,
    )
