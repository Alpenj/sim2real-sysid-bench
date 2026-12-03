"""Noise-robustness & identifiability ablation benchmark on official Franka Emika Panda."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .config import PARAM_NAMES, RobotSpec, SysIdParams, default_panda_spec
from .excitation import generate_held_out_validation, generate_multisine_excitation
from .optimizer import run_hybrid_sysid
from .simulator import (
    apply_params_inplace,
    build_robot_model,
    capture_base_snapshot,
    compute_telemetry_rmse,
    export_calibrated_mjcf,
    rollout_trajectory,
)

DEFAULT_TRUE_PARAMS = SysIdParams(
    damping_scale=1.85,
    frictionloss_scale=2.10,
    armature_scale=1.75,
    mass_scale=1.18,
    kp_scale=0.78,
    actuator_delay_ms=14.0,
)


def compute_param_errors_pct(true_p: SysIdParams, est_p: SysIdParams) -> dict[str, float]:
    """Per-parameter relative estimation error (%) against ground-truth Real Proxy."""
    t_vec = true_p.to_vector()
    e_vec = est_p.to_vector()
    errs: dict[str, float] = {}
    for i, name in enumerate(PARAM_NAMES):
        denom = max(abs(float(t_vec[i])), 1e-6)
        errs[name] = round(abs(float(e_vec[i] - t_vec[i])) / denom * 100.0, 2)
    return errs


def run_sysid_ablation_benchmark(
    robot: RobotSpec | None = None,
    true_params: SysIdParams = DEFAULT_TRUE_PARAMS,
    noise_levels: tuple[float, ...] = (0.0, 0.01, 0.03),
    seeds: tuple[int, ...] = (42, 43, 44),
    duration_s: float = 4.0,
    workers: int | None = None,
    de_maxiter: int = 18,
    de_popsize: int = 8,
    ls_max_nfev: int = 45,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full 3-noise x 3-seed SysID benchmark with strictly disjoint held-out validation."""
    spec = robot or default_panda_spec()
    train_traj = generate_multisine_excitation(spec, duration_s=duration_s, seed=101)
    val_traj = generate_held_out_validation(spec, duration_s=duration_s, seed=999)

    # Build nominal & target (Real Proxy) models
    nom_model = build_robot_model(spec, SysIdParams())
    nom_snap = capture_base_snapshot(nom_model, spec)
    true_model = build_robot_model(spec, true_params)
    true_snap = capture_base_snapshot(true_model, spec)

    # Clean held-out ground-truth & nominal baseline
    target_val_log, _ = rollout_trajectory(
        true_model, true_snap, spec, val_traj, delay_ms=true_params.actuator_delay_ms, noise_level=0.0
    )
    nominal_val_log, _ = rollout_trajectory(nom_model, nom_snap, spec, val_traj, delay_ms=0.0, noise_level=0.0)
    nominal_held_out = compute_telemetry_rmse(target_val_log, nominal_val_log)

    runs: list[dict[str, Any]] = []
    calibrated_params_by_key: dict[tuple[float, int], SysIdParams] = {}

    for noise in noise_levels:
        for seed in seeds:
            noise_seed = int(seed * 1000 + round(noise * 1000))
            target_train_log, _ = rollout_trajectory(
                true_model,
                true_snap,
                spec,
                train_traj,
                delay_ms=true_params.actuator_delay_ms,
                noise_level=noise,
                noise_seed=noise_seed,
            )

            opt = run_hybrid_sysid(
                robot=spec,
                train_traj=train_traj,
                target_train_log=target_train_log,
                seed=seed,
                workers=workers,
                de_maxiter=de_maxiter,
                de_popsize=de_popsize,
                ls_max_nfev=ls_max_nfev,
            )

            # Evaluate calibrated model on strictly unseen held-out validation trajectory
            apply_params_inplace(nom_model, nom_snap, spec, opt.params)
            cal_val_log, _ = rollout_trajectory(
                nom_model, nom_snap, spec, val_traj, delay_ms=opt.params.actuator_delay_ms, noise_level=0.0
            )
            cal_held_out = compute_telemetry_rmse(target_val_log, cal_val_log)
            param_errs = compute_param_errors_pct(true_params, opt.params)

            q_red = (1.0 - cal_held_out["q_rmse_deg"] / max(nominal_held_out["q_rmse_deg"], 1e-9)) * 100.0
            dq_red = (1.0 - cal_held_out["dq_rmse_deg_s"] / max(nominal_held_out["dq_rmse_deg_s"], 1e-9)) * 100.0
            tau_red = (1.0 - cal_held_out["tau_rmse_nm"] / max(nominal_held_out["tau_rmse_nm"], 1e-9)) * 100.0

            calibrated_params_by_key[(noise, seed)] = opt.params
            runs.append(
                {
                    "noise_level": noise,
                    "noise_pct": round(noise * 100.0, 1),
                    "seed": seed,
                    "estimated_params": opt.params.to_dict(),
                    "param_error_pct": param_errs,
                    "mean_param_error_pct": round(float(np.mean(list(param_errs.values()))), 2),
                    "held_out_rmse": cal_held_out,
                    "held_out_improvement_pct": {
                        "q_rmse_deg": round(q_red, 2),
                        "dq_rmse_deg_s": round(dq_red, 2),
                        "tau_rmse_nm": round(tau_red, 2),
                    },
                    "optimizer_stats": {
                        "stage1_loss": opt.stage1_loss,
                        "stage2_loss": opt.stage2_loss,
                        "stage1_nfev": opt.stage1_nfev,
                        "stage2_nfev": opt.stage2_nfev,
                        "jacobian_condition_number": opt.jacobian_condition_number,
                        "param_sensitivity_norms": opt.param_sensitivity_norms,
                        "max_collinear_pair": list(opt.max_collinear_pair),
                    },
                }
            )

    # Restore nominal model before summary/export
    apply_params_inplace(nom_model, nom_snap, spec, SysIdParams())

    # Aggregate per noise level + rank parameters by high-noise instability
    by_noise: list[dict[str, Any]] = []
    for noise in noise_levels:
        sub = [r for r in runs if abs(r["noise_level"] - noise) < 1e-9]
        p_err_mean = {
            k: round(float(np.mean([r["param_error_pct"][k] for r in sub])), 2) for k in PARAM_NAMES
        }
        p_err_std = {
            k: round(float(np.std([r["param_error_pct"][k] for r in sub])), 2) for k in PARAM_NAMES
        }
        p_est_mean = {
            k: round(float(np.mean([r["estimated_params"][k] for r in sub])), 4) for k in PARAM_NAMES
        }
        p_est_std = {
            k: round(float(np.std([r["estimated_params"][k] for r in sub])), 4) for k in PARAM_NAMES
        }
        by_noise.append(
            {
                "noise_level": noise,
                "noise_pct": round(noise * 100.0, 1),
                "n_seeds": len(sub),
                "held_out_q_rmse_deg_mean": round(float(np.mean([r["held_out_rmse"]["q_rmse_deg"] for r in sub])), 4),
                "held_out_q_rmse_deg_std": round(float(np.std([r["held_out_rmse"]["q_rmse_deg"] for r in sub])), 4),
                "held_out_dq_rmse_deg_s_mean": round(
                    float(np.mean([r["held_out_rmse"]["dq_rmse_deg_s"] for r in sub])), 4
                ),
                "held_out_tau_rmse_nm_mean": round(float(np.mean([r["held_out_rmse"]["tau_rmse_nm"] for r in sub])), 4),
                "q_improvement_pct_mean": round(
                    float(np.mean([r["held_out_improvement_pct"]["q_rmse_deg"] for r in sub])), 2
                ),
                "dq_improvement_pct_mean": round(
                    float(np.mean([r["held_out_improvement_pct"]["dq_rmse_deg_s"] for r in sub])), 2
                ),
                "tau_improvement_pct_mean": round(
                    float(np.mean([r["held_out_improvement_pct"]["tau_rmse_nm"] for r in sub])), 2
                ),
                "param_est_mean": p_est_mean,
                "param_est_std": p_est_std,
                "param_error_pct_mean": p_err_mean,
                "param_error_pct_std": p_err_std,
                "mean_param_error_pct": round(float(np.mean(list(p_err_mean.values()))), 2),
            }
        )

    # Unidentifiability ranking: sort parameters by highest mean error at max noise level
    max_noise_row = by_noise[-1]
    unidentifiability_ranking = sorted(
        (
            {
                "param": k,
                "error_pct_at_max_noise": max_noise_row["param_error_pct_mean"][k],
                "error_std_at_max_noise": max_noise_row["param_error_pct_std"][k],
                "error_pct_at_zero_noise": by_noise[0]["param_error_pct_mean"][k],
                "sensitivity_norm_zero_noise": runs[0]["optimizer_stats"]["param_sensitivity_norms"][k],
            }
            for k in PARAM_NAMES
        ),
        key=lambda x: x["error_pct_at_max_noise"],
        reverse=True,
    )

    # Export calibrated_model.xml (using realistic 1% noise seed=seeds[0] if present, else first run)
    rep_noise = 0.01 if 0.01 in noise_levels else noise_levels[0]
    rep_seed = seeds[0]
    rep_params = calibrated_params_by_key[(rep_noise, rep_seed)]
    calibrated_xml_verified = False
    calibrated_xml_path_str = ""
    if output_dir is not None:
        xml_path = export_calibrated_mjcf(spec, rep_params, output_dir / "calibrated_model.xml")
        # Immediately verify exported XML compiles cleanly with MuJoCo
        compiled = mujoco.MjModel.from_xml_path(str(xml_path))
        calibrated_xml_verified = compiled.nq > 0 and compiled.nu > 0
        calibrated_xml_path_str = str(xml_path)

    report = {
        "robot": spec.name,
        "n_dof": spec.n_dof,
        "duration_s": duration_s,
        "control_dt_s": spec.control_dt_s,
        "physics_dt_s": spec.physics_dt_s,
        "true_params": true_params.to_dict(),
        "nominal_held_out_rmse": nominal_held_out,
        "representative_export": {
            "noise_level": rep_noise,
            "seed": rep_seed,
            "params": rep_params.to_dict(),
            "calibrated_model_xml": calibrated_xml_path_str,
            "xml_compile_verified": calibrated_xml_verified,
        },
        "summary_by_noise": by_noise,
        "unidentifiability_ranking": unidentifiability_ranking,
        "runs": runs,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "sysid_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
