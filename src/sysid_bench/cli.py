"""CLI entrypoint for `sim2real-sysid`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import DEFAULT_TRUE_PARAMS, run_sysid_ablation_benchmark
from .config import SysIdParams, default_panda_spec
from .excitation import generate_held_out_validation
from .simulator import build_robot_model, capture_base_snapshot, rollout_trajectory
from .visualization import (
    plot_parameter_recovery_and_noise,
    plot_trajectory_fit,
    render_before_after_video,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robot-Agnostic Automated System Identification Benchmark")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for reports and charts")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes for Differential Evolution")
    parser.add_argument("--duration", type=float, default=4.0, help="Trajectory duration in seconds")
    parser.add_argument("--fast", action="store_true", help="Fast smoke mode (2 noise levels, 1 seed)")
    parser.add_argument("--skip-video", action="store_true", help="Skip MP4 offscreen rendering")
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    robot = default_panda_spec()

    noise_levels = (0.0, 0.01) if args.fast else (0.0, 0.01, 0.03)
    seeds = (42,) if args.fast else (42, 43, 44)
    de_maxiter = 8 if args.fast else 18
    de_popsize = 5 if args.fast else 8

    print(f"[SysID] Running {robot.name} ablation: noise={noise_levels}, seeds={seeds}...")
    report = run_sysid_ablation_benchmark(
        robot=robot,
        true_params=DEFAULT_TRUE_PARAMS,
        noise_levels=noise_levels,
        seeds=seeds,
        duration_s=args.duration,
        workers=args.workers,
        de_maxiter=de_maxiter,
        de_popsize=de_popsize,
        output_dir=out_dir,
    )

    nom = report["nominal_held_out_rmse"]
    print(f"  Nominal Held-Out RMSE: q={nom['q_rmse_deg']:.3f} deg, dq={nom['dq_rmse_deg_s']:.3f} deg/s, tau={nom['tau_rmse_nm']:.3f} N*m")
    for row in report["summary_by_noise"]:
        print(
            f"  Noise {row['noise_pct']:4.1f}% -> Held-Out q_RMSE={row['held_out_q_rmse_deg_mean']:.3f} deg "
            f"(-{row['q_improvement_pct_mean']:.1f}%), tau_RMSE={row['held_out_tau_rmse_nm_mean']:.3f} N*m "
            f"(-{row['tau_improvement_pct_mean']:.1f}%), mean_param_err={row['mean_param_error_pct']:.2f}%"
        )

    # Render held-out trajectory fit chart (representative 1% noise calibrated params)
    rep_dict = report["representative_export"]["params"]
    rep_params = SysIdParams(**rep_dict)
    val_traj = generate_held_out_validation(robot, duration_s=args.duration, seed=999)

    true_m = build_robot_model(robot, DEFAULT_TRUE_PARAMS)
    true_s = capture_base_snapshot(true_m, robot)
    target_val, _ = rollout_trajectory(true_m, true_s, robot, val_traj, delay_ms=DEFAULT_TRUE_PARAMS.actuator_delay_ms)

    nom_m = build_robot_model(robot, SysIdParams())
    nom_s = capture_base_snapshot(nom_m, robot)
    nom_val, _ = rollout_trajectory(nom_m, nom_s, robot, val_traj, delay_ms=0.0)

    cal_m = build_robot_model(robot, rep_params)
    cal_s = capture_base_snapshot(cal_m, robot)
    cal_val, _ = rollout_trajectory(cal_m, cal_s, robot, val_traj, delay_ms=rep_params.actuator_delay_ms)

    plot_trajectory_fit(
        target_val,
        nom_val,
        cal_val,
        out_dir / "sysid_trajectory_fit.png",
        noise_label=f"{report['representative_export']['noise_level'] * 100:.1f}% Sensor Noise",
    )
    plot_parameter_recovery_and_noise(report, out_dir / "parameter_recovery_and_noise.png")

    if not args.skip_video:
        print("[SysID] Rendering Before/After Franka Panda offscreen MP4...")
        render_before_after_video(
            robot,
            val_traj,
            DEFAULT_TRUE_PARAMS,
            rep_params,
            out_dir / "comparison_panda_sysid_before_after.mp4",
            preview_png=out_dir / "video_frame_preview.png",
        )
    print(f"[SysID] Complete. Artifacts saved under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
