"""Publication-grade visual evidence for SysID trajectory fit, parameter recovery, and MP4 video."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import PARAM_NAMES, RobotSpec, SysIdParams  # noqa: E402
from .excitation import TrajectoryCommand  # noqa: E402
from .simulator import (  # noqa: E402
    build_robot_model,
    capture_base_snapshot,
    compute_telemetry_rmse,
    rollout_trajectory,
)
from .telemetry import TelemetryLog  # noqa: E402

PARAM_SHORT_LABELS: dict[str, str] = {
    "damping_scale": "Damping\nScale",
    "frictionloss_scale": "Coulomb\nFriction",
    "armature_scale": "Rotor\nArmature",
    "mass_scale": "Link\nMass/Inertia",
    "kp_scale": "Actuator\nKp Scale",
    "actuator_delay_ms": "Actuator\nDelay (ms)",
}


def plot_trajectory_fit(
    target_log: TelemetryLog,
    nominal_log: TelemetryLog,
    calibrated_log: TelemetryLog,
    output_path: Path,
    joint_indices: tuple[int, int, int] = (1, 3, 5),
    noise_label: str = "1.0% Sensor Noise",
) -> Path:
    """Plot held-out validation trajectory fit (Target vs Nominal vs Calibrated) + residuals."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nom_rmse = compute_telemetry_rmse(target_log, nominal_log)
    cal_rmse = compute_telemetry_rmse(target_log, calibrated_log)
    t = target_log.time_s

    fig, axes = plt.subplots(2, len(joint_indices), figsize=(15.2, 7.6), sharex=True)
    fig.patch.set_facecolor("white")

    for col, j_idx in enumerate(joint_indices):
        jname = target_log.joint_names[j_idx]
        q_t = np.degrees(target_log.q_meas[:, j_idx])
        q_n = np.degrees(nominal_log.q_meas[:, j_idx])
        q_c = np.degrees(calibrated_log.q_meas[:, j_idx])

        ax_top = axes[0, col]
        ax_top.plot(t, q_t, color="#1A202C", linewidth=2.2, label="Target (Real Proxy)")
        ax_top.plot(t, q_n, color="#E53E3E", linewidth=1.6, linestyle="--", alpha=0.85, label="Nominal (Before SysID)")
        ax_top.plot(t, q_c, color="#2B6CB0", linewidth=1.8, alpha=0.95, label="Calibrated (After SysID)")
        ax_top.set_title(f"Held-Out Joint Trajectory: {jname}", fontsize=10.5, fontweight="bold")
        if col == 0:
            ax_top.set_ylabel("Joint Angle (deg)", fontsize=9.5, fontweight="bold")
            ax_top.legend(loc="best", fontsize=8.2, frameon=True)
        ax_top.grid(True, linestyle="--", alpha=0.35)

        ax_bot = axes[1, col]
        err_n = q_n - q_t
        err_c = q_c - q_t
        ax_bot.axhline(0.0, color="#718096", linewidth=1.0, linestyle=":")
        ax_bot.plot(t, err_n, color="#E53E3E", linewidth=1.5, alpha=0.85, label=f"Nominal Err (RMSE {np.sqrt(np.mean(err_n**2)):.2f}°)")
        ax_bot.plot(t, err_c, color="#2B6CB0", linewidth=1.7, label=f"Calibrated Err (RMSE {np.sqrt(np.mean(err_c**2)):.2f}°)")
        ax_bot.set_xlabel("Time (s)", fontsize=9.5, fontweight="bold")
        if col == 0:
            ax_bot.set_ylabel("Tracking Residual (deg)", fontsize=9.5, fontweight="bold")
        ax_bot.legend(loc="best", fontsize=8.0, frameon=True)
        ax_bot.grid(True, linestyle="--", alpha=0.35)

    q_imp = (1.0 - cal_rmse["q_rmse_deg"] / max(nom_rmse["q_rmse_deg"], 1e-9)) * 100.0
    tau_imp = (1.0 - cal_rmse["tau_rmse_nm"] / max(nom_rmse["tau_rmse_nm"], 1e-9)) * 100.0
    fig.suptitle(
        f"Franka Emika Panda Held-Out Validation Fit ({noise_label}) — "
        f"q_RMSE: {nom_rmse['q_rmse_deg']:.2f}° → {cal_rmse['q_rmse_deg']:.2f}° (-{q_imp:.1f}%) | "
        f"tau_RMSE: {nom_rmse['tau_rmse_nm']:.2f} → {cal_rmse['tau_rmse_nm']:.2f} N·m (-{tau_imp:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_parameter_recovery_and_noise(report: dict[str, Any], output_path: Path) -> Path:
    """Plot 6-parameter recovery accuracy and noise-robustness / identifiability degradation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    true_p = report["true_params"]
    by_noise = report["summary_by_noise"]
    nom_rmse = report["nominal_held_out_rmse"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Normalized Parameter Recovery (Estimated / True, target = 1.0) across 0/1/3% noise
    x = np.arange(len(PARAM_NAMES))
    w = 0.24
    colors = ["#2F855A", "#3182CE", "#DD6B20"]

    ax1.axhline(1.0, color="#1A202C", linewidth=1.6, linestyle="--", label="Ground-Truth Target (1.00×)")
    for idx, row in enumerate(by_noise):
        ratios = [row["param_est_mean"][k] / max(abs(true_p[k]), 1e-9) for k in PARAM_NAMES]
        stds = [row["param_est_std"][k] / max(abs(true_p[k]), 1e-9) for k in PARAM_NAMES]
        offset = (idx - (len(by_noise) - 1) / 2.0) * w
        bars = ax1.bar(
            x + offset,
            ratios,
            width=w,
            yerr=stds,
            capsize=3,
            color=colors[idx % len(colors)],
            alpha=0.90,
            label=f"SysID ({row['noise_pct']:.0f}% Noise, n={row['n_seeds']})",
        )
        if idx == len(by_noise) - 1:
            for b_i, bar in enumerate(bars):
                err_pct = row["param_error_pct_mean"][PARAM_NAMES[b_i]]
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + stds[b_i] + 0.035,
                    f"±{err_pct:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#7B341E",
                    fontweight="bold",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([PARAM_SHORT_LABELS[k] for k in PARAM_NAMES], fontsize=9)
    ax1.set_ylabel("Estimated / Ground-Truth Ratio (1.0 = Exact)", fontsize=9.5, fontweight="bold")
    ax1.set_title("6-Axis Physical Parameter Recovery Across Sensor Noise Levels", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_ylim(0.0, 1.55)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: Held-out q_RMSE (deg) & Mean Param Error (%) vs Sensor Noise
    noises = [r["noise_pct"] for r in by_noise]
    q_rmses = [r["held_out_q_rmse_deg_mean"] for r in by_noise]
    q_stds = [r["held_out_q_rmse_deg_std"] for r in by_noise]
    p_errs = [r["mean_param_error_pct"] for r in by_noise]

    ax2.axhline(
        nom_rmse["q_rmse_deg"],
        color="#E53E3E",
        linestyle="--",
        linewidth=1.6,
        label=f"Nominal Before SysID ({nom_rmse['q_rmse_deg']:.2f}°)",
    )
    l1 = ax2.errorbar(
        noises,
        q_rmses,
        yerr=q_stds,
        color="#2B6CB0",
        marker="o",
        linewidth=2.2,
        markersize=7,
        capsize=4,
        label="Calibrated Held-Out q_RMSE (deg)",
    )
    ax2.set_xlabel("Injected Sensor Noise Level (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Held-Out Joint q_RMSE (deg)", fontsize=9.5, fontweight="bold", color="#2B6CB0")
    ax2.tick_params(axis="y", labelcolor="#2B6CB0")
    ax2.set_xticks(noises)
    ax2.set_xticklabels([f"{n:.0f}%" for n in noises], fontsize=9.5)
    ax2.set_ylim(0.0, max(nom_rmse["q_rmse_deg"] * 1.18, 1.0))
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(
        noises,
        p_errs,
        color="#C05621",
        marker="s",
        linewidth=2.0,
        markersize=6.5,
        linestyle="-.",
        label="Mean Param Recovery Error (%)",
    )
    ax2_r.set_ylabel("Mean Parameter Estimation Error (%)", fontsize=9.5, fontweight="bold", color="#C05621")
    ax2_r.tick_params(axis="y", labelcolor="#C05621")
    ax2_r.set_ylim(0.0, max(25.0, max(p_errs) * 1.45))

    # Annotate top unidentifiable parameter
    worst = report["unidentifiability_ranking"][0]
    ax2.set_title(
        f"Noise Robustness & Unidentifiability\n(Most Sensitive at 3%: {worst['param']} ±{worst['error_pct_at_max_noise']:.1f}%)",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=8.3, frameon=True)
    _ = (l1, l2)

    fig.suptitle(
        "Franka Emika Panda Automatic SysID — Parameter Recovery & Sensor Noise Ablation (3 Seeds / Level)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _annotate_hud(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    badge: str,
    badge_color: tuple[int, int, int],
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    draw.rectangle([0, 0, w, 54], fill=(14, 18, 24, 215))
    draw.text((10, 6), title, fill=(242, 246, 250, 255))
    draw.text((10, 28), subtitle, fill=(195, 212, 228, 255))
    draw.rectangle([w - 118, 6, w - 8, 26], fill=(*badge_color, 235))
    draw.text((w - 110, 10), badge, fill=(255, 255, 255, 255))
    return np.asarray(img)


def render_before_after_video(
    robot: RobotSpec,
    val_traj: TrajectoryCommand,
    true_params: SysIdParams,
    calibrated_params: SysIdParams,
    output_mp4: Path,
    preview_png: Path | None = None,
    fps: int = 25,
) -> Path:
    """Render side-by-side Nominal (Before) vs Calibrated (After) Panda tracking video with HUD."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    true_m = build_robot_model(robot, true_params)
    true_s = capture_base_snapshot(true_m, robot)
    target_log, _ = rollout_trajectory(true_m, true_s, robot, val_traj, delay_ms=true_params.actuator_delay_ms)

    nom_m = build_robot_model(robot, SysIdParams())
    nom_s = capture_base_snapshot(nom_m, robot)
    nom_log, nom_frames = rollout_trajectory(
        nom_m, nom_s, robot, val_traj, delay_ms=0.0, record_frames=True, frame_stride=4
    )

    cal_m = build_robot_model(robot, calibrated_params)
    cal_s = capture_base_snapshot(cal_m, robot)
    cal_log, cal_frames = rollout_trajectory(
        cal_m,
        cal_s,
        robot,
        val_traj,
        delay_ms=calibrated_params.actuator_delay_ms,
        record_frames=True,
        frame_stride=4,
    )

    composed: list[np.ndarray] = []
    n_frames = min(len(nom_frames), len(cal_frames))
    for f_idx in range(n_frames):
        step_idx = min(f_idx * 4, target_log.n_steps - 1)
        t_s = float(target_log.time_s[step_idx])
        nom_q_err = float(np.sqrt(np.mean(np.degrees(nom_log.q_meas[step_idx] - target_log.q_meas[step_idx]) ** 2)))
        nom_tau_err = float(np.sqrt(np.mean((nom_log.tau_meas[step_idx] - target_log.tau_meas[step_idx]) ** 2)))
        cal_q_err = float(np.sqrt(np.mean(np.degrees(cal_log.q_meas[step_idx] - target_log.q_meas[step_idx]) ** 2)))
        cal_tau_err = float(np.sqrt(np.mean((cal_log.tau_meas[step_idx] - target_log.tau_meas[step_idx]) ** 2)))

        lf = _annotate_hud(
            nom_frames[f_idx],
            title="BEFORE SysID: Nominal Panda MJCF",
            subtitle=f"t={t_s:.2f}s | q_err={nom_q_err:.2f} deg | tau_err={nom_tau_err:.2f} N*m",
            badge="BEFORE (GAP)",
            badge_color=(196, 48, 43),
        )
        rf = _annotate_hud(
            cal_frames[f_idx],
            title="AFTER SysID: Calibrated Panda MJCF",
            subtitle=f"t={t_s:.2f}s | q_err={cal_q_err:.2f} deg | tau_err={cal_tau_err:.2f} N*m",
            badge="AFTER (CALIB)",
            badge_color=(34, 139, 84),
        )
        divider = np.full((lf.shape[0], 4, 3), 38, dtype=np.uint8)
        composed.append(np.concatenate([lf, divider, rf], axis=1))

    imageio.mimsave(str(output_mp4), composed, fps=fps, macro_block_size=1)
    if preview_png is not None and composed:
        mid = len(composed) // 2
        Image.fromarray(composed[mid]).save(preview_png)
    return output_mp4
