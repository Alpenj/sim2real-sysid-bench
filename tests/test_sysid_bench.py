"""Unit and integration tests for sim2real-sysid-bench."""

from __future__ import annotations

import csv
from pathlib import Path

import mujoco
import numpy as np

from sysid_bench.benchmark import DEFAULT_TRUE_PARAMS, compute_param_errors_pct, run_sysid_ablation_benchmark
from sysid_bench.cli import main as cli_main
from sysid_bench.config import RobotSpec, SysIdParams, default_panda_spec
from sysid_bench.excitation import generate_held_out_validation, generate_multisine_excitation
from sysid_bench.optimizer import run_hybrid_sysid
from sysid_bench.simulator import (
    apply_params_inplace,
    build_robot_model,
    capture_base_snapshot,
    compute_telemetry_rmse,
    export_calibrated_mjcf,
    rollout_trajectory,
)
from sysid_bench.telemetry import (
    export_as_lerobot_jsonl,
    load_lerobot_csv_or_jsonl,
    load_telemetry_jsonl,
    save_telemetry_jsonl,
)


def test_excitation_and_held_out_are_deterministic_and_disjoint() -> None:
    robot = default_panda_spec()
    t1 = generate_multisine_excitation(robot, duration_s=2.0, seed=101)
    t2 = generate_multisine_excitation(robot, duration_s=2.0, seed=101)
    val = generate_held_out_validation(robot, duration_s=2.0, seed=999)

    assert np.allclose(t1.q_cmd, t2.q_cmd)
    assert t1.q_cmd.shape == (201, 7)
    assert val.q_cmd.shape == (201, 7)
    # Must start at home pose (zero-velocity ramp)
    assert np.allclose(t1.q_cmd[0], robot.home_qpos, atol=1e-9)
    assert np.allclose(val.q_cmd[0], robot.home_qpos, atol=1e-9)
    # Held-out trajectory must differ substantially from training excitation
    assert float(np.sqrt(np.mean((t1.q_cmd - val.q_cmd) ** 2))) > 0.08


def test_telemetry_jsonl_and_lerobot_adapters(tmp_path: Path) -> None:
    robot = default_panda_spec()
    traj = generate_multisine_excitation(robot, duration_s=0.5, seed=7)
    model = build_robot_model(robot, SysIdParams())
    snap = capture_base_snapshot(model, robot)
    log, _ = rollout_trajectory(model, snap, robot, traj)

    # 1. Standard JSONL round-trip
    jpath = save_telemetry_jsonl(log, tmp_path / "std.jsonl")
    loaded = load_telemetry_jsonl(jpath, robot.joint_names)
    assert loaded.n_steps == log.n_steps
    assert loaded.n_dof == 7
    assert np.allclose(loaded.q_meas, log.q_meas, atol=1e-8)
    assert np.allclose(loaded.tau_meas, log.tau_meas, atol=1e-8)

    # 2. CYCLO / LeRobotDataset JSONL round-trip
    lr_jpath = export_as_lerobot_jsonl(log, tmp_path / "lerobot.jsonl")
    lr_loaded = load_lerobot_csv_or_jsonl(lr_jpath, joint_names=robot.joint_names)
    assert np.allclose(lr_loaded.q_meas, log.q_meas, atol=1e-8)
    assert np.allclose(lr_loaded.q_cmd, log.q_cmd, atol=1e-8)
    assert np.allclose(lr_loaded.dq_meas, log.dq_meas, atol=1e-8)
    assert lr_loaded.metadata["velocity_derived"] is False

    # 3. CYCLO / LeRobotDataset CSV with flattened columns & missing velocity (derived via gradient)
    csv_path = tmp_path / "lerobot_flat.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        cols = ["timestamp"] + [f"observation.state.{i}" for i in range(7)] + [f"action.{i}" for i in range(7)]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for k in range(log.n_steps):
            row = {"timestamp": float(log.time_s[k])}
            for i in range(7):
                row[f"observation.state.{i}"] = float(log.q_meas[k, i])
                row[f"action.{i}"] = float(log.q_cmd[k, i])
            writer.writerow(row)

    csv_loaded = load_lerobot_csv_or_jsonl(csv_path, joint_names=robot.joint_names, n_dof=7)
    assert csv_loaded.n_steps == log.n_steps
    assert csv_loaded.metadata["velocity_derived"] is True
    assert np.allclose(csv_loaded.q_meas, log.q_meas, atol=1e-8)
    # Finite-difference velocity should closely track true velocity on smooth trajectory
    vel_err = float(np.sqrt(np.mean((csv_loaded.dq_meas[2:-2] - log.dq_meas[2:-2]) ** 2)))
    assert vel_err < 0.08


def test_inplace_params_match_mjcf_compile_and_export(tmp_path: Path) -> None:
    robot = default_panda_spec()
    traj = generate_multisine_excitation(robot, duration_s=0.8, seed=11)
    p = DEFAULT_TRUE_PARAMS

    # Direct MjSpec compile
    m_direct = build_robot_model(robot, p)
    s_direct = capture_base_snapshot(m_direct, robot)
    log_direct, _ = rollout_trajectory(m_direct, s_direct, robot, traj, delay_ms=p.actuator_delay_ms)

    # In-place update on nominal model
    m_nom = build_robot_model(robot, SysIdParams())
    s_nom = capture_base_snapshot(m_nom, robot)
    apply_params_inplace(m_nom, s_nom, robot, p)
    log_inplace, _ = rollout_trajectory(m_nom, s_nom, robot, traj, delay_ms=p.actuator_delay_ms)

    assert np.allclose(log_direct.q_meas, log_inplace.q_meas, atol=5e-4)
    assert np.allclose(log_direct.tau_meas, log_inplace.tau_meas, atol=2e-2)

    # Exported calibrated_model.xml must compile cleanly and match direct rollout
    xml_path = export_calibrated_mjcf(robot, p, tmp_path / "calibrated_model.xml")
    m_xml = mujoco.MjModel.from_xml_path(str(xml_path))
    s_xml = capture_base_snapshot(m_xml, robot)
    log_xml, _ = rollout_trajectory(m_xml, s_xml, robot, traj, delay_ms=p.actuator_delay_ms)
    assert np.allclose(log_direct.q_meas, log_xml.q_meas, atol=1e-6)


def test_hybrid_sysid_recovers_params_and_improves_held_out() -> None:
    robot = default_panda_spec()
    train_traj = generate_multisine_excitation(robot, duration_s=2.0, seed=101)
    val_traj = generate_held_out_validation(robot, duration_s=2.0, seed=999)

    true_m = build_robot_model(robot, DEFAULT_TRUE_PARAMS)
    true_s = capture_base_snapshot(true_m, robot)
    target_train, _ = rollout_trajectory(
        true_m, true_s, robot, train_traj, delay_ms=DEFAULT_TRUE_PARAMS.actuator_delay_ms
    )
    target_val, _ = rollout_trajectory(
        true_m, true_s, robot, val_traj, delay_ms=DEFAULT_TRUE_PARAMS.actuator_delay_ms
    )

    nom_m = build_robot_model(robot, SysIdParams())
    nom_s = capture_base_snapshot(nom_m, robot)
    nom_val, _ = rollout_trajectory(nom_m, nom_s, robot, val_traj, delay_ms=0.0)
    nom_rmse = compute_telemetry_rmse(target_val, nom_val)

    opt = run_hybrid_sysid(
        robot,
        train_traj,
        target_train,
        seed=42,
        workers=1,
        de_maxiter=8,
        de_popsize=5,
        ls_max_nfev=30,
    )
    apply_params_inplace(nom_m, nom_s, robot, opt.params)
    cal_val, _ = rollout_trajectory(nom_m, nom_s, robot, val_traj, delay_ms=opt.params.actuator_delay_ms)
    cal_rmse = compute_telemetry_rmse(target_val, cal_val)

    assert cal_rmse["q_rmse_deg"] < nom_rmse["q_rmse_deg"] * 0.25
    assert cal_rmse["tau_rmse_nm"] < nom_rmse["tau_rmse_nm"] * 0.35
    errs = compute_param_errors_pct(DEFAULT_TRUE_PARAMS, opt.params)
    assert np.mean(list(errs.values())) < 10.0
    assert opt.jacobian_condition_number > 1.0


def test_cli_fast_end_to_end(tmp_path: Path) -> None:
    rc = cli_main(["--output-dir", str(tmp_path), "--duration", "1.5", "--workers", "2", "--fast", "--skip-video"])
    assert rc == 0
    assert (tmp_path / "sysid_report.json").exists()
    assert (tmp_path / "calibrated_model.xml").exists()
    assert (tmp_path / "sysid_trajectory_fit.png").exists()
    assert (tmp_path / "parameter_recovery_and_noise.png").exists()


def test_robot_agnostic_custom_2dof_arm_sysid(tmp_path: Path) -> None:
    """Verify the pipeline generalizes to an arbitrary custom MJCF (2-DoF arm) via RobotSpec."""
    mjcf = """<mujoco model="planar_2dof">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <inertial pos="0 0 -0.15" mass="1.6" diaginertia="0.025 0.025 0.006"/>
      <joint name="j1" type="hinge" axis="0 1 0" damping="1.2" frictionloss="0.6" armature="0.08" range="-2.5 2.5"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.30" size="0.035"/>
      <body name="link2" pos="0 0 -0.30">
        <inertial pos="0 0 -0.12" mass="1.1" diaginertia="0.015 0.015 0.004"/>
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.8" frictionloss="0.4" armature="0.05" range="-2.5 2.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.24" size="0.028"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <general name="a1" joint="j1" gaintype="fixed" biastype="affine" gainprm="60 0 0" biasprm="0 -60 -5"/>
    <general name="a2" joint="j2" gaintype="fixed" biastype="affine" gainprm="40 0 0" biasprm="0 -40 -3.5"/>
  </actuator>
</mujoco>
"""
    xml_in = tmp_path / "planar_2dof.xml"
    xml_in.write_text(mjcf, encoding="utf-8")

    robot = RobotSpec(
        name="planar_2dof",
        scene_xml=xml_in,
        joint_names=("j1", "j2"),
        actuator_names=("a1", "a2"),
        home_qpos=(0.25, -0.35),
        nominal_kp=(60.0, 40.0),
        nominal_kd=(5.0, 3.5),
        nominal_damping=(1.2, 0.8),
        nominal_frictionloss=(0.6, 0.4),
        nominal_armature=(0.08, 0.05),
    )
    true_params = SysIdParams(
        damping_scale=1.6,
        frictionloss_scale=1.8,
        armature_scale=1.5,
        mass_scale=1.15,
        kp_scale=0.82,
        actuator_delay_ms=10.0,
    )
    train_traj = generate_multisine_excitation(robot, duration_s=1.8, seed=21)
    val_traj = generate_held_out_validation(robot, duration_s=1.8, seed=88)

    true_m = build_robot_model(robot, true_params)
    true_s = capture_base_snapshot(true_m, robot)
    target_train, _ = rollout_trajectory(true_m, true_s, robot, train_traj, delay_ms=true_params.actuator_delay_ms)
    target_val, _ = rollout_trajectory(true_m, true_s, robot, val_traj, delay_ms=true_params.actuator_delay_ms)

    nom_m = build_robot_model(robot, SysIdParams())
    nom_s = capture_base_snapshot(nom_m, robot)
    nom_val, _ = rollout_trajectory(nom_m, nom_s, robot, val_traj, delay_ms=0.0)
    nom_rmse = compute_telemetry_rmse(target_val, nom_val)

    opt = run_hybrid_sysid(
        robot,
        train_traj,
        target_train,
        seed=42,
        workers=1,
        de_maxiter=8,
        de_popsize=5,
        ls_max_nfev=35,
    )
    apply_params_inplace(nom_m, nom_s, robot, opt.params)
    cal_val, _ = rollout_trajectory(nom_m, nom_s, robot, val_traj, delay_ms=opt.params.actuator_delay_ms)
    cal_rmse = compute_telemetry_rmse(target_val, cal_val)

    assert cal_rmse["q_rmse_deg"] < nom_rmse["q_rmse_deg"] * 0.25
    exported = export_calibrated_mjcf(robot, opt.params, tmp_path / "planar_2dof_calibrated.xml")
    assert mujoco.MjModel.from_xml_path(str(exported)).nq == 2


def test_lerobot_adapter_rejects_empty_file(tmp_path: Path) -> None:
    import pytest

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_lerobot_csv_or_jsonl(empty_jsonl, joint_names=("j1", "j2"))
