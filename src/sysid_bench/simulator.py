"""Robot-agnostic MuJoCo rollout engine, calibrated MJCF exporter, and sensor noise injector."""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .config import RobotSpec, SysIdParams
from .excitation import TrajectoryCommand
from .telemetry import TelemetryLog


@dataclass(frozen=True)
class ModelBaseSnapshot:
    """Immutable baseline arrays for fast in-place parameter updates during optimization."""

    body_mass: np.ndarray
    body_inertia: np.ndarray
    jnt_qadr: tuple[int, ...]
    jnt_dadr: tuple[int, ...]
    act_ids: tuple[int, ...]
    arm_body_ids: tuple[int, ...]


def _configure_spec(robot: RobotSpec, params: SysIdParams, meshdir_override: str | None = None) -> mujoco.MjSpec:
    if not robot.scene_xml.exists():
        raise FileNotFoundError(
            f"Robot MJCF not found at {robot.scene_xml}. Run `uv run python scripts/fetch_assets.py` first."
        )
    spec = mujoco.MjSpec.from_file(str(robot.scene_xml))
    spec.option.timestep = robot.physics_dt_s
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    if meshdir_override is not None:
        spec.meshdir = meshdir_override

    # Add crisp diagnostic camera for offscreen video rendering
    existing_cams = {c.name for c in spec.cameras}
    if robot.camera_name not in existing_cams:
        cam = spec.worldbody.add_camera()
        cam.name = robot.camera_name
        cam.pos = [1.45, -1.20, 1.05]
        body_names = [b.name for b in spec.bodies if b.name != "world"]
        target_body = "link4" if "link4" in body_names else (body_names[len(body_names) // 2] if body_names else "")
        if target_body:
            cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
            cam.targetbody = target_body
        cam.fovy = 42

    # Apply joint damping, frictionloss, armature on MjSpec so exported XML has calibrated values
    j_map = {j.name: j for j in spec.joints}
    for i, jn in enumerate(robot.joint_names):
        if jn in j_map:
            j_obj = j_map[jn]
            damp_val = float(robot.nominal_damping[i] * params.damping_scale)
            if isinstance(j_obj.damping, np.ndarray):
                arr = j_obj.damping.copy()
                arr[0] = damp_val
                j_obj.damping = arr
            else:
                j_obj.damping = damp_val
            j_obj.frictionloss = float(robot.nominal_frictionloss[i] * params.frictionloss_scale)
            j_obj.armature = float(robot.nominal_armature[i] * params.armature_scale)

    # Apply actuator PD gains (kp scaled by kp_scale; kd held at nominal impedance damping)
    a_map = {a.name: a for a in spec.actuators}
    for i, an in enumerate(robot.actuator_names):
        if an in a_map:
            a_obj = a_map[an]
            kp = float(robot.nominal_kp[i] * params.kp_scale)
            kd = float(robot.nominal_kd[i])
            a_obj.gainprm[0] = kp
            a_obj.biasprm[0] = 0.0
            a_obj.biasprm[1] = -kp
            a_obj.biasprm[2] = -kd

    # Scale dynamic link masses & inertias on MjSpec (handle both diagonal inertia and fullinertia)
    if abs(params.mass_scale - 1.0) > 1e-12:
        for body in spec.bodies:
            if body.name == "world":
                continue
            if body.mass > 0.0:
                body.mass = float(body.mass * params.mass_scale)
            full_i = np.asarray(body.fullinertia, dtype=np.float64)
            if np.any(np.isfinite(full_i)) and np.any(full_i != 0.0):
                body.fullinertia = [float(v * params.mass_scale) for v in full_i]
            elif np.any(np.asarray(body.inertia) > 0.0):
                body.inertia = [float(v * params.mass_scale) for v in body.inertia]

    return spec


def build_robot_model(robot: RobotSpec, params: SysIdParams | None = None) -> mujoco.MjModel:
    """Compile a MuJoCo MjModel for `robot` with the given `SysIdParams`."""
    p = params if params is not None else SysIdParams()
    spec = _configure_spec(robot, p)
    return spec.compile()


def export_calibrated_mjcf(robot: RobotSpec, params: SysIdParams, output_path: Path) -> Path:
    """Export calibrated MjSpec to a standalone compilable `calibrated_model.xml`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spec = _configure_spec(robot, params, meshdir_override=None)
    xml_str = spec.to_xml()

    assets_dir = (robot.scene_xml.parent / "assets").resolve()
    if assets_dir.exists():
        try:
            repo_root = Path(__file__).resolve().parents[2]
            output_path.resolve().relative_to(repo_root)
            meshdir_str = os.path.relpath(assets_dir, output_path.resolve().parent).replace("\\", "/")
        except ValueError:
            meshdir_str = str(assets_dir).replace("\\", "/")
        xml_str = xml_str.replace('meshdir="assets"', f'meshdir="{meshdir_str}"')
        xml_str = xml_str.replace('meshdir="assets/"', f'meshdir="{meshdir_str}"')

    header = (
        f"<!-- Calibrated by sim2real-sysid-bench | robot={robot.name} | "
        f"damping_scale={params.damping_scale:.4f}, frictionloss_scale={params.frictionloss_scale:.4f}, "
        f"armature_scale={params.armature_scale:.4f}, mass_scale={params.mass_scale:.4f}, "
        f"kp_scale={params.kp_scale:.4f}, actuator_delay_ms={params.actuator_delay_ms:.2f} -->\n"
    )
    output_path.write_text(header + xml_str, encoding="utf-8")
    return output_path


def capture_base_snapshot(model: mujoco.MjModel, robot: RobotSpec) -> ModelBaseSnapshot:
    """Capture baseline body masses/inertias and joint/actuator indices for fast optimization."""
    jnt_qadr: list[int] = []
    jnt_dadr: list[int] = []
    for jn in robot.joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise KeyError(f"Joint {jn!r} not found in MJCF {robot.scene_xml}")
        jnt_qadr.append(int(model.jnt_qposadr[jid]))
        jnt_dadr.append(int(model.jnt_dofadr[jid]))

    act_ids: list[int] = []
    for an in robot.actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
        if aid < 0:
            raise KeyError(f"Actuator {an!r} not found in MJCF {robot.scene_xml}")
        act_ids.append(int(aid))

    arm_body_ids = tuple(bid for bid in range(1, model.nbody) if model.body_mass[bid] > 0.0)
    return ModelBaseSnapshot(
        body_mass=model.body_mass.copy(),
        body_inertia=model.body_inertia.copy(),
        jnt_qadr=tuple(jnt_qadr),
        jnt_dadr=tuple(jnt_dadr),
        act_ids=tuple(act_ids),
        arm_body_ids=arm_body_ids,
    )


def apply_params_inplace(
    model: mujoco.MjModel,
    snap: ModelBaseSnapshot,
    robot: RobotSpec,
    params: SysIdParams,
) -> None:
    """Fast in-place update of all physical parameters on a pre-compiled nominal MjModel."""
    for i, dadr in enumerate(snap.jnt_dadr):
        model.dof_damping[dadr] = robot.nominal_damping[i] * params.damping_scale
        model.dof_frictionloss[dadr] = robot.nominal_frictionloss[i] * params.frictionloss_scale
        model.dof_armature[dadr] = robot.nominal_armature[i] * params.armature_scale

    for i, aid in enumerate(snap.act_ids):
        kp = robot.nominal_kp[i] * params.kp_scale
        kd = robot.nominal_kd[i]
        model.actuator_gainprm[aid, 0] = kp
        model.actuator_biasprm[aid, 0] = 0.0
        model.actuator_biasprm[aid, 1] = -kp
        model.actuator_biasprm[aid, 2] = -kd

    for bid in snap.arm_body_ids:
        model.body_mass[bid] = snap.body_mass[bid] * params.mass_scale
        model.body_inertia[bid] = snap.body_inertia[bid] * params.mass_scale
    mujoco.mj_setConst(model, mujoco.MjData(model))


def rollout_trajectory(
    model: mujoco.MjModel,
    snap: ModelBaseSnapshot,
    robot: RobotSpec,
    traj: TrajectoryCommand,
    delay_ms: float = 0.0,
    noise_level: float = 0.0,
    noise_seed: int = 0,
    record_frames: bool = False,
    frame_stride: int = 4,
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[TelemetryLog, list[np.ndarray]]:
    """Roll out a joint command trajectory with sub-step interpolated actuator latency."""
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)

    q_home = np.array(robot.home_qpos, dtype=np.float64)
    for i, qadr in enumerate(snap.jnt_qadr):
        data.qpos[qadr] = q_home[i]
    for i, aid in enumerate(snap.act_ids):
        data.ctrl[aid] = q_home[i]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    n_steps = int(traj.time_s.shape[0])
    n_dof = robot.n_dof
    substeps = max(1, int(round(robot.control_dt_s / model.opt.timestep)))

    # Smooth fractional-step delay buffer for continuous optimization of actuator_delay_ms
    delay_steps_f = max(0.0, (float(delay_ms) / 1000.0) / model.opt.timestep)
    d_lo = int(math.floor(delay_steps_f))
    d_hi = int(math.ceil(delay_steps_f))
    frac = delay_steps_f - d_lo
    buf_len = d_hi + 1
    delay_buf: deque[np.ndarray] = deque([q_home.copy() for _ in range(buf_len)], maxlen=buf_len)

    q_meas = np.zeros((n_steps, n_dof), dtype=np.float64)
    dq_meas = np.zeros((n_steps, n_dof), dtype=np.float64)
    tau_meas = np.zeros((n_steps, n_dof), dtype=np.float64)

    frames: list[np.ndarray] = []
    renderer = mujoco.Renderer(model, height=frame_size[1], width=frame_size[0]) if record_frames else None

    try:
        for k in range(n_steps):
            for i in range(n_dof):
                q_meas[k, i] = data.qpos[snap.jnt_qadr[i]]
                dq_meas[k, i] = data.qvel[snap.jnt_dadr[i]]
                tau_meas[k, i] = data.actuator_force[snap.act_ids[i]]

            if renderer is not None and k % frame_stride == 0:
                renderer.update_scene(data, camera=robot.camera_name)
                frames.append(renderer.render().copy())

            if k == n_steps - 1:
                break

            cmd_k = traj.q_cmd[k]
            for _ in range(substeps):
                delay_buf.append(cmd_k)
                # Newest item is at index -1; d_lo steps ago is at index -(1 + d_lo)
                idx_lo = len(delay_buf) - 1 - d_lo
                idx_hi = len(delay_buf) - 1 - d_hi
                q_eff = (1.0 - frac) * delay_buf[idx_lo] + frac * delay_buf[idx_hi]
                for i, aid in enumerate(snap.act_ids):
                    data.ctrl[aid] = q_eff[i]
                mujoco.mj_step(model, data)
    finally:
        if renderer is not None:
            renderer.close()

    if noise_level > 0.0:
        rng = np.random.default_rng(noise_seed)
        q_std = np.maximum(np.std(q_meas, axis=0), 0.10)
        dq_std = np.maximum(np.std(dq_meas, axis=0), 0.25)
        tau_std = np.maximum(np.std(tau_meas, axis=0), 1.0)
        q_meas = q_meas + rng.normal(0.0, noise_level * q_std, size=q_meas.shape)
        dq_meas = dq_meas + rng.normal(0.0, noise_level * dq_std, size=dq_meas.shape)
        tau_meas = tau_meas + rng.normal(0.0, noise_level * tau_std, size=tau_meas.shape)

    log = TelemetryLog(
        time_s=traj.time_s.copy(),
        q_cmd=traj.q_cmd.copy(),
        q_meas=q_meas,
        dq_meas=dq_meas,
        tau_meas=tau_meas,
        joint_names=robot.joint_names,
        metadata={"robot": robot.name, "trajectory": traj.name, "noise_level": noise_level},
    )
    return log, frames


def compute_telemetry_rmse(target: TelemetryLog, pred: TelemetryLog) -> dict[str, float]:
    """Compute held-out q_RMSE (deg), dq_RMSE (deg/s), and tau_RMSE (N*m)."""
    q_err_deg = np.degrees(pred.q_meas - target.q_meas)
    dq_err_deg = np.degrees(pred.dq_meas - target.dq_meas)
    tau_err_nm = pred.tau_meas - target.tau_meas
    return {
        "q_rmse_deg": round(float(np.sqrt(np.mean(q_err_deg**2))), 4),
        "dq_rmse_deg_s": round(float(np.sqrt(np.mean(dq_err_deg**2))), 4),
        "tau_rmse_nm": round(float(np.sqrt(np.mean(tau_err_nm**2))), 4),
    }
