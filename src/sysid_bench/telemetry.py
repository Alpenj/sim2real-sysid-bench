"""Standard SysID telemetry schema and CYCLO / LeRobotDataset format adapter."""

from __future__ import annotations

import ast
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TelemetryLog:
    """Standard robot-agnostic joint telemetry log."""

    time_s: np.ndarray  # (T,)
    q_cmd: np.ndarray  # (T, n_dof)
    q_meas: np.ndarray  # (T, n_dof)
    dq_meas: np.ndarray  # (T, n_dof)
    tau_meas: np.ndarray  # (T, n_dof)
    joint_names: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def n_dof(self) -> int:
        return int(self.q_meas.shape[1])


def save_telemetry_jsonl(log: TelemetryLog, path: Path) -> Path:
    """Persist a TelemetryLog to standard JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in range(log.n_steps):
            row = {
                "time_s": float(log.time_s[i]),
                "q_cmd": [float(v) for v in log.q_cmd[i]],
                "q_meas": [float(v) for v in log.q_meas[i]],
                "dq_meas": [float(v) for v in log.dq_meas[i]],
                "tau_meas": [float(v) for v in log.tau_meas[i]],
            }
            fh.write(json.dumps(row) + "\n")
    return path


def load_telemetry_jsonl(path: Path, joint_names: tuple[str, ...]) -> TelemetryLog:
    """Load standard SysID JSONL telemetry."""
    times, q_cmds, q_meass, dq_meass, tau_meass = [], [], [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            times.append(float(row["time_s"]))
            q_cmds.append(row["q_cmd"])
            q_meass.append(row["q_meas"])
            dq_meass.append(row["dq_meas"])
            tau_meass.append(row["tau_meas"])
    return TelemetryLog(
        time_s=np.asarray(times, dtype=np.float64),
        q_cmd=np.asarray(q_cmds, dtype=np.float64),
        q_meas=np.asarray(q_meass, dtype=np.float64),
        dq_meas=np.asarray(dq_meass, dtype=np.float64),
        tau_meas=np.asarray(tau_meass, dtype=np.float64),
        joint_names=joint_names,
        metadata={"source": str(path), "format": "sysid_jsonl"},
    )


def export_as_lerobot_jsonl(log: TelemetryLog, path: Path) -> Path:
    """Export TelemetryLog in CYCLO / Hugging Face LeRobotDataset JSONL schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in range(log.n_steps):
            row = {
                "timestamp": float(log.time_s[i]),
                "observation.state": [float(v) for v in log.q_meas[i]],
                "observation.velocity": [float(v) for v in log.dq_meas[i]],
                "observation.effort": [float(v) for v in log.tau_meas[i]],
                "action": [float(v) for v in log.q_cmd[i]],
            }
            fh.write(json.dumps(row) + "\n")
    return path


def _parse_vector_field(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    if isinstance(raw, str):
        parsed = ast.literal_eval(raw.strip())
        if isinstance(parsed, (list, tuple)):
            return [float(x) for x in parsed]
    raise ValueError(f"Cannot parse vector field: {raw!r}")


def _extract_prefixed_columns(row: dict[str, Any], prefix: str) -> list[float] | None:
    keys = sorted(
        (k for k in row if k.startswith(f"{prefix}.")),
        key=lambda k: int(k.split(".")[-1]),
    )
    if not keys:
        return None
    return [float(row[k]) for k in keys]


def load_lerobot_csv_or_jsonl(
    path: Path,
    joint_names: tuple[str, ...] | None = None,
    n_dof: int | None = None,
) -> TelemetryLog:
    """Convert CYCLO Intelligence / Hugging Face LeRobotDataset CSV or JSONL into TelemetryLog.

    Supports both vector columns (`observation.state`, `action`) and flattened scalar
    columns (`observation.state.0`, ..., `action.0`, ...). When `observation.velocity`
    is omitted, computes joint velocities via central finite differences (`np.gradient`).
    """
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []
    if suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows.extend(reader)
    else:
        raise ValueError(f"Unsupported LeRobot telemetry file extension: {suffix}")

    if not rows:
        raise ValueError(f"Empty telemetry file: {path}")

    times: list[float] = []
    q_meass: list[list[float]] = []
    q_cmds: list[list[float]] = []
    dq_meass: list[list[float]] = []
    tau_meass: list[list[float]] = []
    has_vel = True
    has_tau = True

    for row in rows:
        t_val = row.get("timestamp", row.get("time_s"))
        if t_val is None:
            raise KeyError("Missing 'timestamp' or 'time_s' column in LeRobot telemetry.")
        times.append(float(t_val))

        state = (
            _parse_vector_field(row["observation.state"])
            if "observation.state" in row
            else _extract_prefixed_columns(row, "observation.state")
        )
        act = (
            _parse_vector_field(row["action"])
            if "action" in row
            else _extract_prefixed_columns(row, "action")
        )
        if state is None or act is None:
            raise KeyError("LeRobot telemetry must contain 'observation.state' and 'action'.")

        if n_dof is not None:
            state = state[:n_dof]
            act = act[:n_dof]
        q_meass.append(state)
        q_cmds.append(act)

        vel = (
            _parse_vector_field(row["observation.velocity"])
            if "observation.velocity" in row and row["observation.velocity"] not in ("", None)
            else _extract_prefixed_columns(row, "observation.velocity")
        )
        if vel is None:
            has_vel = False
        else:
            dq_meass.append(vel[:n_dof] if n_dof is not None else vel)

        eff = (
            _parse_vector_field(row["observation.effort"])
            if "observation.effort" in row and row["observation.effort"] not in ("", None)
            else _extract_prefixed_columns(row, "observation.effort")
        )
        if eff is None:
            has_tau = False
        else:
            tau_meass.append(eff[:n_dof] if n_dof is not None else eff)

    time_arr = np.asarray(times, dtype=np.float64)
    time_arr = time_arr - time_arr[0]
    q_meas_arr = np.asarray(q_meass, dtype=np.float64)
    q_cmd_arr = np.asarray(q_cmds, dtype=np.float64)
    dof = q_meas_arr.shape[1]

    if has_vel and len(dq_meass) == len(rows):
        dq_meas_arr = np.asarray(dq_meass, dtype=np.float64)
    else:
        dq_meas_arr = np.gradient(q_meas_arr, time_arr, axis=0, edge_order=2 if len(rows) >= 3 else 1)

    if has_tau and len(tau_meass) == len(rows):
        tau_meas_arr = np.asarray(tau_meass, dtype=np.float64)
    else:
        tau_meas_arr = np.zeros_like(q_meas_arr)

    jnames = joint_names if joint_names is not None else tuple(f"joint{i + 1}" for i in range(dof))
    return TelemetryLog(
        time_s=time_arr,
        q_cmd=q_cmd_arr,
        q_meas=q_meas_arr,
        dq_meas=dq_meas_arr,
        tau_meas=tau_meas_arr,
        joint_names=jnames,
        metadata={
            "source": str(path),
            "format": "lerobot_adapter",
            "velocity_derived": not has_vel,
            "effort_present": has_tau,
        },
    )
