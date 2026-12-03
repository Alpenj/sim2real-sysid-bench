"""Fetch official Franka Emika Panda MJCF from google-deepmind/mujoco_menagerie."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
ASSET_SUBDIR = "franka_emika_panda"


def _git_cmd(*args: str) -> list[str]:
    cmd = ["git"]
    if sys.platform == "win32":
        cmd += ["-c", "http.sslBackend=openssl"]
    cmd.extend(args)
    return cmd


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    target = repo_root / "third_party" / "mujoco_menagerie"
    panda_scene = target / ASSET_SUBDIR / "scene.xml"

    if panda_scene.exists():
        sys.stdout.write(f"[skip] {ASSET_SUBDIR} already exists at {panda_scene}\n")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.write(f"[sparse-clone] {MENAGERIE_URL} ({ASSET_SUBDIR}) -> {target}\n")
    subprocess.run(
        _git_cmd("clone", "--depth", "1", "--filter=blob:none", "--sparse", MENAGERIE_URL, str(target)),
        check=True,
    )
    subprocess.run(
        _git_cmd("-C", str(target), "sparse-checkout", "set", ASSET_SUBDIR),
        check=True,
    )
    if not panda_scene.exists():
        raise FileNotFoundError(f"Expected {panda_scene} after sparse-checkout.")
    sys.stdout.write(f"[ready] {panda_scene}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
