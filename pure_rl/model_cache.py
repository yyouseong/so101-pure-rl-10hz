"""Load the MJCF scene from a compiled binary so every worker process stays small.

Compiling the scene XML leaves about 400 MB resident in the compiling process (mesh processing),
while loading the same model from MuJoCo's binary format costs about 90 MB. The binary is compiled
once, in a separate process, and keyed by the MuJoCo version and the bytes of every file in the
model directory, so a changed XML or mesh produces a new binary. The loaded model is the same
compiled model as ``MjModel.from_xml_path``.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import mujoco

from . import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "outputs" / "model_cache"

_COMPILE = "import mujoco, sys; mujoco.mj_saveModel(mujoco.MjModel.from_xml_path(sys.argv[1]), sys.argv[2], None)"


def _cache_key(xml_path: Path) -> str:
    digest = hashlib.sha256(mujoco.__version__.encode())
    digest.update(str(xml_path).encode())
    for path in sorted(p for p in xml_path.parent.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(xml_path.parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def load_model(xml_path: str | Path) -> mujoco.MjModel:
    xml_path = Path(xml_path).resolve()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    binary = CACHE_DIR / f"{xml_path.stem}_{_cache_key(xml_path)}.mjb"
    if not binary.exists():
        # One process compiles; parallel workers wait on the lock instead of compiling at once.
        with open(CACHE_DIR / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not binary.exists():
                partial = binary.with_suffix(f".{os.getpid()}.tmp")
                subprocess.run([sys.executable, "-c", _COMPILE, str(xml_path), str(partial)], check=True)
                os.replace(partial, binary)
    return mujoco.MjModel.from_binary_path(str(binary))
