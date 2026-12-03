"""Pure RL 20 Hz 6-DOF Pick-and-Place package (Week 11 standard SB3 SAC architecture)."""

from __future__ import annotations

import os
from pathlib import Path

# CPU only, like the week11 setup: hide CUDA from torch before anything initialises it. Set
# CUDA_VISIBLE_DEVICES explicitly to opt back in. MuJoCo rendering (MUJOCO_GL=egl) for videos is
# separate and unaffected.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "config.yaml"

__all__ = ["PACKAGE_DIR", "PROJECT_ROOT", "DEFAULT_CONFIG_PATH"]
