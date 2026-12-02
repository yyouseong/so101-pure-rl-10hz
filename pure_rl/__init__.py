"""Pure RL 20 Hz 6-DOF Pick-and-Place package (Week 11 standard SB3 SAC architecture)."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "config.yaml"

__all__ = ["PACKAGE_DIR", "PROJECT_ROOT", "DEFAULT_CONFIG_PATH"]
