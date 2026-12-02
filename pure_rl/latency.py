"""Age of the latest camera and joint-state samples, measured in physics substeps."""

from dataclasses import dataclass

import numpy as np

from .action import FRAME_SKIP

VISION_PERIOD_S = 1 / 20  # week7 vision.yaml camera.publish_hz
JOINT_STATE_PERIOD_S = 1 / 50  # week6 joints.yaml publish_hz


@dataclass(frozen=True)
class DRConfig:
    enabled: bool = False

    @classmethod
    def clean(cls) -> "DRConfig":
        return cls()

    @classmethod
    def latency(cls) -> "DRConfig":
        return cls(enabled=True)

    def sample_read_substeps(self, rng: np.random.Generator, timestep: float) -> tuple[int, int]:
        """Camera and joint samples read at the end of a step come from these substeps."""
        if not self.enabled:
            return FRAME_SKIP, FRAME_SKIP
        vision_age = round(rng.uniform(0, VISION_PERIOD_S) / timestep)
        joint_age = round(rng.uniform(0, JOINT_STATE_PERIOD_S) / timestep)
        return FRAME_SKIP - vision_age, FRAME_SKIP - joint_age
