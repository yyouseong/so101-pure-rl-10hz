"""Reward pbt2: pbt1's reward (reward_pbt1.py) with the reference design's other choices (docs/NEXT_RUN.md, pbt2).

The reward, terminations and gamma/gSDE are pbt1's. What changes is outside the reward (config_pbt2.yaml):
  4. 4D action (task.action_mode: xyz_grip4): gripperframe xyz change as before, an absolute gripper target
     (-1 closed .. +1 open), wrist_flex from a finger-tilt rule by x (action.py TILT_*), wrist_roll 0.
  5. Every episode starts at the ready pose (training.visited_state_resets: false).
  6. [256, 256] networks (the SB3 SAC default).
"""

from __future__ import annotations

from .reward_pbt1 import LevelPotential, pbt_reward  # noqa: F401  (same reward)

PBT2_VERSION = "pbt2"
