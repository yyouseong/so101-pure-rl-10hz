"""Reward pbt9: pbt8 with a lighter stage-0 drag cost, cube-out bootstrapping and the cube-out x limit past the target.

User decision 2026-12-10, from a review of pbt7 / pbt8:
- pbt7 / pbt8 charge stage-0 floor drag at the full 1.0 per mm once the environment has succeeded once. That latch
  is not in the observation, so each worker's reward changes at its first success, and pbt5 1.2M dragged a mean
  5.5 mm (up to 38 mm) in stage 0: a full charge right after the first success could shrink the approach.
  pbt9 charges stage 0 at STAGE0_DRAG_COST_PER_MM = 0.3 per mm (after the first success, as before) and keeps
  1.0 per mm from stage 1.
- config: task.cube_out_bootstraps true (pbt4's: the -100 cube-out ends the episode as a truncation, so ending
  it early is not a way out of the time cost) and task.cube_out_x_max 0.44 (the target's far edge is x 0.415, the
  week11 limit 0.41 failed cubes pushed 2 cm past the target centre; the board runs to x 0.57).
Potential: pbt8's (pbt3 plus min(1, peak height / 40 mm), Phi / 6), unchanged.
"""

from __future__ import annotations

from .reward_pbt3 import pbt3_reward
from .reward_pbt5 import FLOOR_COST_FROM_STAGE
from .reward_pbt8 import HeightCreditPotential  # noqa: F401  (pbt9's potential)

PBT9_VERSION = "pbt9"
PBT10_VERSION = "pbt10"  # pbt9's reward; config task.eef_x_max 0.45 (user decision 2026-12-10, config_pbt10.yaml)

# ---- Hand-set constants (pbt9) ----------------------------------------------------------------
DRAG_COST_PER_MM = 1.0          # stage >= 1, as pbt7 / pbt8
STAGE0_DRAG_COST_PER_MM = 0.3   # stage 0, only after the environment's first success


def pbt9_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool, drag_mm: float, stage: int, succeeded_before: bool) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed,
                           floor_stuck=floor_stuck)
    if stage >= FLOOR_COST_FROM_STAGE:
        rate = DRAG_COST_PER_MM
    elif succeeded_before:
        rate = STAGE0_DRAG_COST_PER_MM
    else:
        rate = 0.0
    terms["floor"] = -rate * float(drag_mm)
    return sum(terms.values()), terms
