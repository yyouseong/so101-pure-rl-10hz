"""Reward pbt5: pbt3 plus a cost for robot floor contact once the cube is grasped (user request 2026-12-09).

pbt3 s20060 (1.85M, 100 selection seeds) touched the floor with the jaw tips in 66-71 % of episodes: about 14 ms
per episode, 1-5 mm of drag, up to 29 mm and 26 N. pbt3 charges only runs longer than the 5-step tolerance
(-0.1 per step), so short touches cost nothing. By the highest stage reached so far, 70 % of the
contact samples were in stage 1 (grasped, cube still on the board), 15-25 % in stage 4 (retreating after the release)
and 1-5 % in stage 0.

pbt5 = pbt3 (potential, shaping, time cost, success bonus, cube out, floor_stuck) plus

  floor         -FLOOR_COST * (physics samples of the step with robot-floor contact / FRAME_SKIP)
                only on steps that end in stage >= FLOOR_COST_FROM_STAGE

Stage 0 is not charged: a floor cost before the first grasp froze SAC in stage 0 twice (hs8, hs12; random
exploration descends to the cube and touches the floor). The episode never ends on floor contact.
"""

from __future__ import annotations

from .reward_pbt3 import pbt3_reward

PBT5_VERSION = "pbt5"

# ---- Hand-set constants (pbt5) ----------------------------------------------------------------
FLOOR_COST = 1.0            # per control step in contact for all 25 samples (stage 0 -> 1 pays +20, time cost 0.17/step)
FLOOR_COST_FROM_STAGE = 1   # grasped onwards


def pbt5_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool, floor_fraction: float, stage: int) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed,
                           floor_stuck=floor_stuck)
    terms["floor"] = -FLOOR_COST * float(floor_fraction) if stage >= FLOOR_COST_FROM_STAGE else 0.0
    return sum(terms.values()), terms
