"""Reward pbt4: pbt3 with credit for bringing the cube between the open jaws, and a cost for pushing it.

pbt3 (s20060, 700-750k) diagnosis (docs/NEXT_RUN.md, pbt4):
  - The deterministic policy ends 8/8 episodes in stage 0, hovering 9-17 cm from the cube without touching it.
    Stage 0 pays nothing for the cube being between the open jaws until they close on it (1/2 between * chi).
  - All cube-out failures (3 of 80 rollouts, 5-11 % of training episodes) happen in stage 0, before any grasp:
    the sideways gripper sweeps or drags the cube along the board past the workspace edge. Moving the cube costs
    nothing until it leaves (-100).

pbt4 changes stage 0 and adds one step cost; everything else is pbt3:
  0 approach    1/2 D0 / (D0 + d) + 1/4 [cube between the jaws] + 1/4 [cube between the jaws] chi
  push          -PUSH_COST_PER_M * |cube xy change| on each step that ends in stage 0
The stage-0 maximum is still 1 (d = 0, between, closed on the cube), so 0 -> 1 stays continuous.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .reward import Potential
from .reward_hs1 import HS1State
from .reward_pbt3 import APPROACH_D0_M, GAP_CUBE_M, GAP_OPEN_M, N_LEVELS, SideGraspPotential, _unit, pbt3_reward

PBT4_VERSION = "pbt4"

# ---- Hand-set constants (pbt4) ----------------------------------------------------------------
REACH_W = 0.5           # stage-0 weight of the approach distance
BETWEEN_W = 0.25        # stage-0 weight of the cube between the jaws (open or not)
CLOSE_W = 0.25          # stage-0 weight of closing the jaws on the cube between them
PUSH_COST_PER_M = 50.0   # 0.5 per cm the cube slides before it is grasped (cube out = 100); a scripted side grasp slides it 3-4 cm


class PushAwarePotential(SideGraspPotential):
    """pbt3's potential with the pbt4 stage 0 (module docstring); records the cube's xy slide in stage 0."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self._cube_xy: np.ndarray | None = None
        self.push_m = 0.0  # cube xy change over the last step, if that step ended in stage 0

    def observe(self, judge: PickPlaceJudge, s: HS1State) -> Potential:
        p = super().observe(judge, s)
        cube_xy = np.asarray(s.cube, dtype=float)[:2].copy()
        moved = 0.0 if self._cube_xy is None else float(np.linalg.norm(cube_xy - self._cube_xy))
        self._cube_xy = cube_xy
        self.push_m = moved if p.stage == 0 else 0.0
        if p.stage != 0:
            return p
        reach = p.terms["reach"]
        between = float(s.between_jaws)
        chi = _unit((GAP_OPEN_M - float(s.jaw_gap)) / (GAP_OPEN_M - GAP_CUBE_M)) * between
        level = REACH_W * reach + BETWEEN_W * between + CLOSE_W * chi
        return Potential(0, {"reach": reach, "between": between, "close": chi}, level=level / N_LEVELS)


def pbt4_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool, push_m: float) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed,
                           floor_stuck=floor_stuck)
    terms["push"] = -PUSH_COST_PER_M * push_m
    return sum(terms.values()), terms


assert APPROACH_D0_M > 0 and REACH_W + BETWEEN_W + CLOSE_W == 1.0
