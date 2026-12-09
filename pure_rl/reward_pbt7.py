"""Reward pbt7: pbt6 with a lift in place first, 40 mm up, before the carry (user decision 2026-12-09).

pbt5 s20060 2.90M (40 clean seeds, all successful) never really lifted: it grasped the cube a median 95 mm from
the target, slid it a median 70 mm along the board inside the grasp, raised it once to 12.5-19 mm (median 14.6)
when 2-20 mm (median 8.7) from the target, and set it down. Causes in pbt3's potential: stage 1 scores only the
height, so sliding the grasped cube costs nothing; stage 2 starts higher the closer the cube is to the target, so
the lift pays most next to it; 12.5 mm (half the cube) completes the lift, and lifting higher only adds steps of
time cost. Most robot-floor contact of that policy was in this sliding phase.

pbt7 = pbt6 (pbt3 potential and reward form, floor drag cost, stage 0 charged after the environment's first
success) with

  stage 1   1 + min(1, u / LIFT_H) * W / (W + s)      u = cube bottom above the board, LIFT_H = 40 mm,
                                                      s = cube xy distance from where it was at the episode's
                                                      first step (its spawn), W = 10 mm (half credit 10 mm off)
  carried   latched when grasped with u >= LIFT_H and s <= IN_PLACE_M (10 mm); stages 2-4 need it, as in pbt3
  success   the +100 clean success bonus needs a carried latch in this episode (lifted_in_place); the judge's
            success (evaluation) is unchanged
  floor     -DRAG_COST_PER_MM[version] * robot floor drag mm, stage >= 1 or after the environment's first success
            (pbt7 1.0 per mm as pbt6a, pbt7b 3.0 per mm as pbt6b)

Potential shaping alone hardly changes the optimal policy (its sum telescopes), so the rule that must hold is put
in the success bonus. The spawn point, not the grasp point, is the reference: pushing the cube to the target and
lifting it there does not count. A cube dropped away from its spawn cannot be latched again in that episode.
Observation: the spawn offset goes in the rel_at_lift slot and the lifted-in-place latch in the grip_at_place slot
(both unused by pbt3), so the reward stays a function of the observation.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import TARGET_XY
from .reward import Potential
from .reward_hs1 import HS1State
from .reward_pbt3 import (APPROACH_D0_M, CARRY_E_MAX_M, GAP_CUBE_M, GAP_OPEN_M, N_LEVELS, OPEN_MARGIN_M,
                          TARGET_W_M, SideGraspPotential, _unit, pbt3_reward)
from .reward_pbt5 import FLOOR_COST_FROM_STAGE

PBT7_VERSION = "pbt7"
PBT7B_VERSION = "pbt7b"     # user decision 2026-12-09: pbt7 with pbt6b's 3.0 per mm, in place of pbt6a / pbt6b
PBT7_VERSIONS = (PBT7_VERSION, PBT7B_VERSION)

# ---- Hand-set constants (pbt7) ----------------------------------------------------------------
LIFT_H_M = 0.040            # user decision 2026-12-09: lift the cube bottom 40 mm
IN_PLACE_M = 0.010          # the lift counts only within 10 mm of the spawn
IN_PLACE_W_M = 0.010        # stage-1 lift credit halves 10 mm off the spawn
DRAG_COST_PER_MM = {PBT7_VERSION: 1.0, PBT7B_VERSION: 3.0}   # pbt6a's and pbt6b's floor drag costs


class LiftInPlacePotential(SideGraspPotential):
    """pbt3's potential with the 40 mm lift in place (module docstring)."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.spawn_xy: np.ndarray | None = None
        self.offset = np.zeros(2)
        self.lifted_in_place = False    # episode latch: the success bonus needs it

    def references(self):
        carried, h_peak, dirty, _, _ = super().references()
        lifted_ok = self.grip_lower + float(self.lifted_in_place) * (self.grip_upper - self.grip_lower)
        return carried, h_peak, dirty, lifted_ok, np.array([self.offset[0], self.offset[1], 0.0])

    def observe(self, judge: PickPlaceJudge, s: HS1State) -> Potential:
        jaw_mid = 0.5 * (np.asarray(s.tcp, dtype=float) + np.asarray(s.fingertip, dtype=float))
        cube = np.asarray(s.cube, dtype=float)
        if self.spawn_xy is None:
            self.spawn_xy = cube[:2].copy()
        self.offset = cube[:2] - self.spawn_xy
        off = float(np.linalg.norm(self.offset))
        self.dirty = not judge.clean
        u = max(0.0, float(s.cube_bottom))
        grasped = bool(s.both_jaws and (s.between_jaws or judge.lifted))
        if not judge.lifted:
            self.carried = False
            self.h_peak = 0.0
        elif grasped:
            self.h_peak = max(self.h_peak, u)
            if u >= LIFT_H_M and off <= IN_PLACE_M:
                self.carried = True
                self.lifted_in_place = True
        e = float(np.linalg.norm(cube[:2] - TARGET_XY))

        if self.carried and judge.lifted and judge.resting_inside and judge.released:
            opening = _unit((float(s.jaw_gap) - GAP_CUBE_M) / OPEN_MARGIN_M)
            if opening < 1.0:
                return Potential(3, {"opening": opening}, level=(3.0 + opening) / N_LEVELS)
            hold = float(judge.hold_fraction)
            return Potential(4, {"hold": hold}, level=(4.0 + hold) / N_LEVELS)
        if grasped and self.carried:
            dz = max(0.0, u - e)
            far = max(0.0, 1.0 - (e + dz) / CARRY_E_MAX_M)
            near = TARGET_W_M / (TARGET_W_M + float(np.hypot(e, u)))
            return Potential(2, {"far": far, "near": near}, level=(2.0 + 0.5 * far + 0.5 * near) / N_LEVELS)
        if grasped:
            lift = _unit(u / LIFT_H_M) * IN_PLACE_W_M / (IN_PLACE_W_M + off)
            return Potential(1, {"lift": lift}, level=(1.0 + lift) / N_LEVELS)
        d = float(np.linalg.norm(jaw_mid - cube))
        reach = APPROACH_D0_M / (APPROACH_D0_M + d)
        chi = _unit((GAP_OPEN_M - float(s.jaw_gap)) / (GAP_OPEN_M - GAP_CUBE_M)) if s.between_jaws else 0.0
        return Potential(0, {"reach": reach, "close": chi}, level=(0.5 * reach + 0.5 * chi) / N_LEVELS)


def pbt7_reward(version: str, level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool, lifted_in_place: bool, drag_mm: float, stage: int,
                succeeded_before: bool) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success and lifted_in_place, clean=clean,
                           failed=failed, floor_stuck=floor_stuck)
    charged = stage >= FLOOR_COST_FROM_STAGE or succeeded_before
    terms["floor"] = -DRAG_COST_PER_MM[version] * float(drag_mm) if charged else 0.0
    return sum(terms.values()), terms
