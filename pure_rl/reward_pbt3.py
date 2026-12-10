"""Reward pbt3: pbt1's shaping and time cost on a new, continuous five-stage potential; side-grasp 4D action.

pbt1 (600k) parked a jaw on the floor 11-16 cm from the cube: the action filter refuses moves that touch the
floor, and the hs7/hs14 level paid little to approach (15 cm closer = 1.5 of 100; stage 0 averages reach with
tilt, yaw, centring and gap, and tilt and yaw rise by turning the wrist anywhere) and jumped +24 only once the
jaws straddled the cube. pbt3 changes the potential, not the reward form (docs/NEXT_RUN.md, pbt3):

  Phi in [0, 5], L = Phi / 5, r = 100 (gamma L' - L) - (100/600)(1 - L') + 100 [clean success] - 100 [cube out]
        - 0.1 [robot on the floor for more than 5 steps in a row]
  0 approach    1/2 D0 / (D0 + d) + 1/2 [cube between the jaws] chi
                d = jaw midpoint to cube centre, chi = jaw closure from open (94 mm) to the cube (28 mm)
  1 grasped     1 + min(1, u / H)                      u = cube bottom above the board, H = 12.5 mm
  2 carried     2 + 1/2 far + 1/2 near                 (grasped, latched once u >= H)
                e = cube centre to target centre (xy), dz = max(0, u - e) (above the 45-degree line),
                far = max(0, 1 - (e + dz) / E_MAX), near = W / (W + hypot(e, u))
  3 released    3 + min(1, (gap - 28 mm) / (sqrt(2) - 1) a)   (resting inside the target, no robot contact)
  4 holding     4 + hold fraction (judge, 2 s)
Each stage starts where the previous one ends (0 -> 1 at d = 0 with the jaws closed on the cube; 2 -> 3 on the
target at u = 0), except 1 -> 2, which adds up to 1 for being close to the target when the lift completes.
No wrist terms: the side-grasp action fixes the wrist (action.py SIDE_*).
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import TARGET_XY
from .reward import Potential
from .reward_hs1 import HS1State
from .reward_pbt1 import pbt_reward

PBT3_VERSION = "pbt3"

# ---- Hand-set constants (pbt3) ----------------------------------------------------------------
N_LEVELS = 5
CUBE_A_M = 0.025
APPROACH_D0_M = 0.09    # half the approach credit at 9 cm
GAP_OPEN_M = 0.094      # jaw gap (gripperframe - moving fingertip) at the side4 open command (1.0 rad)
GAP_CUBE_M = 0.0283     # the same gap closed on the cube (measured, side pose)
OPEN_MARGIN_M = (np.sqrt(2.0) - 1.0) * CUBE_A_M  # opened clear of the cube's diagonal
LIFT_H_M = CUBE_A_M / 2
CARRY_E_MAX_M = 0.15    # start area to target, farthest corner
TARGET_W_M = 0.025      # target half width
FLOOR_STUCK_COST = 0.1  # per step on the floor beyond the tolerated run (no exit, no freeze before it)


def _unit(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


class SideGraspPotential:
    """The pbt3 potential (module docstring). Latch: carried (u >= H reached while grasped), in the observation."""

    grasp_stages = (1, 2)
    carry_e_max = CARRY_E_MAX_M   # pbt11 widens it (reward_pbt11.py)

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        self.board_top = board_top
        self.grip_upper, self.grip_lower = grip_upper, grip_lower
        self.dirty = False      # success bonus lost (judge.clean false), for the observation
        self.carried = False
        self.h_peak = 0.0

    def references(self):
        # Same slots as hs1 (observation.privileged_extra): d0 <- carried latch, d_lift <- lift peak, grip at grasp
        # <- bonus lost (lin_norm over the grip range gives -1 / +1). The floor slot carries the contact run (env).
        dirty = self.grip_lower + float(self.dirty) * (self.grip_upper - self.grip_lower)
        return float(self.carried), self.h_peak, dirty, 0.0, np.zeros(3)

    def observe(self, judge: PickPlaceJudge, s: HS1State) -> Potential:
        jaw_mid = 0.5 * (np.asarray(s.tcp, dtype=float) + np.asarray(s.fingertip, dtype=float))
        cube = np.asarray(s.cube, dtype=float)
        self.dirty = not judge.clean
        u = max(0.0, float(s.cube_bottom))
        # Both jaws on the cube with it in the jaw wedge, or holding it off the floor (the wedge test misses some side grasps).
        grasped = bool(s.both_jaws and (s.between_jaws or judge.lifted))
        if not judge.lifted:
            self.carried = False
            self.h_peak = 0.0
        elif grasped:
            self.h_peak = max(self.h_peak, u)
            self.carried |= u >= LIFT_H_M
        e = float(np.linalg.norm(cube[:2] - TARGET_XY))

        if self.carried and judge.lifted and judge.resting_inside and judge.released:
            opening = _unit((float(s.jaw_gap) - GAP_CUBE_M) / OPEN_MARGIN_M)
            if opening < 1.0:
                return Potential(3, {"opening": opening}, level=(3.0 + opening) / N_LEVELS)
            hold = float(judge.hold_fraction)
            return Potential(4, {"hold": hold}, level=(4.0 + hold) / N_LEVELS)
        if grasped and self.carried:
            dz = max(0.0, u - e)
            far = max(0.0, 1.0 - (e + dz) / self.carry_e_max)
            near = TARGET_W_M / (TARGET_W_M + float(np.hypot(e, u)))
            return Potential(2, {"far": far, "near": near}, level=(2.0 + 0.5 * far + 0.5 * near) / N_LEVELS)
        if grasped:
            lift = _unit(u / LIFT_H_M)
            return Potential(1, {"lift": lift}, level=(1.0 + lift) / N_LEVELS)
        d = float(np.linalg.norm(jaw_mid - cube))
        reach = APPROACH_D0_M / (APPROACH_D0_M + d)
        chi = _unit((GAP_OPEN_M - float(s.jaw_gap)) / (GAP_OPEN_M - GAP_CUBE_M)) if s.between_jaws else 0.0
        return Potential(0, {"reach": reach, "close": chi}, level=(0.5 * reach + 0.5 * chi) / N_LEVELS)


def pbt3_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool) -> tuple[float, dict[str, float]]:
    _, terms = pbt_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed)
    terms["floor_stuck"] = -FLOOR_STUCK_COST if floor_stuck else 0.0
    return sum(terms.values()), terms
