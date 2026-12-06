"""Reward hs8 (place): hs7 with a stage 5 that needs a slow cube and a floor contact that undoes the progress.

hs7 at 3M (docs/NEXT_RUN.md, hs8), five seeds on two PCs: DEV lift 93-100 %, both-jaw grasp 100 %, mean
best stage 4.0-5.0, success 0 (one 1/30 at 1.25M), and every DEV episode ends with the robot on the board.
  * s20084, s20108 carry at full speed, pass within 10 mm of the target for 2-3 steps (stage 5 and part
    of ``lower`` are paid once, as a new best), carry on 50-90 mm past it and push the held cube onto the
    board until the moving jaw tip touches it (tip 0.3-0.9 mm, z command -0.2 to -0.6).
  * s20060, s20096 (this PC) reach stage 4 at step ~50 and put the cube back down off target the same way
    (critic Q ~0 after stage 4); s20072 never comes closer than 39 mm.
  * The grasp itself is high enough: the lowest jaw site at the first both-jaw contact is 8.7 / 9.7 mm
    over the board (median, s20060 / s20096) and 8.8 / 10.3 mm over the cube bottom while carried.
  * From the policies' own carry states a fixed "stop over the target, lower, open while rising"
    sequence succeeds 56/58 (stage-5 start) and 57/58 (stage-4 start) on s20084 / s20108; opening in place
    succeeds 28/58 because the opening moving jaw swings down onto the board.
In hs7 a new best can be taken and then thrown away at no cost: floor contact only ends the episode,
whose remaining stream the critic already values at ~0. hs8 changes, inside the reward only:
  U. Stage 5 (lower over the target) also needs the cube to move slowly in the plane: cube xy speed at
     most PLACE_XY_SPEED_MS (1 mm per 50 ms step). A fly-by stays in stage 4 (carry, closer is better).
  V. Floor contact (which ends the episode, PDF failure) costs BEST_GAIN_SCALE * B, the best level of the
     episode: everything the progress paid since level 0 is taken back, so a floor contact after any
     progress is worse than stopping. B is already in the privileged observation (hs7 T), so the
     penalty is a function of the observation. Collision and leaving the workspace keep the week11 -100.
Every other stage, gate, constant and the hs6/hs7 environment (0.5 N*m gripper) is hs7's.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import TARGET_XY
from .reward import FAILURE_PENALTY, SUCCESS_BONUS
from .reward_hs1 import CARRY_BAND_M, CARRY_SCALE_M, HEIGHT_SCALE_M, HS1State, band, soft
from .reward_hs2 import SLIP_SCALE_MS
from .reward_hs7 import BEST_GAIN_SCALE, BestProgressPotential

HS8_VERSION = "hs8"

# ---- Hand-set constant (hs8) -----------------------------------------------------------------
PLACE_XY_SPEED_MS = 0.02  # U: cube xy speed to count as lowering over the target (1 mm per step at 20 Hz)


class PlacePotential(BestProgressPotential):
    """hs8: hs7 with a slow-cube gate on stage 5."""

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        if stage == 5 and s.cube_xy_speed > PLACE_XY_SPEED_MS:
            # hs2-hs7 stage 4 (carry) terms for the same state.
            target_err = float(np.linalg.norm(s.cube[:2] - TARGET_XY))
            height_ok = band(s.cube_bottom, *CARRY_BAND_M, HEIGHT_SCALE_M)
            stage, progress = 4, {"carry": height_ok * soft(target_err, CARRY_SCALE_M),
                                  "no_slip": soft(s.slip_speed, SLIP_SCALE_MS)}
        return stage, progress


def place_reward(gain: float, best: float, *, success: bool, failed: bool, floor_contact: bool,
                 floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    """hs7's reward plus V: - BEST_GAIN_SCALE * best on the floor contact that ends the episode."""
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "floor_refund": -BEST_GAIN_SCALE * float(best) if floor_contact else 0.0,
    }
    return sum(terms.values()), terms
