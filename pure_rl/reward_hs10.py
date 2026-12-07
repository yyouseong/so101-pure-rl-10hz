"""Reward hs10 (carry signal): hs7's best-progress reward with a carry stage that pays, a Markov
take-back of the post-lift progress, a step-displacement gate for stage 5 and an opening that keeps the jaw
off the board.

hs9 at 3M (docs/hs9_analysis_and_hs10_design.md), five seeds: success 0, no DEV episode ever carried the
cube within 10 mm of the target (closest 12-92 mm), four seeds drop the cube and wait in the air, s20060
pushes it onto the board ~60 mm off target. Measured causes:
  * Stage 4 paid carry = band(h, 35-65 mm, 10 mm) * soft(d, 0.10 m), averaged with no_slip: above 75 mm
    the term is ~0 (0.11 at 75 mm, 0.02 at 85, 0 above 100) and the policies carry at 60-230 mm (s20060
    median 85 mm). In the band, 60 -> 20 mm toward the target paid +2.4.
  * In the best-progress reward a drop (stage 4 -> 0) costs nothing; hs9's refund only fired on robot
    floor contact, and it depended on B_start, which the observation does not carry.
  * hs8's stage-5 gate read the instantaneous cube xy speed, which swings 0.05-0.12 m/s even on a
    straight lift (reward_hs2.py D).
  * Opening in place swings the moving jaw onto the board (28/58 placements survive; opening while
    rising 56/58, hs7 diagnosis).
hs10 changes, inside the reward only (stages 0-3, constants and the hs6 environment are hs7's):
  X. Stage 4 has one term, carry = band(h, CARRY_BAND_M, 10 mm) * soft(d, CARRY_SCALE_M) * no_slip: the
     whole stage share follows the target distance, and carrying higher (up to 120 mm) still pays.
  Y. Losing the lift (judge.lifted True -> False: dropped, or the cube touches the board outside the
     target) or a robot floor contact, with B above LIFT_LEVEL, costs REFUND_FACTOR * 100 * (B - 4/7)
     and sets B back to 4/7. Only B (observed since hs7) and the lifted flag (observed) enter, so the
     take-back is the same for a fresh episode and a Go-Explore restart. A lost lift does not end the
     episode: picking the cube up again pays the carry again, and REFUND_FACTOR > 1 makes a drop and
     re-pick cycle a loss (also after discounting the take-back by a few dozen steps).
  Z. Stage 5 needs the cube to have moved at most PLACE_STEP_XY_M in xy over the control step
     (mean speed 0.04 m/s; a full-speed fly-by moves 8 mm), instead of hs8's instantaneous speed.
  O. Stage 6 opening is scaled by the jaw clearance over the board (lower of the two jaw sites,
     full at TIP_CLEAR_M), so opening while the moving jaw swings onto the board pays less.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .reward import FAILURE_PENALTY, SUCCESS_BONUS, _unit
from .reward_hs1 import HEIGHT_SCALE_M, N_STAGES_HS1, HS1State, band, soft
from .reward_hs2 import SLIP_SCALE_MS
from .reward_hs7 import BEST_GAIN_SCALE, BestProgressPotential
from .kinematics import TARGET_XY

HS10_VERSION = "hs10"

# ---- Hand-set constants (hs10) ----------------------------------------------------------------
CARRY_BAND_M = (0.035, 0.120)   # X: cube bottom while carrying (35 mm keeps the monitor clearance)
CARRY_SCALE_M = 0.050           # X: 1 - tanh(d / scale) of the cube-to-target xy distance
LIFT_LEVEL = 4.0 / N_STAGES_HS1  # Y: progress above entering stage 4 (carry) is taken back
REFUND_FACTOR = 1.5             # Y: take-back per unit of progress paid (> 1, see the scene probe)
PLACE_STEP_XY_M = 0.002         # Z: cube xy displacement over one 50 ms step to count as lowering
TIP_CLEAR_M = 0.005             # O: jaw-site clearance over the board for a full opening score


def carry_score(s: HS1State) -> float:
    d = float(np.linalg.norm(np.asarray(s.cube[:2]) - TARGET_XY))
    return (band(s.cube_bottom, *CARRY_BAND_M, HEIGHT_SCALE_M) * soft(d, CARRY_SCALE_M)
            * soft(s.slip_speed, SLIP_SCALE_MS))


class CarrySignalPotential(BestProgressPotential):
    """hs10: hs7 stages with X, Z, O; latches for Y (previous lifted flag) and Z (previous cube xy)."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.prev_cube_xy: np.ndarray | None = None
        self.was_lifted = False
        self.lift_lost = False

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        xy = np.asarray(s.cube[:2], dtype=float).copy()
        step_xy = np.inf if self.prev_cube_xy is None else float(np.linalg.norm(xy - self.prev_cube_xy))
        self.prev_cube_xy = xy
        self.lift_lost = self.was_lifted and not judge.lifted
        self.was_lifted = bool(judge.lifted)
        if stage == 5 and step_xy > PLACE_STEP_XY_M:
            stage = 4  # Z: passing over the target is still carrying
        if stage == 4:
            progress = {"carry": carry_score(s)}
        elif stage == 6:
            clear = min(float(s.tcp[2]), float(s.fingertip[2])) - s.board_top
            progress = {**progress, "opening": progress["opening"] * _unit(clear / TIP_CLEAR_M)}
        return stage, progress

    def take_back(self, floor_contact: bool) -> float:
        """Y: the level above LIFT_LEVEL to take back (and B reset to it) on a lost lift or floor contact."""
        if not (self.lift_lost or floor_contact) or self.best is None or self.best <= LIFT_LEVEL:
            return 0.0
        amount = self.best - LIFT_LEVEL
        self.best = LIFT_LEVEL
        return amount


def carry_signal_reward(gain: float, taken_back: float, *, success: bool, failed: bool,
                        floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    """hs7's reward plus Y: - REFUND_FACTOR * BEST_GAIN_SCALE * taken_back."""
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "take_back": -REFUND_FACTOR * BEST_GAIN_SCALE * float(taken_back),
    }
    return sum(terms.values()), terms
