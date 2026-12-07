"""Reward hs12 (held-cube pay): hs11 plus a per-step pay while the cube is carried and a fixed floor-contact cost.

hs11 at 1.55M (s20060, docs/NEXT_RUN.md, hs12): DEV lift 100 %, max stage 4.00, every episode ends on robot
floor contact, place 0 %. Traced policy (10 DEV seeds): lift to 40-44 mm, collect the stage-4 entry step
(+10 to +12: best +7.5, P +3 to +5), lower the cube outside the target over 7-8 steps (giving back P only),
then touch the floor with the jaw 5-15 steps later. Measured causes:
  * SAC's entropy term is a survival cost. At ent_coef 0.0065 and mean log pi 7.3, every step costs
    alpha * log pi = 0.047 in the soft value, ~4.7 over the 1 / (1 - gamma) horizon; ending the episode
    removes it. Delaying the give-back of P (~4.7) by one step saves (1 - gamma) * P = 0.047 per step: the
    two cancel, so holding the cube had no one-step policy-improvement gain over lowering it.
  * Below 4/7 a floor contact cost nothing (P already 0, best kept), so after the cube was put down ending
    the episode was the soft-optimal action: 100 % of training episodes ended on floor contact.
  * Holding at 50 mm for the rest of the episode returned +0.8 (discounted) against -4.7 for the policy,
    a margin the entropy cost (~4.7) nearly cancels.
hs12 changes, inside the reward only (hs11 stages, potential, observation slot):
  K. While the episode has not failed, stage 4 pays HOLD_PAY * carry per step and stages 5-6 pay HOLD_PAY
     per step (fixed, so a stage-4 -> 5/6 change never lowers the stream). Above the entropy cost over the
     target (carry ~1), about equal to it just after the lift (carry ~0.5), so hovering away from the target
     gains nothing; the discounted hover value over the target (~+5 net) stays far below the place chain
     (stages 5-6, +28) and the +100 success.
  F. A robot floor contact (which ends the episode) costs FLOOR_PENALTY at any level, so ending the episode
     is no longer free once the cube is put down. A fixed cost does not grow with progress (hs8's -100 * B
     did, and froze stage 0) and is small against the stage-0 to stage-3 chain (~57).
"""

from __future__ import annotations

from .judge import PickPlaceJudge
from .reward import FAILURE_PENALTY, SUCCESS_BONUS
from .reward_hs1 import HS1State
from .reward_hs7 import BEST_GAIN_SCALE
from .reward_hs11 import PostLiftPotential

HS12_VERSION = "hs12"

# ---- Hand-set constants (hs12) ----------------------------------------------------------------
HOLD_PAY = 0.10       # K: per-step pay in stage 4 (times carry) and stages 5-6
FLOOR_PENALTY = 5.0   # F: robot floor contact, at any level
HOLD_STAGES = (4, 5, 6)


class HeldCubePotential(PostLiftPotential):
    """hs12: hs11's potential; remembers this step's stage and carry for the per-step hold pay (K)."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.hold_stage = 0
        self.hold_carry = 0.0

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State):
        stage, progress = super()._stage_progress(judge, s)
        self.hold_stage = stage
        self.hold_carry = float(progress["carry"]) if stage == 4 else 0.0
        return stage, progress

    def hold_score(self, failed: bool) -> float:
        """K: carry in stage 4, 1 in stages 5-6, 0 below stage 4 or on a failure step."""
        if failed or self.hold_stage not in HOLD_STAGES:
            return 0.0
        return self.hold_carry if self.hold_stage == 4 else 1.0


def held_cube_reward(gain: float, d_post: float, hold: float, *, success: bool, failed: bool,
                     floor_contact: bool, floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "post_lift": BEST_GAIN_SCALE * float(d_post),
        "hold": HOLD_PAY * float(hold),
        "floor": -FLOOR_PENALTY if floor_contact else 0.0,
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
