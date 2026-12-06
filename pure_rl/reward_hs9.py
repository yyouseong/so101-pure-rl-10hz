"""Reward hs9 (carry refund): hs8 with a floor-contact refund limited to the progress made after the lift.

hs8 at 1.6M (docs/NEXT_RUN.md, hs9), s20060 / s20096 on this PC, stopped: DEV max stage 0.00, lift 0,
grasp 0 at every evaluation from 0.05M to 1.6M (hs7 at 1.0M: stage 3.5-3.9, lift 70-90 %); training
episodes from the ready pose reach stage 0.00-0.02 and earn only the servo settling (+2-3).
hs8's V (floor contact costs BEST_GAIN_SCALE * B) was wrong in two ways:
  * The progress paid in an episode is 100 * (B - B_0) (B_0 the level at its first step), so with V an
    episode ending on the floor returns -100 * B_0 however far it got: progress gave no credit unless the
    episode also avoided the floor, and early in training nearly every progressing episode ended on it
    (hs7 0-0.5M: 84-98 %). Holding still (+2) became the best policy.
  * A Go-Explore restart restores B, so a floor contact also took back progress the restarted episode
    never earned (s20096 stage-2 restarts: floor 78-100 %, mean return -23 to -29).
hs9 keeps hs8's U (stage 5 needs a slow cube) and replaces V with:
  W. The floor contact that ends the episode takes back only the progress past the lift that this
     episode (or this restart) earned: BEST_GAIN_SCALE * max(0, B - max(B_start, LIFT_LEVEL)), with
     LIFT_LEVEL = 4/7 (entering stage 4, carry) and B_start the best level when the episode or restart
     began. Approach, grasp and lift learn as in hs7 (floor contact free, as hs7 reached lift 93-100 %);
     the carry, place and release gains that hs7 threw away by pushing the held cube onto the board are
     lost again on a floor contact, so a fly-by and plunge is worth no more than holding the cube.
B and B_start are latches of the potential (B is in the privileged observation since hs7; B_start is the
episode's first B or the restored B, both determined by the episode's start).
"""

from __future__ import annotations

from .reward import FAILURE_PENALTY, SUCCESS_BONUS
from .reward_hs1 import N_STAGES_HS1
from .reward_hs7 import BEST_GAIN_SCALE
from .reward_hs8 import PlacePotential

HS9_VERSION = "hs9"

# ---- Hand-set constant (hs9) -----------------------------------------------------------------
LIFT_LEVEL = 4.0 / N_STAGES_HS1  # W: only progress past entering stage 4 (carry) is refunded on floor contact


class CarryRefundPotential(PlacePotential):
    """hs9: hs8 stages (slow-cube stage 5) with the start-of-episode best latch for the refund."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.start_best: float | None = None

    def gain(self, level: float) -> float:
        first = self.best is None
        g = super().gain(level)
        if first:
            self.start_best = self.best
        return g

    def restart(self) -> None:
        """A Go-Explore restart begins a new refund window at the restored best."""
        self.start_best = self.best

    def refund_base(self) -> float:
        start = 0.0 if self.start_best is None else self.start_best
        return max(start, LIFT_LEVEL)


def carry_refund_reward(gain: float, best: float, refund_base: float, *, success: bool, failed: bool,
                        floor_contact: bool, floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    """hs7's reward plus W: - BEST_GAIN_SCALE * max(0, best - refund_base) on the floor contact that ends the episode."""
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "floor_refund": -BEST_GAIN_SCALE * max(0.0, float(best) - float(refund_base)) if floor_contact else 0.0,
    }
    return sum(terms.values()), terms
