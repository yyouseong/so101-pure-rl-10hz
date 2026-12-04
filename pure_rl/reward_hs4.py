"""Reward hs4 (contact slope): hs3 with stage-2 progress that rises from the first closing step.

hs3 at 500k (docs/NEXT_RUN.md, hs4), both seeds 20060 and 20096: episodes restarted from the stage-2
archive earned 0.085-0.106 per step from the first 100k steps on (stage-0 level; hs1 0.20 at 0.1M and
0.34 from 0.3M). In the training environment the 500k policy left stage 2 within 1-2 steps after 17 of
17 stage-2 restarts (0.1% of steps in stage 2), driving x, y and z to about (-0.95, -0.9, +0.9). The
critic's Q at those states was 10.6-10.9 for every a_z and a_grip (hs1 500k: 24-30). Policy-free, a
zero action kept stage 2 for 20 of 20 steps and N(0, 0.2) actions 58% (hs1 46%), so stage 2 is not
thinner than hs1's. The difference is the score inside stage 2: hs3's progress terms are all ~0 until
the jaws touch (open e_pair 9-14 mm gives jaw_contact 0.03; depth is <= 0 for a straddle at the TCP
floor; hold needs contact), so stage 2 paid 0.311-0.316 per step for the first one or two closing steps
and had no slope toward closing. Closing a = -0.3 per step from there gives both jaws on the cube in 3-5
steps (0.39-0.43, one case stage 3 at 0.52). hs1's ``closing`` paid 0.72 at once (level 0.36).

hs4 changes, inside the reward only (stage 2 progress):
  G. ``closing``: the jaw-site gap from GAP_OPEN_M (70 mm, the widest stage-1 gap) down to the cube
     width (25 mm), linear; 1 once both jaws touch the cube, so squeezing after contact earns nothing
     more (the hs1 1.7M probe: squeezing on ejects the cube). Paid only in stage 2, where the cube is
     already between the jaws, so closing in the air is not paid.
  H. ``jaw_contact`` scale CONTACT_SLOPE_M = 15 mm instead of 5 mm, so the open e_pair (9-14 mm) is
     on the slope (0.3-0.55) instead of the tail (0.03).
  ``depth`` is dropped from stage 2 (<= 0 for a straddle, 1-4 mm at most for a wedge entry).
Stage 2 progress = mean(closing, jaw_contact, hold). Every other stage, gate and constant is hs3's.
"""

from __future__ import annotations

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF
from .reward import _unit
from .reward_hs1 import GAP_ENTRY_M, HS1State, soft
from .reward_hs3 import StraddlePotential

HS4_VERSION = "hs4"

# ---- Hand-set constants (hs4 additions) ------------------------------------------------------
GAP_OPEN_M = GAP_ENTRY_M[1]    # 70 mm: widest jaw-site gap allowed into the descent (stage 1)
CUBE_WIDTH_M = 2.0 * CUBE_HALF  # 25 mm
# H: open e_pair at stage-2 entry measured 9-14 mm (hs1 3M stall poses forced down).
CONTACT_SLOPE_M = 0.015


class ContactSlopePotential(StraddlePotential):
    """hs4: hs3 with closing and a wider contact slope in stage 2."""

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        if stage == 2:
            closing = 1.0 if s.both_jaws else _unit((GAP_OPEN_M - s.jaw_gap) / (GAP_OPEN_M - CUBE_WIDTH_M))
            progress = {
                "closing": closing,
                "jaw_contact": soft(s.pair_distance, CONTACT_SLOPE_M),
                "hold": progress["hold"],
            }
        return stage, progress
