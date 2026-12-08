"""Reward hs13 (floor tolerance): hs12's hold pay, the floor cost only after the lift, short floor touches allowed.

hs12 at 3M (docs/NEXT_RUN.md, hs13), s20060 / s20096: DEV lift 0, max stage <= 0.27, success 0; most
episodes ran out the 600 steps with the gripper kept away from the cube. In the first 250k steps hs11 had
touched the floor in 77 % of the episodes while reaching stages 2-4 (Go-Explore archived 325 such states);
hs12's -5 on every floor contact taught the critic "going down costs" before any approach gain, and the
archive never got a stage-2 state. The scene probes had branched from a trained hs11 policy and missed it.

Floor contacts measured with the floor termination switched off (20 DEV episodes each): a trained hs11
policy rests a jaw on the board for 363-529 steps (0.16 mm, 3 N), the v11 behaviour; grazes while grasping
go 0.3-1 mm deep with 10-38 N peaks; random actions touch for at most 9 steps in a row; z = -1 presses stop
after 1-2 steps at <= 1.3 mm (EEF_LOW and the collision check). Depth and force do not separate resting
from grazing; the duration does. The PDF has no floor rule (user decision 2026-12-08, option 2).

hs13 changes:
  T. Judge (config task.floor_touch_steps = 5, task.floor_depth_mm = 3.0): robot floor contact fails the
     episode only after more than 5 consecutive control steps (0.25 s) of contact or deeper than 3 mm.
     A success after short touches counts (and is paid). The privileged floor slot carries the contact
     run / 6, so the rule is in the observation; Go-Explore archives only states outside a contact run.
  F'. The fixed floor-contact cost (hs12 F) applies only once the episode's best level reached the lift
     (B >= 4/7): before the first lift the reward is hs11's, so exploration near the floor costs nothing.
  K is hs12's (0.1 * carry per step in stage 4, 0.1 in stages 5-6).
"""

from __future__ import annotations

from .reward import FAILURE_PENALTY, SUCCESS_BONUS
from .reward_hs7 import BEST_GAIN_SCALE
from .reward_hs12 import FLOOR_PENALTY, HOLD_PAY

HS13_VERSION = "hs13"


def lifted_floor_reward(gain: float, d_post: float, hold: float, *, success: bool, failed: bool,
                        floor_contact: bool, lifted_before: bool,
                        floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    """floor_touched is the judge's floor failure under hs13 (short touches do not void the success)."""
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "post_lift": BEST_GAIN_SCALE * float(d_post),
        "hold": HOLD_PAY * float(hold),
        "floor": -FLOOR_PENALTY if floor_contact and lifted_before else 0.0,
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
