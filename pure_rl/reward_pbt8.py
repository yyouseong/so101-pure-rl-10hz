"""Reward pbt8: pbt3's staged potential unchanged, plus a height credit linear up to 40 mm (user decision 2026-12-10).

pbt7 (40 mm in place before the carry, success bonus gated on it) stopped grasping by 0.95M: with no carry or
success reachable until that exact lift was found, a grasp earned only a few steps of lower time cost against cube
outs, drops and the drag cost (0.65M, 24 stochastic episodes: -104 with a grasp, -98 without). pbt8 keeps every
pbt3 score (12.5 mm lift, carry from anywhere, success without a lift gate) and adds

  Phi = Phi_pbt3 + W_H * min(1, h_peak / HEIGHT_H)   in stages 1-4 (0 in stage 0), HEIGHT_H = 40 mm, W_H = 1
  L   = Phi / (N_LEVELS + W_H)                       (L stays in [0, 1], so the time cost stays a cost)

h_peak is pbt3's peak cube-bottom height while grasped; it resets when the judge drops the lift, so lowering the
cube onto the target keeps the credit and dropping it loses it. Reaching 40 mm raises L for the rest of the episode,
so it lowers the time cost every later step, not only through the shaping.
floor: -DRAG_COST_PER_MM * robot floor drag mm, stage >= 1 or after the environment's first success (pbt7's).
"""

from __future__ import annotations

from .judge import PickPlaceJudge
from .reward import Potential
from .reward_hs1 import HS1State
from .reward_pbt3 import N_LEVELS, SideGraspPotential, _unit, pbt3_reward
from .reward_pbt5 import FLOOR_COST_FROM_STAGE

PBT8_VERSION = "pbt8"

# ---- Hand-set constants (pbt8) ----------------------------------------------------------------
HEIGHT_H_M = 0.040          # user decision 2026-12-10: the height credit is full at 40 mm
HEIGHT_W = 1.0              # one stage's worth of potential
N_LEVELS_PBT8 = N_LEVELS + HEIGHT_W
DRAG_COST_PER_MM = 1.0      # pbt7's (pbt6a's) floor drag cost


class HeightCreditPotential(SideGraspPotential):
    """pbt3's potential plus the linear height credit (module docstring)."""

    def observe(self, judge: PickPlaceJudge, s: HS1State) -> Potential:
        p = super().observe(judge, s)
        height = _unit(self.h_peak / HEIGHT_H_M) if p.stage >= 1 else 0.0
        terms = dict(p.terms, height=height)
        return Potential(p.stage, terms, level=(p.level * N_LEVELS + HEIGHT_W * height) / N_LEVELS_PBT8)


def pbt8_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool, failed: bool,
                floor_stuck: bool, drag_mm: float, stage: int, succeeded_before: bool) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed,
                           floor_stuck=floor_stuck)
    charged = stage >= FLOOR_COST_FROM_STAGE or succeeded_before
    terms["floor"] = -DRAG_COST_PER_MM * float(drag_mm) if charged else 0.0
    return sum(terms.values()), terms
