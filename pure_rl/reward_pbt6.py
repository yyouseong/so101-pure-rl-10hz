"""Reward pbt6a / pbt6b: pbt5 with the floor cost charged per millimetre of robot drag on the floor (user request 2026-12-09).

pbt5 charged -1.0 x (fraction of the step's physics samples with robot-floor contact) from stage 1 on. At 2.1M
(seed 20060, 60 clean seeds) the jaw tips still touched the board in 60 % of episodes, about 13 ms and 1.3 mm of
drag (max 5.6 mm) per episode, almost all at the grasp. The floor term came to about 0.3 per episode against +20 for
reaching stage 1, so avoiding it bought little. The user asked for close to zero drag.

pbt6 = pbt5 with the floor term replaced by

  floor         -DRAG_COST_PER_MM[version] * (robot floor drag of the step, mm)
                on steps that end in stage >= FLOOR_COST_FROM_STAGE, and in stage 0 too once this environment
                has had a successful episode (user decision 2026-12-09, see below)

Drag of a step: the sum over its physics samples of (largest horizontal speed among the robot geoms touching the
floor in that sample) x timestep (judge.StepFacts.robot_floor_drag_mm). Every contact counts, no tolerance.

Constants (measured 2026-12-09 on pbt5 checkpoints with training-like stochastic actions, 40 episodes each):
  upper bound  stage 1 pays +20 (100 / 5 levels). Drag after the grasp peaked at 1.4M, just after the grasp was
               learned: mean 3.5, p90 6.4, max 7.9 mm. 20 / 6.4 = 3.1 per mm; above it a grasp can cost more
               than it pays while the grasp is being learned (the hs8 / hs12 freeze, one stage later).
  lower bound  avoiding the drag takes about 2-3 more steps at the time cost 100/600 * (1 - L') ~ 0.17 per step,
               about 0.5, against a 1.3 mm median drag: 0.4 per mm (estimate, not measured).
  pbt6a 1.0 per mm   about the geometric middle of [0.4, 3.1]
  pbt6b 3.0 per mm   near the upper bound
Stage 0 is free until the first success: a floor cost before the first grasp froze SAC in stage 0 twice (hs8,
hs12). But pbt5 at 2.7M (60 clean seeds) dragged 15.6 mm in stage 0 in one episode (114 ms, before the grasp), and
stage 0 held 81 of the 203 contact samples. So once an environment has had a successful episode (a latch kept across
its resets, never in the Go-Explore episode state), stage 0 is charged the same per-mm cost. With 12 training
environments the latches flip one by one around the first successes.
"""

from __future__ import annotations

from .reward_pbt3 import pbt3_reward
from .reward_pbt5 import FLOOR_COST_FROM_STAGE

PBT6A_VERSION = "pbt6a"
PBT6B_VERSION = "pbt6b"
PBT6_VERSIONS = (PBT6A_VERSION, PBT6B_VERSION)

# ---- Hand-set constants (pbt6) ----------------------------------------------------------------
DRAG_COST_PER_MM = {PBT6A_VERSION: 1.0, PBT6B_VERSION: 3.0}


def pbt6_reward(version: str, level_prev: float, level: float, gamma: float, *, success: bool, clean: bool,
                failed: bool, floor_stuck: bool, drag_mm: float, stage: int,
                succeeded_before: bool) -> tuple[float, dict[str, float]]:
    _, terms = pbt3_reward(level_prev, level, gamma, success=success, clean=clean, failed=failed,
                           floor_stuck=floor_stuck)
    charged = stage >= FLOOR_COST_FROM_STAGE or succeeded_before
    terms["floor"] = -DRAG_COST_PER_MM[version] * float(drag_mm) if charged else 0.0
    return sum(terms.values()), terms
