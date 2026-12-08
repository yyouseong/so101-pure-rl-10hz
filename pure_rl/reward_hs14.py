"""Reward hs14 (dense convex stage pay): a Markov per-step pay of the current state, rising steeply by stage.

Twenty-odd designs (v10-v21, hs1-hs13; docs/NEXT_RUN.md, hs14) cycled through three local optima:
  * parking (v14, hs1-hs6): the per-step stage level paid stage 2 0.29-0.36 per step and the next stage
    only +0.14 more, while a failed try lost 0.15-0.29 per step, so the policy stayed in stage 2;
  * harvest then end (v10-v13, hs7, hs9-hs11): one-off progress pay leaves nothing to earn after the
    best level, and SAC's entropy term (alpha * log pi ~ 0.047 per step) makes surviving cost, so ending
    on the floor was optimal (92-99 % of training episodes);
  * freezing (v12, hs8, hs12, hs10's 10 mm stop): costs on failure or take-backs hit the early
    exploration, where failures are common, before any approach gain.
hs7-hs13 patched the second with latches (B, P, start_best, F'), each path-dependent.

hs14, inside the reward only (stages and stage terms of hs11 B, C, O; hs13's judge with short floor touches):
  D. Every step pays r(s) = low_k + (high_k - low_k) * p for the current stage k and in-stage progress p:
     stages 0-2 (approach, descend, close) share 0 -> 0.05, stage 3 (grasp, lift to 40 mm) 0.05 -> 0.30,
     stage 4 (carry) 0.30 -> 0.55, stage 5 (lower over the target) 0.55 -> 0.70, stage 6 (open, retreat,
     hold) 0.70 -> 0.85; +100 on a valid success; -100 on a collision or leaving the workspace; 0 on the
     step an episode fails. No latch decides the pay: B, P, take-backs and floor costs are gone.
     * Upper bound: r < 0.85 < (1 - gamma) * 100, so staying anywhere forever (<= 85) is worth less than
       a success; the place chain (~0.6-0.8 per step, then +100) beats hovering over the target (~0.6).
     * Once lifted r >= 0.30 >> the entropy cost, so ending the episode loses a positive stream: the
       floor-contact cost grows with progress by itself, and is small before the grasp (no freezing).
     * Before the grasp r <= 0.05, about the entropy cost (0.047): parking there gains nothing. Probed with
       0.10 instead, parking in stage 2 (soft +2.4) tied with closing and lifting (+2.5); with 0.05 it is -1.1
       against +2.0. Lifting pays 6x the pre-grasp cap (hs1-hs6's next-stage ratio was 0.14 / 0.36).
  E. Stage 5 is hs1's (lifted, within 10 mm of the target) without hs10 Z / hs11 H: a fly-by over the
     target earns one step of a higher pay, not a one-off bonus, so the step and hysteresis gates and their
     path dependence are not needed.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import TARGET_XY
from .reward import FAILURE_PENALTY, SUCCESS_BONUS, _unit
from .reward_hs1 import LIFT_H_M, N_STAGES_HS1, PLACE_XY_TOL_M, RELEASE_H_M, HS1State, soft
from .reward_hs2 import SLIP_SCALE_MS
from .reward_hs7 import BestProgressPotential
from .reward_hs11 import LIFT_SHARE, LOWER_SHARE, TIP_CLEAR_M, PostLiftPotential, carry_score

HS14_VERSION = "hs14"

# ---- Hand-set constants (hs14) ----------------------------------------------------------------
# Per-step pay at the start of each stage (index = stage) and at the end of stage 6.
STAGE_PAY = (0.0, 0.05 / 3, 0.10 / 3, 0.05, 0.30, 0.55, 0.70, 0.85)


def stage_pay(stage: int, progress: float) -> float:
    k = int(np.clip(stage, 0, N_STAGES_HS1 - 1))
    p = float(np.clip(progress, 0.0, 1.0))
    return STAGE_PAY[k] + (STAGE_PAY[k + 1] - STAGE_PAY[k]) * p


class DenseStagePotential(PostLiftPotential):
    """hs14: hs11's stage terms (B, C, O) on hs7's stages, without the stage-5 step and hysteresis gates (E)."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.pay_stage = 0

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State):
        stage, progress = BestProgressPotential._stage_progress(self, judge, s)
        d = float(np.linalg.norm(np.asarray(s.cube[:2], dtype=float) - TARGET_XY))
        if stage == 3:
            rest = float(np.prod([v for k, v in progress.items() if k != "lift"]))
            progress = {"lift_hold": LIFT_SHARE * progress["lift"] + (1.0 - LIFT_SHARE) * rest}
        elif stage == 4:
            progress = {"carry": carry_score(s, d)}
        elif stage == 5:
            lower = _unit((LIFT_H_M - s.cube_bottom) / (LIFT_H_M - RELEASE_H_M))
            on_target = soft(d, PLACE_XY_TOL_M) * soft(s.slip_speed, SLIP_SCALE_MS)
            progress = {"place": LOWER_SHARE * lower + (1.0 - LOWER_SHARE) * on_target}
        elif stage == 6:
            clear = min(float(s.tcp[2]), float(s.fingertip[2])) - s.board_top
            progress = {**progress, "opening": progress["opening"] * _unit(clear / TIP_CLEAR_M)}
        self.pay_stage = stage
        return stage, progress

    def step_pay(self, level: float, failed: bool) -> float:
        """D: the per-step pay of the current state (level = (stage + mean progress) / 7, hs7); 0 on a failure step."""
        if failed:
            return 0.0
        return stage_pay(self.pay_stage, float(level) * N_STAGES_HS1 - self.pay_stage)


def dense_stage_reward(pay: float, *, success: bool, failed: bool,
                       floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    terms = {
        "stage_pay": float(pay),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
