"""Reward hs11 (post-lift potential): hs7's best progress up to the lift, a two-way potential difference after it.

hs10 at 3M (docs/NEXT_RUN.md, hs11), s20060 / s20096: DEV lift 77-93 % but the cube rises only 0-12 mm
(median 7-9), max stage 3.00 in 60/60 DEV episodes, every episode ends on robot floor contact; 0 of
21,253 stage-4 restarts earned a positive return. Measured causes:
  * Above stage 4 the take-back (1.5 x the post-lift progress) made "carry, then fail" worse than "fail at
    once" (R = G - 1.5 (d0 + G)) while no policy could yet place, so carrying was punished.
  * Stage 3 was the mean of lift, straight_lift, no_slip and grip_hold: the lift latch paid 3/4 of the
    stage at once and 10 -> 40 mm paid +2.1; hs10's carry term (soft(d, 0.05 m), ~0.04 at the 90-106 mm
    where stage 4 begins) cut the stage-4 entry step from hs7's +9.9 to +1.5. At the policy's peak
    (~10 mm) the critic valued z = +1 the same as its own action, although lifting to 45 mm returned +3.3
    more.
  * soft(d, 0.05 m) is flat beyond ~100 mm.
hs11 changes, inside the reward only (stages 0-2, gates, hs6 environment as hs7):
  A. Below LIFT_LEVEL = 4/7 the step reward is hs7's 100 * max(0, min(L, 4/7) - B). Above it the post-lift
     progress P = max(0, L - 4/7) pays its two-way difference 100 * (P_t - P_{t-1}); an episode that ends in
     failure (robot floor contact, collision, leaving the workspace) ends at P = 0, so it gives back all of
     P. A timeout or a success keeps P. A drop (stage < 4) sets P = 0 at once. hs9/hs10's take-back is gone.
  M. The observation slot that carried B since hs7 carries min(B, 4/7) + P: B, P_{t-1} and "was in stage
     5 or later" (slot >= 5/7) are all in the observation.
  B. Stage 3 progress is 0.6 * lift + 0.4 * (product of the other hs6 stage-3 terms).
  C. Stage 4 carry = band(h, low(d), 120 mm) * no_slip * (0.3 + 0.7 * dist(d)), dist(d) = 0.5 * unit(1 -
     d / 0.25 m) + 0.5 * soft(d, 0.04 m), low(d) = 35 mm * unit((d - 15 mm) / 30 mm): the height floor
     fades out over the target, so leaving stage 5 there is not a cliff.
  H. Stage 5 is entered within 10 mm of the target with a cube step of at most 2 mm (hs10 Z) and kept,
     once P >= 1/7 (stage 5 or later on the previous step), within 15 mm with a step of at most 4 mm.
     Stage 5 progress is 0.7 * lower + 0.3 * on_target * no_slip.
  O. Stage 6 opening is scaled by the jaw clearance over the board (hs10 O).
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import TARGET_XY
from .reward import FAILURE_PENALTY, SUCCESS_BONUS, _unit
from .reward_hs1 import HEIGHT_SCALE_M, LIFT_H_M, N_STAGES_HS1, PLACE_XY_TOL_M, RELEASE_H_M, HS1State, band, soft
from .reward_hs2 import SLIP_SCALE_MS
from .reward_hs7 import BEST_GAIN_SCALE, BestProgressPotential

HS11_VERSION = "hs11"

# ---- Hand-set constants (hs11) ----------------------------------------------------------------
LIFT_LEVEL = 4.0 / N_STAGES_HS1
STAGE5_P = 1.0 / N_STAGES_HS1     # P at the start of stage 5
LIFT_SHARE = 0.6                  # B: share of the lift height in stage 3
HOLD_SHARE = 0.3                  # C: share of stage 4 paid for carrying at all
CARRY_HIGH_M = 0.120              # C: highest carried cube bottom with a full score
CARRY_LOW_M = 0.035               # C: lowest carried cube bottom away from the target
LOW_FADE_START_M = 0.015          # C: the height floor is 0 within this of the target
LOW_FADE_M = 0.030                # C: ... and reaches CARRY_LOW_M this much farther out
DIST_LINEAR_M = 0.25              # C: linear distance term reaches 0 here
DIST_NEAR_M = 0.04                # C: near-target tanh scale
ENTER_STEP_M = 0.002              # H: cube xy step to enter stage 5 (hs10 Z)
KEEP_STEP_M = 0.004               # H: cube xy step to stay in stage 5
KEEP_XY_M = 0.015                 # H: target distance to stay in stage 5
LOWER_SHARE = 0.7                 # H: share of the lowering in stage 5
TIP_CLEAR_M = 0.005               # O


def dist_score(d: float) -> float:
    return 0.5 * _unit(1.0 - d / DIST_LINEAR_M) + 0.5 * soft(d, DIST_NEAR_M)


def carry_floor(d: float) -> float:
    return CARRY_LOW_M * _unit((d - LOW_FADE_START_M) / LOW_FADE_M)


def carry_score(s: HS1State, d: float) -> float:
    height = band(s.cube_bottom, carry_floor(d), CARRY_HIGH_M, HEIGHT_SCALE_M)
    return height * soft(s.slip_speed, SLIP_SCALE_MS) * (HOLD_SHARE + (1.0 - HOLD_SHARE) * dist_score(d))


class PostLiftPotential(BestProgressPotential):
    """hs11: hs7 stages with B, C, H, O, and the latches for A / M (P of the previous step) and H (cube xy)."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.prev_post = 0.0
        self.prev_cube_xy: np.ndarray | None = None

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        xy = np.asarray(s.cube[:2], dtype=float).copy()
        step_xy = np.inf if self.prev_cube_xy is None else float(np.linalg.norm(xy - self.prev_cube_xy))
        self.prev_cube_xy = xy
        d = float(np.linalg.norm(xy - TARGET_XY))
        was5 = self.prev_post >= STAGE5_P - 1e-9
        if stage == 5 and step_xy > (KEEP_STEP_M if was5 else ENTER_STEP_M):
            stage = 4
        elif stage == 4 and was5 and judge.lifted and d <= KEEP_XY_M and step_xy <= KEEP_STEP_M:
            stage = 5  # hs1 cuts stage 5 at 10 mm; H keeps it out to 15 mm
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
        return stage, progress

    def step_gains(self, level: float, failed: bool) -> tuple[float, float]:
        """A: (gain of min(L, 4/7) over B, P_t - P_{t-1}); P_t is 0 when the episode ends in failure."""
        low = min(float(level), LIFT_LEVEL)
        if self.best is None:
            self.best, gain = low, 0.0
        else:
            gain = max(0.0, low - self.best)
            self.best = max(self.best, low)
        post = 0.0 if failed else max(0.0, float(level) - LIFT_LEVEL)
        d_post, self.prev_post = post - self.prev_post, post
        return gain, d_post

    def references(self):
        d, h_peak, _, grip_at_place, rel = super().references()
        slot = (0.0 if self.best is None else min(self.best, LIFT_LEVEL)) + self.prev_post
        # observation.privileged_extra maps this slot with lin_norm over the grip range: 2 * slot - 1.
        return d, h_peak, self.grip_lower + slot * (self.grip_upper - self.grip_lower), grip_at_place, rel


def post_lift_reward(gain: float, d_post: float, *, success: bool, failed: bool,
                     floor_touched: bool = False) -> tuple[float, dict[str, float]]:
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "post_lift": BEST_GAIN_SCALE * float(d_post),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
