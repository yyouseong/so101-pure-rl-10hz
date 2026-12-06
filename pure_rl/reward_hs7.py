"""Reward hs7 (best progress): hs6's stages, paid only when the episode beats its own best level.

hs1-hs6 paid the stage level of the current state on every step (reward.compute_step_reward). All
eleven 3M teachers of hs3-hs6 settled in the highest stage they could keep without risk
(docs/NEXT_RUN.md, hs7):
  * hs3, hs4, hs6 (5 seeds): parked in stage 2 with the jaws 41-58 mm open, 0.34-0.36 per step, i.e. a
    critic value of about 0.35 / (1 - gamma) = 30 (measured 24-30). hs5 (s20072) farmed the contact
    jump with 1-2 step taps (stage 3 without the cube leaving the board);
  * trying the next stage risks the stream: a lost grasp pushes the cube away and drops the level to
    stage 0-1, losing 0.15-0.29 per step, while the next stage adds at most 1/7 = 0.14. The critic was
    flat or negative in the gripper command at the parking pose (spread <= 0.05 in hs6), Q at contact
    18.6 vs 27 parked (hs4);
  * hs6 removed the physical cause (0.5 N*m gripper: once in contact, gripper 0 and z up lift 45/49
    above 40 mm) and the policies still parked in stage 2: the reward form, not the stage terms, made
    parking the best stream.
hs7 changes the reward form; stages, gates, constants and the hs6 environment (0.5 N*m) are kept:
  R. The step reward pays only the gain of the level over the best level of the episode so far,
     r_t = BEST_GAIN_SCALE * max(0, L_t - B_{t-1}), B_t = max(B_{t-1}, L_t), plus the week11 +100 on
     success and -100 on collision / leaving the workspace. Parking earns 0 per step; falling back
     costs nothing beyond the gains not yet made, so trying the next stage is never worse than
     waiting. Every step reward stays >= 0, so ending the episode on floor contact only loses the
     gains still ahead. The first step of an episode from the ready pose sets B without pay; a
     Go-Explore restart restores B with the rest of the potential (env._EPISODE_ATTRS), so a restart
     pays only for progress beyond the saved state.
  S. The level counts task progress only, L = (stage + progress) / 7: hs1's compliance share (25 %:
     workspace box, monitor and floor clearance, still cube, hold, smooth actions) would let a
     momentary compliance peak set B. Its hard counterparts stay: collision and leaving the
     workspace end the episode with -100, floor contact ends it.
  T. B is in the privileged observation (the unused grasp-grip slot of the reward references, as hs1
     put its latches in unused slots), so the reward stays a function of the teacher observation.
Total pay before success is below BEST_GAIN_SCALE (L < 1), so the +100 success term is of the same size
as the whole progress chain. A full stage is worth 100 / 7 = 14.3; closing the jaws from the measured
41-44 mm parking gap to contact pays about 4 over the 3-8 closing steps, and the contact (stage 3)
about 14 more.
"""

from __future__ import annotations

from .reward import FAILURE_PENALTY, SUCCESS_BONUS, Potential
from .reward_hs1 import N_STAGES_HS1, HS1State
from .reward_hs6 import GripForcePotential

HS7_VERSION = "hs7"

# ---- Hand-set constant (hs7) -----------------------------------------------------------------
BEST_GAIN_SCALE = 100.0  # reward per unit of level gain; the whole chain (L 0 -> 1) is worth the success bonus


class BestProgressPotential(GripForcePotential):
    """hs7: hs6 stages with a progress-only level and the episode-best latch for the gain reward."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.best: float | None = None

    def _potential(self, stage: int, progress: dict[str, float], s: HS1State) -> Potential:
        compliance = self._compliance(stage, s)  # logged with the terms, not scored (S)
        p = sum(progress.values()) / len(progress)
        level = (stage + min(p, 1.0 - 1e-9)) / N_STAGES_HS1
        return Potential(stage, {**progress, **compliance}, level=level)

    def gain(self, level: float) -> float:
        """Level gain over the episode best (0 on the first step), and update the best."""
        if self.best is None:
            self.best = float(level)
            return 0.0
        g = max(0.0, float(level) - self.best)
        self.best = max(self.best, float(level))
        return g

    def references(self):
        d, h_peak, _, grip_at_place, rel = super().references()
        best = 0.0 if self.best is None else self.best
        # observation.privileged_extra maps this slot with lin_norm over the grip range: 2 * B - 1.
        return d, h_peak, self.grip_lower + best * (self.grip_upper - self.grip_lower), grip_at_place, rel


def best_progress_reward(gain: float, *, success: bool, failed: bool, floor_touched: bool = False
                         ) -> tuple[float, dict[str, float]]:
    """R: BEST_GAIN_SCALE * gain, + 100 on a valid success, - 100 on collision / leaving the workspace."""
    terms = {
        "best_progress": BEST_GAIN_SCALE * float(gain),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
