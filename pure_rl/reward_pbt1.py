"""Reward pbt1 (potential-based shaping + stage-weighted time cost; the version names restart here).

v10-hs14 cycled through three local optima (docs/NEXT_RUN.md, pbt1): ending after the progress pay (v10-v13,
hs7, hs9-hs13), freezing under a failure cost (v12, hs8, hs12) and parking on a per-step stage pay (v14,
hs1-hs6). All three need an exit the policy can choose (robot floor contact, collision) or a positive
pay for staying. pbt1 removes both, in three changes:

  1. Only the cube leaving the workspace ends an episode as a failure (task.robot_contact_ends: false).
     Robot floor contact and collisions are recorded; a success after them ends the episode without the
     bonus (hs13's floor tolerance and any collision decide "clean"). The policy has no cheap exit.
  2. r = K (gamma L' - L) - (K / N)(1 - L') + K [clean success] - K [cube out], with L the hs14 level
     (stage + progress) / 7 in [0, 1], K = 100 (week11 bonus) and N = 600 steps. L' = 0 on a failure step.
     * Shaping (Ng et al. 1999): progress pays K dL when made and is returned on loss; a failure forfeits
       K L. Summed with discounting it is gamma^T K L_T - K L_0 for any path, so it cannot be harvested.
       A success keeps L' (ending at the goal gives the shaping nothing back, the bonus decides).
     * Time cost: every step costs (K / N)(1 - L') <= 1/6, less at higher levels, so staying anywhere loses
       value (no parking) and the level gap does not wash out of the critic (the v9 PBRS problem, B5):
       staying at L costs (K / N)(1 - L) / (1 - gamma), 83 (1 - L) at gamma 0.998, 12 per stage.
  3. gamma 0.998 and gSDE exploration (config): a success 300 steps away is worth 0.55 of the bonus
     (0.05 at gamma 0.99), and PBRS pays back (1 - gamma) K L per held step, 5x less than at 0.99.
"""

from __future__ import annotations

from .reward import FAILURE_PENALTY, SUCCESS_BONUS
from .reward_hs14 import DenseStagePotential

PBT1_VERSION = "pbt1"

# ---- Hand-set constants (pbt1) ----------------------------------------------------------------
SHAPING_SCALE = 100.0   # K: the whole level range 0 -> 1 is worth one success bonus
TIME_COST = 100.0 / 600  # K / N: a full episode at level 0 costs one success bonus (undiscounted)


class LevelPotential(DenseStagePotential):
    """pbt1 uses hs14's Markov stages and progress (hs11 B, C, O; no gates); only the level is read."""


def pbt_reward(level_prev: float, level: float, gamma: float, *, success: bool, clean: bool,
               failed: bool) -> tuple[float, dict[str, float]]:
    nxt = 0.0 if failed else float(level)
    terms = {
        "shaping": SHAPING_SCALE * (gamma * nxt - float(level_prev)),
        "time": -TIME_COST * (1.0 - nxt),
        "success": SUCCESS_BONUS if success and clean else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
