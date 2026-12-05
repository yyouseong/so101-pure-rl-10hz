"""Reward hs6 (grip force): hs5 with a hold that pays a closing gripper, for the 0.5 N*m gripper.

All five hs runs stop at keeping a grasp (docs/NEXT_RUN.md, hs6). Measured on the hs5 3M policies:
  * the week11 gripper command is a joint change of a * 0.22 rad from the measured position into a
    position servo with kp 998; |a| > 0.015 already saturates the 3.35 N*m force limit, so the gripper
    is in effect "full squeeze / no force / open";
  * a full squeeze drives the jaw collision meshes 3-9 mm into the 25 mm cube and pushes it out sideways
    (17-24 mm in 5 steps; 0/8 lifts above 40 mm at any jaw height 15-21 mm, stiffer contact solref
    0.005 the same), so the grasp held only for a command of exactly 0;
  * with a ~ N(0, sigma) after contact and z up, the cube held 30 steps for 88% at sigma 0, 29% at
    0.05, 4% at 0.1, 0% at 0.2; the policies' gripper exploration std at contact is ~0.12, so training
    saw contact -> loss, the critic learned that contact is worse than parking (hs3, hs4) and hs5's
    contact jump was farmed by 1-2 step taps (s20072: ~76 taps per episode, cube at most 8.6 mm).
  * with the gripper force limit at 0.5 N*m (config ``task.gripper_force_limit_nm``, user decision
    2026-12-06), squeezing holds: a = -1 lifted 12/14 above 40 mm, a = -0.5 + N(0, 0.3) 12/14.
hs6 changes, inside the reward only (the force limit is in the environment config):
  M. The hold term in stages 3-5 pays "not opening" instead of hs2's still command, since the hold is
     now a squeeze: ``grip_hold`` = 1 - tanh(max(a_grip, 0) / HOLD_CMD_SCALE), progress in stage 3
     (replacing hs5's ``grip_still``) and the ``c_hold`` compliance in stages 3-5.
  N. Before the PDF lift, stage 3 pays lift, no_slip and grip_hold (hs5's free straight_lift = 1 is
     dropped, so the height counts for a third of the progress).
Every other stage, gate and constant is hs5's.
"""

from __future__ import annotations

from .judge import PickPlaceJudge
from .reward import _unit
from .reward_hs1 import HS1State, soft
from .reward_hs2 import HOLD_CMD_SCALE
from .reward_hs5 import ContactGraspPotential

HS6_VERSION = "hs6"
# Gripper force limit (N*m) the hs6 environment config sets (measured: 0.3-0.5 hold under noise).
HS6_GRIPPER_FORCE_NM = 0.5


def grip_hold(s: HS1State) -> float:
    """1 while the gripper command closes or holds, falling as it opens (a_grip > 0 opens)."""
    return soft(max(float(s.action[-1]), 0.0), HOLD_CMD_SCALE)


class GripForcePotential(ContactGraspPotential):
    """hs6: hs5 with a squeeze hold (not opening) in place of a still gripper."""

    @staticmethod
    def _keep_hold(s: HS1State) -> float:
        return grip_hold(s)

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        if stage == 3:
            progress = {k: v for k, v in progress.items() if k != "grip_still"}
            if not judge.lifted:
                progress.pop("straight_lift", None)
            progress["grip_hold"] = grip_hold(s)
        return stage, progress
