"""Reward hs5 (contact grasp): hs4 with both-jaw contact as the start of stage 3 and a still gripper there.

Two 3M diagnoses on 2026-12-05 (docs/NEXT_RUN.md, hs5) found the same plateau:
  hs3 s20072 / s20084 / s20108 (other PC): the policies park in stage 2 with the jaws 40-80 mm open
  around the cube, gripper command 0, pressing down, at ~0.35 per step; both jaws touch in 0-2% of
  stage-2 steps and the critic's Q changes by 0.1-0.5 over the gripper and z commands. Closed until
  both jaws touch and then lifted with the gripper still, s20072 lifted the cube in 28/30 (25 above
  40 mm); handed back to the policy after contact, the contact was lost within 1-2 steps.
  hs4 s20060 (this PC): 63-65% of steps in stage 2 (99.9% straddled), gap 58 mm, both jaws 0%, step
  reward 0.34, Q flat over the gripper (<= 0.5). Closing -0.3 per step from the policy's stage-2
  states: both jaws touch after 3-4 steps (15/18). Gripper 0 after contact with the policy's own z:
  7/8 reach stage 4 and carry the cube 63-176 mm with no loss (60-step return ~36, parking ~20).
  Squeezing on after contact loses the cube: -0.05 per step after ~20 steps, -0.1 after 10-15. The
  policy itself answers contact with a_grip ~ +1 (opens).
The contact step paid 0.42 against 0.34 for parking, while a lost cube drops to stage 0 (~0.08).

hs5 changes, inside the reward only:
  I. Both jaws on the cube in stage 2 (straddle or wedge, i.e. the cube between the jaws) is stage 3
     before the PDF lift too, so closing to contact is a stage jump (+1/7 per step) instead of +0.08.
     Stage 3 pays the cube height (``lift``) from there, as for a lifted cube.
  J. Stage 3 progress ``grip_still`` = 1 - tanh(|a_grip| / HOLD_CMD_SCALE) (hs2's c_hold scale, 0.05):
     the measured hold is a gripper command of 0 after contact; squeezing on ejects the cube and
     opening drops it. hs2's compliance ``c_hold`` stays as it is.
  Stage 2 keeps hs4's terms; when contact is lost before the lift the stage falls back to 2.
Every other stage, gate and constant is hs4's.
"""

from __future__ import annotations

from .judge import PickPlaceJudge
from .reward import _unit
from .reward_hs1 import LIFT_H_M, HS1State, soft
from .reward_hs2 import HOLD_CMD_SCALE, SLIP_SCALE_MS
from .reward_hs4 import ContactSlopePotential

HS5_VERSION = "hs5"


class ContactGraspPotential(ContactSlopePotential):
    """hs5: hs4 with stage 3 from both-jaw contact and a still-gripper progress term there."""

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        grip_still = soft(abs(float(s.action[-1])), HOLD_CMD_SCALE)
        if stage == 2 and s.both_jaws:
            # I: contact before the lift; straight_lift is 1 until the lift latches its start xy.
            return 3, {
                "lift": _unit(s.cube_bottom / LIFT_H_M), "straight_lift": 1.0,
                "no_slip": soft(s.slip_speed, SLIP_SCALE_MS), "grip_still": grip_still,
            }
        if stage == 3:
            progress = {**progress, "grip_still": grip_still}
        return stage, progress
