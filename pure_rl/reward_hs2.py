"""Reward hs2 (stable grasp): hs1 plus three grasp terms, from the hs1 1.7M diagnosis.

hs1 at 1.7M (docs/NEXT_RUN.md, hs2): from the ready pose the policy reached stage 2 (cube between the
jaws) in ~40 steps and stayed there for the rest of the episode with the jaws 40-48 mm apart, never
touching the 25 mm cube, at 0.36 per step. Forcing the gripper shut gave an enclosed grasp within 2
steps, but closing on kept squeezing the cube out of the jaws within 2-4 more (back to stage 0).
Every stage-3 segment in training-mode rollouts ended the same way: lifting while still closing,
the jaw gap shrank 18 -> 11 mm and the cube slid out before 40 mm (max 36 mm). With the gripper
command held at 0 after both jaws touched, the same shallow grasps lifted the cube to 130 mm.

hs2 changes, all inside the reward (hand-set constants are allowed, course TA 2026-12-04):
  A. Stages 3-5: progress term ``no_slip`` = 1 - tanh(|v_cube - v_gripperframe| / SLIP_SCALE_MS), and
     the hold bonus ``c_hold`` pays for a still gripper command (1 - tanh(|a_grip| / HOLD_CMD_SCALE))
     instead of hs1's "any closing command is fine", which paid for squeezing.
  B. Stage 2: progress term ``depth``, how far the cube centre lies inside the jaw wedge from the
     tip line toward the hinge, up to DEPTH_M.
  C. Stage 2: ``closing`` (gripper angle, 0.75 already at 0.3 rad with no contact) is replaced by
     ``jaw_contact`` = 1 - tanh(e_pair / CONTACT_SCALE_M): it only pays as the jaws reach the cube.
  D. Stage 3: hs1's ``vertical_first`` scored the instantaneous cube xy speed (scale 0.02 m/s), but
     the week6 per-joint rate limit swings the gripper's step-end velocity by 0.05-0.12 m/s in xy
     even on a straight lift (mean xy speed over the step 0.005-0.025 m/s), so the term was ~0
     for every lift. hs2 scores the xy drift of the cube from where the lift began instead:
     1 - tanh(|xy - xy_at_lift| / LIFT_DRIFT_M). xy_at_lift is latched at the PDF lift and rides in
     the privileged observation's "cube at lift" slot, so the reward stays a function of it.
Every other stage, gate and constant is hs1's.
"""

from __future__ import annotations

import numpy as np

from .judge import PickPlaceJudge
from .reward import _unit
from .reward_hs1 import GRASP_FRAC, HandSetPotential, HS1State, soft

HS2_VERSION = "hs2"

# ---- Hand-set constants (hs2 additions) ------------------------------------------------------
# A: a cube that moves with the gripper has ~0 relative speed; squeezed-out cubes in the hs1
# diagnosis slid at 0.1-0.46 m/s. A full week11 z step is 5 mm / 50 ms = 0.1 m/s.
SLIP_SCALE_MS = 0.05
# A: gripper command after contact. Diagnosis: 0 held the cube to 130 mm; -0.05 lost it after
# 14-21 steps, -0.1 after 8-12, -0.2 after 6-7.
HOLD_CMD_SCALE = 0.05
# B: cube centre depth inside the wedge from the tip line. Measured: 1-4 mm with the fingers down;
# the week11 TCP floor (EEF_LOW z = 8 mm in base_link = 12.8 mm above the board) keeps the fixed tip
# above the cube centre height, so a top-down grasp cannot go much deeper.
DEPTH_M = 0.004
# D: cube xy drift from the lift start (straight lift first, then carry at height).
LIFT_DRIFT_M = 0.010
# C: e_pair at which the contact term halves its slope; 0 when both jaws touch opposite faces.
CONTACT_SCALE_M = 0.005


def wedge_depth(pivot: np.ndarray, gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> float:
    """Cube centre distance inside the jaw wedge from the tip line (midpoint of the two jaw sites)
    toward the moving-jaw hinge; negative beyond the tips."""
    tip_mid = 0.5 * (np.asarray(gripperframe, dtype=float) + np.asarray(fingertip, dtype=float))
    axis = np.asarray(pivot, dtype=float) - tip_mid
    length = float(np.linalg.norm(axis))
    if length <= np.finfo(float).eps:
        return 0.0
    return float((np.asarray(cube, dtype=float) - tip_mid) @ (axis / length))


class StableGraspPotential(HandSetPotential):
    """hs2: hs1 with the grasp terms above. hs1's latches plus the cube xy at the PDF lift."""

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        super().__init__(board_top, grip_upper, grip_lower)
        self.xy_at_lift: np.ndarray | None = None

    def references(self) -> tuple[float, float, float, float, np.ndarray]:
        """hs1's slots, and the lift-start cube xy (base frame x, y; 0 when not lifted) in the
        "cube in the gripperframe at lift" slot, which hs1 leaves at zero."""
        d0, h_peak, grip_at_grasp, grip_at_place, _ = super().references()
        at_lift = np.zeros(3) if self.xy_at_lift is None else np.r_[self.xy_at_lift, 0.0]
        return d0, h_peak, grip_at_grasp, grip_at_place, at_lift

    @staticmethod
    def _keep_hold(s: HS1State) -> float:
        # A: a still gripper command once the cube is held; hs1 paid any closing command.
        return soft(abs(float(s.action[-1])), HOLD_CMD_SCALE)

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        stage, progress = super()._stage_progress(judge, s)
        if not judge.lifted:
            self.xy_at_lift = None
        elif self.xy_at_lift is None:
            self.xy_at_lift = np.asarray(s.cube[:2], dtype=float).copy()
        if stage == 3:
            drift = 0.0 if self.xy_at_lift is None else float(np.linalg.norm(s.cube[:2] - self.xy_at_lift))
            progress = {"lift": progress["lift"], "straight_lift": soft(drift, LIFT_DRIFT_M)}
        if stage == 2:
            depth = 0.0 if s.jaw_pivot is None else wedge_depth(s.jaw_pivot, s.tcp, s.fingertip, s.cube)
            progress = {
                "jaw_contact": soft(s.pair_distance, CONTACT_SCALE_M),
                "depth": _unit(depth / DEPTH_M),
                "enclosed_hold": _unit(s.enclosed_fraction / GRASP_FRAC),
            }
        elif stage in self.grasp_stages:
            progress = {**progress, "no_slip": soft(s.slip_speed, SLIP_SCALE_MS)}
        return stage, progress
