"""Reward hs3 (straddle entry): hs2 with a stage-2 entry the week11 TCP floor allows.

hs1 at 3M (docs/NEXT_RUN.md, hs3): 11 of 30 deterministic episodes from the ready pose hovered in
stage 1 for ~570 steps, aligned (xy 1-4 mm, tilt 2-13 deg, yaw 4-14 deg, gap 47-56 mm), with no IK or
collision rejection, 20-33 mm above the board and a_z ~ +0.05. The critic's Q did not change with
a_z (spread <= 0.1). Forced all the way down, near-vertical fingers stopped at the week11 TCP floor
(gripperframe 12.6 mm above the board) with the cube centre (12.4 mm) still 1.0-1.7 mm outside the
tip line, so the wedge test (``between_jaws``: cube centre inside the hinge-tip-tip triangle) could
not pass. Stage 2 was reachable only by tilting the wrist until the moving tip was 3-5 mm over the
board, where exploration noise ends the episode on floor contact, while stage 1's tilt term pays for
upright fingers. The same floor caps hs2's ``depth`` at 1-4 mm, and the hs1 1.7M probe showed shallow
grasps lift the cube to 130 mm once the gripper stops squeezing.

hs3 changes, inside the reward only:
  E. Stage 2 also starts when the jaws straddle the cube (``cube_straddled``): both jaw sites are
     below the cube top face, and the cube centre projects in the horizontal plane between the two
     sites, within CUBE_HALF of the line joining them. The jaws then close on two opposite side
     faces at any height the floor allows. The wedge test still counts (deeper grasps).
  F. Stage 2's ``enclosed_hold`` (same-sample wedge grasp, unreachable for a straddle grasp) becomes
     ``hold``: 1 while both jaws touch the cube, else the enclosed fraction as in hs2. Lifting a
     straddle grasp starts stage 3 through the PDF lift (both jaws on the cube, cube off the floor).
The Go-Explore archive also accepts a straddle grasp as a stage-3 start (env.py).
Every other stage, gate and constant is hs2's.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF
from .reward import _unit
from .reward_hs1 import GRASP_FRAC, HS1State
from .reward_hs2 import StableGraspPotential

HS3_VERSION = "hs3"


def cube_straddled(gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> bool:
    """Both jaw sites below the cube top face, and the cube centre between them in the horizontal
    plane: its projection on the site-to-site line falls between the sites and lies within
    CUBE_HALF of that line."""
    gf, ft, c = (np.asarray(v, dtype=float) for v in (gripperframe, fingertip, cube))
    top = c[2] + CUBE_HALF
    if max(gf[2], ft[2]) >= top:
        return False
    span = ft[:2] - gf[:2]
    length = float(np.linalg.norm(span))
    if length <= np.finfo(float).eps:
        return False
    u = span / length
    rel = c[:2] - gf[:2]
    along = float(rel @ u)
    across = abs(float(rel[0] * u[1] - rel[1] * u[0]))
    return 0.0 < along < length and across <= CUBE_HALF


class StraddlePotential(StableGraspPotential):
    """hs3: hs2 with the straddle entry to stage 2 and a contact hold term there."""

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        if not s.between_jaws and cube_straddled(s.tcp, s.fingertip, s.cube):
            s = dataclasses.replace(s, between_jaws=True)
        stage, progress = super()._stage_progress(judge, s)
        if stage == 2:
            enclosed = _unit(s.enclosed_fraction / GRASP_FRAC)
            progress = {k: v for k, v in progress.items() if k != "enclosed_hold"}
            progress["hold"] = 1.0 if s.both_jaws else enclosed
        return stage, progress
