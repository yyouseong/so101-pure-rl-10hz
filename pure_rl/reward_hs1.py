"""Reward hs1 (hand-set shaping): a staged reward built from hand-chosen constants.

Reward constants are allowed (course TA answer 2026-12-04; user decision
2026-12-04): constants chosen while designing a reward are normal RL practice. hs1 started as a
constraint exception and is now a regular reward version. The constants below are our own choices
and live in this reward function only. Everything else keeps the course values: the PDF success
judge, termination, the +-100 outcome terms, the week11 action interface and its hard limits, the
ready pose, and the observations. No action is scripted or precomputed; every behaviour below is
induced through the reward alone, and no constant limits what the policy may command.

Structure: 7 stages, level = (stage + inner) / 7 with inner in [0, 1), so every state of a later stage
scores above every state of an earlier one and every step reward is >= 0 (floor contact ends the
episode, so a negative step reward would make ending it attractive). Inside a stage
    inner = PROGRESS_SHARE * progress + (1 - PROGRESS_SHARE) * compliance
where compliance (good-behaviour bonus: workspace box, floor and monitor clearance, a still cube
before the grasp, holding the cube while it is high, smooth actions) can never outweigh moving on to
the next stage. Constants were checked against the scene before use (docs/NEXT_RUN.md, hs1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF, TARGET_XY, cube_between_jaws  # noqa: F401
from .reward import Potential, _unit
from .vision import N_VISIBILITY_RAYS

HS1_VERSION = "hs1"
N_STAGES_HS1 = 7  # approach/align, descend, close, lift, carry, lower, release/retreat
STAGE_NAMES = ("approach", "descend", "close", "lift", "carry", "lower", "release")
GRASP_STAGES = (3, 4, 5)  # Stages that hold the cube (Go-Explore re-checks the grasp before saving)

# ---- Hand-set constants (hs1 only). Heights are above the board top. -------------------------
PROGRESS_SHARE = 0.75          # inner score share of task progress; the rest is compliance
# Approach and alignment (stage 0 -> 1)
HOVER_H_M = 0.040              # jaw-midpoint height to align at, 15 mm above the 25 mm cube top
REACH_SCALE_M = 0.100          # 1 - tanh(d / scale) to the hover point (ready pose is ~0.13 m away)
XY_ALIGN_TOL_M = 0.010         # jaw midpoint within this of the cube centre (xy) to start the descent
XY_FINE_SCALE_M = 0.010        # stage 0: 1 - tanh(xy error / scale), keeps a slope inside the reach term's 100 mm
XY_HOLD_TOL_M = 0.015          # once descending, stay in the descent up to this xy error (hysteresis)
ANGLE_HOLD_MARGIN_DEG = 5.0    # once descending, tilt and yaw tolerances widen by this (hysteresis)
TILT_MAX_DEG = 20.0            # fingers within this of straight down (measured: spawn range <= 15 deg at 40 mm)
YAW_TOL_DEG = 15.0             # closing axis within this of the nearest cube side-face normal
ANGLE_SCALE_DEG = 20.0         # slope beyond an angle tolerance
GAP_ENTRY_M = (0.030, 0.070)   # jaw-tip gap allowed for the descent (cube 25 mm)
GAP_BAND_M = (0.035, 0.060)    # gap scored as best while approaching (anti over-opening)
GAP_SCALE_M = 0.015
# Grasp and lift (stages 2-3)
GRASP_FRAC = 0.8               # share of the 25 physics samples with a same-sample enclosed grasp
LIFT_H_M = 0.050               # lift the cube bottom to 50 mm
# Carry and place (stages 4-5)
CARRY_ENTRY_M = 0.040          # cube bottom height that starts the carry stage
CARRY_BAND_M = (0.035, 0.065)  # cube bottom height kept while carrying (monitor >= 35 mm over the target)
CARRY_SCALE_M = 0.100          # 1 - tanh(d / scale) for the cube-to-target xy distance
LIFT_XY_SPEED_MS = 0.02        # lift stage: cube xy speed scale (lift straight up before moving)
HEIGHT_SCALE_M = 0.010
PLACE_XY_TOL_M = 0.010         # cube centre within this of the target centre (xy) to lower it
RELEASE_H_M = 0.003            # opening the gripper is fine once the cube bottom is this low
DROP_H_M = 0.010               # opening above this is a drop (no hold bonus)
RETREAT_H_M = 0.060            # gripperframe height to retreat to after the release
# Compliance (motion-range limits, rewarded, never enforced)
TCP_BOX_M = np.array([[0.20, 0.40], [-0.10, 0.10], [0.0, 0.120]])  # gripperframe x, y (base), height (ready 114 mm)
BOX_SCALE_M = 0.020
FLOOR_CLEAR_M = 0.003          # lowest jaw site above the board
FLOOR_SCALE_M = 0.003
MONITOR_CLEAR_MM = 30.0        # measured >= 32 mm at 80 mm over the target with the fingers down
MONITOR_SCALE_MM = 10.0
CUBE_PUSH_V_MS = 0.05          # an ungrasped cube faster than this is being pushed
PUSH_SCALE_MS = 0.05
SMOOTH_SCALE = 0.5             # RMS action change per dimension


def soft(error: float, scale: float) -> float:
    """1 at zero error, 1 - tanh(error / scale) beyond (ManiSkill-style dense shaping)."""
    return float(1.0 - np.tanh(max(float(error), 0.0) / scale))


def band(value: float, low: float, high: float, scale: float) -> float:
    """1 inside [low, high], soft beyond."""
    return soft(max(low - value, value - high, 0.0), scale)


def tolerance(value: float, tol: float, scale: float) -> float:
    """1 up to tol, soft beyond."""
    return soft(value - tol, scale)


def finger_tilt_deg(finger_axis: np.ndarray) -> float:
    """Angle of the fingers (gripperframe site x axis) from straight down."""
    axis = np.asarray(finger_axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), np.finfo(float).eps)
    return float(np.degrees(np.arccos(np.clip(-axis[2], -1.0, 1.0))))


def side_normal_angle_deg(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """Angle between the jaw closing axis and the nearest cube side-face normal (0..90 deg)."""
    axis = np.asarray(closing_axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), np.finfo(float).eps)
    rot = np.asarray(cube_rot, dtype=float).reshape(3, 3)
    cos_theta = max(abs(float(axis @ rot[:, 0])), abs(float(axis @ rot[:, 1])))
    return float(np.degrees(np.arccos(np.clip(cos_theta, 0.0, 1.0))))


@dataclass(frozen=True)
class HS1State:
    """Everything hs1 reads in one step (simulator state of the step end, the action and its
    predecessor). All of it is in the privileged observation or the action, so the reward stays a
    function of (observation, action)."""

    board_top: float
    tcp: np.ndarray               # gripperframe site position
    fingertip: np.ndarray         # moving_fingertip site position
    finger_axis: np.ndarray       # gripperframe site x axis
    closing_axis: np.ndarray      # gripperframe site z axis
    cube: np.ndarray
    cube_rot: np.ndarray
    cube_speed: float
    cube_xy_speed: float
    cube_bottom: float            # cube bottom above the board
    grip: float
    jaw_gap: float
    between_jaws: bool
    both_jaws: bool
    enclosed_fraction: float
    robot_cube: bool
    n_visible: int
    monitor_clear_mm: float
    action: np.ndarray
    prev_action: np.ndarray
    # Read by hs2 only (reward_hs2.py); hs1 ignores them.
    jaw_pivot: np.ndarray | None = None   # moving-jaw hinge (MJCF body origin)
    pair_distance: float = float("inf")   # e_pair: farther jaw's distance to opposite cube side faces
    slip_speed: float = 0.0               # |cube velocity - gripperframe velocity|


class HandSetPotential:
    """hs1 stage level. Same interface as reward.PickPlacePotential where env.py needs it."""

    grasp_stages = GRASP_STAGES

    def __init__(self, board_top: float, grip_upper: float, grip_lower: float) -> None:
        self.board_top = board_top
        self.grip_upper = grip_upper
        self.grip_lower = grip_lower
        self.grip_at_place: float | None = None
        # Highest cube bottom reached while grasped during the current PDF lift; 0 once the lift
        # latch drops (dropped, or put down outside the target). Gates carry and lowering.
        self.h_peak = 0.0
        # Descent latch: set when every alignment gate passes at its entry tolerance; while set, the
        # wider hold tolerances apply, so a 1 mm wobble at the gate does not flip stage 1 <-> 0.
        self.descending = False

    def references(self) -> tuple[float, float, float, float, np.ndarray]:
        """Same 85D slots as PickPlacePotential. hs1 puts the descent latch in the d0 slot and the lift
        peak in the d_lift slot (hence observation.HS1_TEACHER_ENV_VERSION) and latches the grip at
        placement."""
        return (float(self.descending), self.h_peak, 0.0, 0.0 if self.grip_at_place is None else self.grip_at_place, np.zeros(3))

    # -- compliance terms --------------------------------------------------------------------
    @staticmethod
    def _box(s: HS1State) -> float:
        p = np.array([s.tcp[0], s.tcp[1], s.tcp[2] - s.board_top])
        outside = np.maximum(TCP_BOX_M[:, 0] - p, 0.0) + np.maximum(p - TCP_BOX_M[:, 1], 0.0)
        return soft(float(np.linalg.norm(outside)), BOX_SCALE_M)

    @staticmethod
    def _floor(s: HS1State) -> float:
        lowest = min(s.tcp[2], s.fingertip[2]) - s.board_top
        return soft(FLOOR_CLEAR_M - lowest, FLOOR_SCALE_M)

    @staticmethod
    def _monitor(s: HS1State) -> float:
        return soft(MONITOR_CLEAR_MM - s.monitor_clear_mm, MONITOR_SCALE_MM)

    @staticmethod
    def _still(s: HS1State) -> float:
        return soft(s.cube_speed - CUBE_PUSH_V_MS, PUSH_SCALE_MS)

    @staticmethod
    def _smooth(s: HS1State) -> float:
        change = np.asarray(s.action, dtype=float) - np.asarray(s.prev_action, dtype=float)
        return soft(float(np.sqrt(np.mean(change * change))), SMOOTH_SCALE)

    @staticmethod
    def _keep_hold(s: HS1State) -> float:
        # Gripper action > 0 opens (MJCF gripper upper limit is open). High up it would drop the cube.
        if s.cube_bottom <= DROP_H_M:
            return 1.0
        return 1.0 - _unit(float(s.action[-1]))

    def _compliance(self, stage: int, s: HS1State) -> dict[str, float]:
        if stage <= 1:
            return {"c_box": self._box(s), "c_floor": self._floor(s), "c_monitor": self._monitor(s),
                    "c_still": self._still(s), "c_smooth": self._smooth(s)}
        if stage == 2:
            return {"c_floor": self._floor(s), "c_monitor": self._monitor(s), "c_smooth": self._smooth(s)}
        if stage <= 5:
            return {"c_box": self._box(s), "c_monitor": self._monitor(s), "c_hold": self._keep_hold(s),
                    "c_smooth": self._smooth(s)}
        return {"c_box": self._box(s), "c_monitor": self._monitor(s)}

    def _potential(self, stage: int, progress: dict[str, float], s: HS1State) -> Potential:
        compliance = self._compliance(stage, s)
        p = sum(progress.values()) / len(progress)
        c = sum(compliance.values()) / len(compliance)
        inner = min(PROGRESS_SHARE * p + (1.0 - PROGRESS_SHARE) * c, 1.0 - 1e-9)
        return Potential(stage, {**progress, **compliance}, level=(stage + inner) / N_STAGES_HS1)

    # -- stages ------------------------------------------------------------------------------
    def observe(self, judge: PickPlaceJudge, s: HS1State) -> Potential:
        stage, progress = self._stage_progress(judge, s)
        return self._potential(stage, progress, s)

    def _stage_progress(self, judge: PickPlaceJudge, s: HS1State) -> tuple[int, dict[str, float]]:
        """The stage and its progress terms; updates the latches. hs2 adjusts the terms."""
        if not (judge.lifted and judge.resting_inside):
            self.grip_at_place = None
        jaw_mid = 0.5 * (np.asarray(s.tcp) + np.asarray(s.fingertip))
        mid_h = float(jaw_mid[2] - s.board_top)
        xy_err = float(np.linalg.norm(jaw_mid[:2] - s.cube[:2]))
        target_err = float(np.linalg.norm(s.cube[:2] - TARGET_XY))
        grasped = s.enclosed_fraction >= GRASP_FRAC or (judge.lifted and s.both_jaws)
        if not judge.lifted:
            self.h_peak = 0.0
        elif grasped:
            self.h_peak = max(self.h_peak, float(s.cube_bottom))
        carried_high = self.h_peak >= CARRY_ENTRY_M
        if grasped or judge.lifted:
            self.descending = False

        if judge.lifted and judge.resting_inside:
            if self.grip_at_place is None:
                self.grip_at_place = s.grip
            place = self.grip_at_place
            opening = _unit((s.grip - place) / max(self.grip_upper - place, np.finfo(float).eps))
            retreat = 0.0 if s.robot_cube else _unit((s.tcp[2] - s.board_top) / RETREAT_H_M)
            return 6, {
                "opening": opening, "retreat": retreat,
                "visibility": _unit(s.n_visible / N_VISIBILITY_RAYS), "hold": judge.hold_fraction,
            }
        if grasped:
            # Height first, then the target. Carry and lowering need the lift peak (h_peak) of this
            # lift to have reached CARRY_ENTRY_M, so a cube dragged low to the target cannot skip them.
            if carried_high and judge.lifted and target_err <= PLACE_XY_TOL_M:
                lower = _unit((LIFT_H_M - s.cube_bottom) / (LIFT_H_M - RELEASE_H_M))
                return 5, {"lower": lower, "on_target": soft(target_err, PLACE_XY_TOL_M)}
            if carried_high:
                # Product: moving toward the target pays only while the cube stays in the carry band.
                height_ok = band(s.cube_bottom, *CARRY_BAND_M, HEIGHT_SCALE_M)
                return 4, {"carry": height_ok * soft(target_err, CARRY_SCALE_M)}
            return 3, {
                "lift": _unit(s.cube_bottom / LIFT_H_M),
                "vertical_first": soft(s.cube_xy_speed, LIFT_XY_SPEED_MS),
            }
        if s.between_jaws:
            span = max(self.grip_upper - self.grip_lower, np.finfo(float).eps)
            return 2, {
                "closing": _unit((self.grip_upper - s.grip) / span),
                "enclosed_hold": _unit(s.enclosed_fraction / GRASP_FRAC),
            }
        tilt = finger_tilt_deg(s.finger_axis)
        yaw = side_normal_angle_deg(s.closing_axis, s.cube_rot)
        # Hysteresis: enter the descent at the entry tolerances, stay in it up to the hold tolerances.
        xy_tol, margin = (XY_HOLD_TOL_M, ANGLE_HOLD_MARGIN_DEG) if self.descending else (XY_ALIGN_TOL_M, 0.0)
        aligned = (
            xy_err <= xy_tol and tilt <= TILT_MAX_DEG + margin and yaw <= YAW_TOL_DEG + margin
            and GAP_ENTRY_M[0] <= s.jaw_gap <= GAP_ENTRY_M[1]
        )
        self.descending = aligned
        if aligned:
            descent = _unit((HOVER_H_M - mid_h) / (HOVER_H_M - CUBE_HALF))
            return 1, {"descend": descent, "centred": soft(xy_err, XY_ALIGN_TOL_M)}
        hover = np.array([s.cube[0], s.cube[1], s.board_top + HOVER_H_M])
        return 0, {
            "reach": soft(float(np.linalg.norm(jaw_mid - hover)), REACH_SCALE_M),
            "centre_xy": soft(xy_err, XY_FINE_SCALE_M),
            "tilt": tolerance(tilt, TILT_MAX_DEG, ANGLE_SCALE_DEG),
            "yaw": tolerance(yaw, YAW_TOL_DEG, ANGLE_SCALE_DEG),
            "gap": band(s.jaw_gap, *GAP_BAND_M, GAP_SCALE_M),
        }
