"""Staged rewards for the v18 approach, v19 lift, v20 enclosed-grasp, v21 same-sample, v21-fit and v21-fit-align experiments."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import (  # noqa: F401  (geometry re-exported for callers and tests)
    CUBE_HALF, TARGET_XY, _point_segment_distance, cube_between_jaws, jaw_wedge, pair_distance, side_face_distances,
)
from .vision import N_VISIBILITY_RAYS

REWARD_VERSION = "v21"  # Fallback when a config names no reward version
REWARD_VERSIONS = ("v18", "v19", "v20", "v20-fit", REWARD_VERSION, "v21-fit", "v21-fit-align", "hs1", "hs2", "hs3", "hs4", "hs5", "hs6", "hs7", "hs8", "hs9", "hs10", "hs11", "hs12", "hs13", "hs14", "pbt1", "pbt2", "pbt3", "pbt4", "pbt5", "pbt6a", "pbt6b", "pbt7", "pbt7b", "pbt8", "pbt9", "pbt10", "pbt11")  # hs1..hs14: reward_hs1.py .. reward_hs14.py; pbt1-pbt4: reward_pbt1.py .. reward_pbt4.py
SAME_SAMPLE_VERSIONS = ("v21", "v21-fit", "v21-fit-align")  # Pre-lift hold counted per physics sample
SUCCESS_BONUS = 100.0  # week11 config.yaml task.reward_common.success_bonus
FAILURE_PENALTY = 100.0  # week11 config.yaml task.reward_common.failure_penalty
N_STAGES = 4  # approach, close, carry, release


def configured_reward_version(config: dict) -> str:
    version = config.get("reward_version", REWARD_VERSION)
    if version not in REWARD_VERSIONS:
        raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}; got {version!r}")
    return version


@dataclass(frozen=True)
class Potential:
    """Stage level of one state: (stage + mean of the stage's own terms) / N_STAGES, in [0, 1).

    Each stage has its own formula. Every term is in [0, 1) while its stage lasts, so any state of a
    later stage scores above every state of an earlier one (robosuite staged rewards, ManiSkill
    PickCube dense reward). The level is the per-step reward."""

    stage: int
    terms: dict[str, float]
    # v21 interpolates between two stage levels; the stage label is then the band the level lies in.
    level: float | None = None

    @property
    def value(self) -> float:
        if self.level is not None:
            return self.level
        inner = sum(self.terms.values()) / len(self.terms) if self.terms else 0.0
        return (self.stage + inner) / N_STAGES


def _unit(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def closeness(distance: float, reference: float) -> float:
    """reference / (reference + distance): 1 at the goal, 1/2 at the reference distance, > 0 and
    still increasing toward the goal everywhere. The scale is the episode's own reference distance,
    so there is no hand-set length; unlike 1 - d / reference it needs no clipping at 0."""
    distance = max(float(distance), 0.0)
    reference = max(float(reference), np.finfo(float).eps)
    return reference / (reference + distance)


def _cos_to_side_normal(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """|cos| of the angle between the jaw closing axis and the nearest cube side-face normal (cube
    local x / y). A vertical axis gives 0 whatever the yaw."""
    axis = np.asarray(closing_axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), np.finfo(float).eps)
    rot = np.asarray(cube_rot, dtype=float).reshape(3, 3)
    return max(abs(float(axis @ rot[:, 0])), abs(float(axis @ rot[:, 1])))


def side_normal_cos2(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """cos^2(theta) = (1 + cos 2 theta) / 2 of the same angle as ``antipodal_alignment``: 1 on a face
    normal, 1/2 on a horizontal cube diagonal, 0 only for a vertical axis. Unlike the clipped
    cos 2 theta it never goes flat at 0 for a tilted axis, so it can multiply the stage-0 score."""
    cos_theta = _cos_to_side_normal(closing_axis, cube_rot)
    return _unit(cos_theta * cos_theta)


def antipodal_alignment(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """1 when the jaw closing axis is normal to a pair of opposite cube side faces (parallel-jaw
    antipodal grasp, Nguyen 1988); 0 on a cube diagonal (45 deg, the farthest a horizontal axis can be
    from a face normal under the cube's 90 deg symmetry) and for a vertical axis.

    cos(2 theta) = 2 cos^2(theta) - 1 of the angle theta to the nearest side-face normal, so the whole
    0..1 range is used by horizontal axes. Side faces are the cube's local x / y."""
    cos_theta = _cos_to_side_normal(closing_axis, cube_rot)
    return _unit(2.0 * cos_theta * cos_theta - 1.0)


class PickPlacePotential:
    """Four stages, each with its own score. The stage comes from the current state and
    the judge's PDF latches, never from a stage reached earlier, so leaving a stage's condition drops
    the level at once (a stage cannot be banked and then abandoned).

    1 approach  until the cube centre is between the jaws:  closeness(e_pair, its value at the ready pose),
                                                             multiplied by opening only in v18
    2 close     until both jaws hold the cube:              closing fraction of the MJCF gripper range,
                                                             antipodal alignment of the jaws to the cube faces
    v21: as v20, but the hold fraction counts only samples with contact and enclosure together
    v21-fit: v21 with the stage-0 approach multiplied by fit = min(jaw-tip gap / cube width, 1)
    v21-fit-align: v21-fit with stage 0 also multiplied by cos^2 of the closing-axis angle to the
                   nearest cube side-face normal (the stage-1 antipodal angle, not clipped)
    v20: before the formal lift, both jaws count only with the cube between them; a partial-step
         hold interpolates from the stage-1 level to the stage-2 level by the both-jaw substep fraction
    3 carry     while both jaws hold it or it is lifted:    airborne grasp fraction before lift in v19
                                                             and 0 in v18; once lifted, 1 and closeness to
                                                             the placed pose. Touching the floor
                                                             outside the target cancels the lift (judge), so
                                                             the score resets and the reference is re-taken
                                                             at the next lift
    4 release   once the lifted cube rests inside the target: opening from the placing angle,
                                                             visible top-view points / 5, hold / 40
    Success (PDF 2 s hold) ends the episode with +100."""

    grasp_stages = (2,)  # Stages whose saved states must still hold the cube (env Go-Explore check)

    def __init__(
        self, d0: float, board_top: float, grip_upper: float, grip_lower: float, *, reward_version: str = REWARD_VERSION
    ) -> None:
        self.d0 = d0
        self.reward_version = reward_version
        self.place_pose = np.r_[TARGET_XY, board_top + CUBE_HALF]  # Upright cube on the MJCF board
        self.grip_upper = grip_upper
        self.grip_lower = grip_lower
        self.d_lift: float | None = None
        # Gripper angle when the lifted cube first rests inside the target; stage 4 opens from it.
        self.grip_at_place: float | None = None

    def references(self) -> tuple[float, float, float, float, np.ndarray]:
        """Latched values the level depends on, so the privileged observation makes it Markov.
        The grasp-angle and lift-frame slots of v13 are kept (zero) to keep the 85D layout."""
        return (
            self.d0,
            0.0 if self.d_lift is None else self.d_lift,
            0.0,
            0.0 if self.grip_at_place is None else self.grip_at_place,
            np.zeros(3),
        )

    def _without_contact(self, between_jaws, grip, closing_axis, cube_rot, span, pair_distance, jaw_gap) -> Potential:
        """v21 L_before: the stage-1 close score with the cube between the jaws, else the stage-0 score."""
        if between_jaws:
            return Potential(1, self._close_terms(grip, closing_axis, cube_rot, span))
        return self._approach(pair_distance, jaw_gap, closing_axis, cube_rot)

    def _approach(self, pair_distance, jaw_gap: float, closing_axis: np.ndarray, cube_rot: np.ndarray) -> Potential:
        """Stage 0 for v19, v20, v21 (approach), v21-fit (approach x fit) and v21-fit-align
        (approach x fit x cos^2 of the closing-axis angle to the nearest side-face normal)."""
        approach = closeness(pair_distance(), self.d0)
        if self.reward_version == "v21-fit-align":
            # v21-fit (seeds 20060 1M, 20048 450k) hovered ~50 mm above the board with the closing
            # axis tilted (|z| 0.47-0.62 near the cube; ready pose 0.54): with the jaws open the moving
            # tip hung 21-25 mm below the fixed one, so a straight descent hit the board with the
            # moving jaw (14/20 forced descents for 20048) before the cube got between the jaws. The
            # stage-1 align (clipped cos 2 theta) was 0 at the median near-cube state and pays only
            # after the cube is between the jaws; cos^2 of the same angle gives stage 0 a slope toward
            # a horizontal axis facing a side face. No new constant: MJCF gripperframe axis, cube pose.
            fit = _unit(jaw_gap / (2.0 * CUBE_HALF))
            aligned = side_normal_cos2(closing_axis, cube_rot)
            return Potential(0, {"aligned_fit_approach": approach * fit * aligned})
        if self.reward_version == "v21-fit":
            # v21 3M (seed 20060) pressed the cube with the gripper at the closed limit in every step
            # (2.05M checkpoint: 648/648 both-jaw steps at -0.175 rad, tip gap 5.6 mm < 25 mm cube):
            # the v16 approach pays the same near a face whether or not the cube can enter. fit is the
            # gap between the jaw-tip sites (MJCF gripperframe, moving_fingertip) over the PDF cube
            # width; it saturates once the cube fits, so opening wider than that earns nothing (v18).
            fit = _unit(jaw_gap / (2.0 * CUBE_HALF))
            return Potential(0, {"fit_approach": approach * fit})
        return Potential(0, {"approach": approach})

    def _close_terms(self, grip: float, closing_axis: np.ndarray, cube_rot: np.ndarray, span: float) -> dict[str, float]:
        """Stage-1 terms: closing fraction of the MJCF gripper range and antipodal alignment."""
        # Strictly below 1: the fully closed limit is never reached with a cube between the jaws.
        closing = _unit((self.grip_upper - grip) / span)
        return {
            "closing": min(closing, 1.0 - np.finfo(float).eps),
            "align": antipodal_alignment(closing_axis, cube_rot),
        }

    def observe(
        self,
        judge: PickPlaceJudge,
        *,
        both_jaws: bool,
        between_jaws: bool,
        cube: np.ndarray,
        pair_distance: Callable[[], float],
        closing_axis: np.ndarray,
        cube_rot: np.ndarray,
        grip: float,
        n_visible: int,
        airborne_grasp_fraction: float = 0.0,
        both_jaw_fraction: float = 0.0,
        enclosed_fraction: float = 0.0,
        jaw_gap: float = float("inf"),
    ) -> Potential:
        if not judge.lifted:
            self.d_lift = None
        if not (judge.lifted and judge.resting_inside):
            self.grip_at_place = None

        if judge.lifted and judge.resting_inside:
            if self.grip_at_place is None:
                self.grip_at_place = grip
            place = self.grip_at_place
            opening = (grip - place) / max(self.grip_upper - place, np.finfo(float).eps)
            return Potential(3, {
                "opening": _unit(opening),
                "visibility": _unit(n_visible / N_VISIBILITY_RAYS),
                "hold": judge.hold_fraction,
            })
        v20 = self.reward_version in ("v20", "v20-fit")
        span = max(self.grip_upper - self.grip_lower, np.finfo(float).eps)
        if v20 and not judge.lifted and both_jaws:
            # v20: before the formal lift, a both-jaw contact counts only with the cube between the
            # jaws. v16ph (1M, seed 20060, DEV 100-114) reached its "grasps" with the gripper at the
            # closed limit and the cube outside the jaws in all 140 both-jaw steps: closed jaws pressed
            # on a face, which can never lift. Such contacts now score as the stage below.
            if between_jaws:
                before = self._close_terms(grip, closing_axis, cube_rot, span)
                inner = sum(before.values()) / len(before)
                hold = _unit(both_jaw_fraction)
                if hold >= 1.0:
                    # Both jaws on the cube for all FRAME_SKIP substeps: the stage-2 grasp level.
                    return Potential(2, {"lifted": 0.0, "closeness": 0.0})
                # L = L_before + f (L_grasp - L_before), L_grasp = 2 / N_STAGES (docs/NEXT_RUN.md).
                return Potential(1, {"grasp_hold": inner + hold * (1.0 - inner)})
            both_jaws = False
        if self.reward_version in SAME_SAMPLE_VERSIONS and not judge.lifted and both_jaws:
            # v21: f counts only physics samples with both jaws on the cube AND the cube inside the jaw
            # wedge in that same sample. v20 counted contacts per substep but tested the wedge once,
            # after the control step, so a contact and an enclosure at different moments could pass.
            hold = _unit(enclosed_fraction)
            if hold >= 1.0:
                return Potential(2, {"lifted": 0.0, "closeness": 0.0})
            if hold > 0.0:
                # L = L_before + f (L_grasp - L_before); L_before is the level without the contact.
                before = self._without_contact(between_jaws, grip, closing_axis, cube_rot, span, pair_distance, jaw_gap).value
                level = before + hold * (2.0 / N_STAGES - before)
                return Potential(min(int(level * N_STAGES), 1), {"grasp_hold": hold}, level=level)
            both_jaws = False
        if both_jaws or judge.lifted:
            if not judge.lifted:
                lift_progress = airborne_grasp_fraction if self.reward_version == "v19" else 0.0
                return Potential(2, {"lifted": lift_progress, "closeness": 0.0})
            d_place = float(np.linalg.norm(cube - self.place_pose))
            if self.d_lift is None:
                self.d_lift = d_place
            return Potential(2, {"lifted": 1.0, "closeness": closeness(d_place, self.d_lift)})
        if between_jaws:
            return Potential(1, self._close_terms(grip, closing_axis, cube_rot, span))
        # Evaluate the expensive jaw geometry only in stage 0. v19 retains the v16 approach so
        # the lift signal can be compared separately from v18's opening multiplier.
        if self.reward_version in ("v19", "v20") + SAME_SAMPLE_VERSIONS:
            return self._approach(pair_distance, jaw_gap, closing_axis, cube_rot)
        approach = closeness(pair_distance(), self.d0)
        if self.reward_version == "v20-fit":
            # Jaw-tip gap against the cube width (PDF 25 mm): full once the cube fits between the tips,
            # so opening wider earns nothing. v18 paid the open fraction of the whole range; its pilot
            # opened to the 1.75 rad limit, swung the moving jaw away and never reached stage 1.
            fit = _unit(jaw_gap / (2.0 * CUBE_HALF))
            return Potential(0, {"fit_approach": approach * fit})
        opening = _unit((grip - self.grip_lower) / span)
        return Potential(0, {"open_approach": approach * opening})


class ReleaseDisplacementMonitor:
    """Metric only (not rewarded in v14): cube xy motion once a lifted cube has rested inside the
    target, on steps where the two jaws do not hold it. Also latches ``has_placed`` for the
    privileged observation."""

    def __init__(self, cube: np.ndarray) -> None:
        self.prev_xy = cube[:2].copy()
        self.has_placed = False
        self.release_displacement_m: float | None = None

    def observe(self, judge: PickPlaceJudge, *, cube: np.ndarray, both_jaws: bool) -> None:
        self.has_placed |= judge.lifted and judge.resting_inside
        if self.has_placed and not both_jaws:
            displacement_m = float(np.linalg.norm(cube[:2] - self.prev_xy))
            self.release_displacement_m = (self.release_displacement_m or 0.0) + displacement_m
        self.prev_xy[:] = cube[:2]


def compute_step_reward(
    level: float,
    *,
    success: bool,
    failed: bool,
    floor_touched: bool = False,
) -> tuple[float, dict[str, float]]:
    """Reward v14: the stage level of the new state (in [0, 1)) on every step, + 100 on success,
    - 100 on an obstacle collision or leaving the workspace (week11 reward_common).

    Every step reward is >= 0. Episodes also end on floor contact, so a negative step reward would
    make ending the episode early attractive; with non-negative rewards ending it only loses the
    stream it would have earned, more the further the task had progressed. Success ends the episode,
    so +100 must beat staying just below success: the best stream left is below
    sum gamma^t * 1 = 1 / (1 - gamma) = 100 (week11 gamma 0.99), so the week11 bonus is enough.
    An episode that touched the floor cannot be a valid success and earns no bonus."""
    terms = {
        "stage_level": float(level),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
    }
    return sum(terms.values()), terms
