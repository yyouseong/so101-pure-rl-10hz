"""Staged progress reward for contact-judged pick-and-place."""

from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF, TARGET_HALF, TARGET_XY
from .timing import HOLD_STEPS_REQUIRED
from .vision import N_VISIBILITY_RAYS

REWARD_VERSION = "v12"
DISTANCE_WEIGHT = 10.0  # week11 config.yaml reward.distance_weight
SUCCESS_BONUS = 100.0  # week11 config.yaml task.reward_common.success_bonus
FAILURE_PENALTY = 100.0  # week11 config.yaml task.reward_common.failure_penalty

# PDF cube side / target side gives every stage the same sub-unit width.
INNER_WIDTH = CUBE_HALF / TARGET_HALF


@dataclass(frozen=True)
class Potential:
    stage: int
    terms: dict[str, float]

    @property
    def value(self) -> float:
        if not self.terms:
            return float(self.stage)
        return self.stage + INNER_WIDTH * sum(self.terms.values()) / len(self.terms)


def _unit(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _remaining(distance: float, reference: float) -> float:
    return _unit(1.0 - distance / max(reference, np.finfo(float).eps))


def jaw_segment_distance(gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> float:
    """Distance from the cube centre to the segment joining the two jaw sites.

    0 only when the cube centre lies between the fixed-jaw site (gripperframe) and the moving-jaw
    site (moving_fingertip). Beyond either end it is the distance to that end. It grows linearly
    with the offset whatever the gripper opening: the v11 excess |gf-c| + |tip-c| - |gf-tip| grew
    only as offset^2 / (half the jaw gap), so the v11 teacher opened the gripper fully to score.
    """
    gf, tip, c = (np.asarray(v, dtype=float) for v in (gripperframe, fingertip, cube))
    seg = tip - gf
    length_sq = float(seg @ seg)
    t = 0.0 if length_sq <= 0.0 else float(np.clip((c - gf) @ seg / length_sq, 0.0, 1.0))
    return float(np.linalg.norm(gf + t * seg - c))


def antipodal_alignment(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """1 when the jaw closing axis is normal to a pair of opposite cube side faces (parallel-jaw
    antipodal grasp, Nguyen 1988); 0 on a cube diagonal (45 deg, the farthest a horizontal axis can be
    from a face normal under the cube's 90 deg symmetry) and for a vertical axis.

    cos(2 theta) = 2 cos^2(theta) - 1 of the angle theta to the nearest side-face normal, so the whole
    0..1 range is used by horizontal axes. Side faces are the cube's local x / y."""
    axis = np.asarray(closing_axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), np.finfo(float).eps)
    rot = np.asarray(cube_rot, dtype=float).reshape(3, 3)
    cos_theta = max(abs(float(axis @ rot[:, 0])), abs(float(axis @ rot[:, 1])))
    return _unit(2.0 * cos_theta * cos_theta - 1.0)


class PickPlacePotential:
    """Keep the episode's start distance and the most recent valid grasp and lift references."""

    def __init__(self, d0: float, board_top: float, grip_upper: float, grip_lower: float) -> None:
        self.d0 = d0
        self.place_pose = np.r_[TARGET_XY, board_top + CUBE_HALF]  # Upright cube on the MJCF board
        self.grip_upper = grip_upper
        self.grip_lower = grip_lower
        self.d_lift: float | None = None
        self.grip_at_grasp: float | None = None
        # Gripper angle when the lifted cube first rests inside the target; stage 3 opens from it.
        self.grip_at_place: float | None = None
        # Cube centre in the gripperframe at the lift step; stage 2 measures net slip from it.
        self.rel_at_lift: np.ndarray | None = None
        self.had_both_jaws = False

    def references(self) -> tuple[float, float, float, float, np.ndarray]:
        """Latched values Phi depends on, so a privileged observation can make Phi Markov."""
        return (
            self.d0,
            0.0 if self.d_lift is None else self.d_lift,
            0.0 if self.grip_at_grasp is None else self.grip_at_grasp,
            0.0 if self.grip_at_place is None else self.grip_at_place,
            np.zeros(3) if self.rel_at_lift is None else self.rel_at_lift.copy(),
        )

    def observe(
        self,
        judge: PickPlaceJudge,
        *,
        both_jaws: bool,
        cube: np.ndarray,
        jaw_segment_distance: float,
        closing_axis: np.ndarray,
        cube_rot: np.ndarray,
        cube_in_gripperframe: np.ndarray,
        grip: float,
        n_visible: int,
    ) -> Potential:
        if both_jaws and (self.grip_at_grasp is None or (not self.had_both_jaws and not judge.lifted)):
            self.grip_at_grasp = grip
        self.had_both_jaws = both_jaws
        align = antipodal_alignment(closing_axis, cube_rot)
        if not (judge.lifted and judge.resting_inside):
            self.grip_at_place = None
        if not judge.lifted:
            self.d_lift = None
            self.rel_at_lift = None
            if both_jaws:
                # Squeeze: closing from the grasp angle toward the MJCF closed limit (mirror of opening).
                grasp = self.grip_at_grasp
                squeeze = (grasp - grip) / max(grasp - self.grip_lower, np.finfo(float).eps)
                # The grasp keeps its alignment term: a grasp across a cube diagonal or the top face
                # scores lower than one across a face pair, so regrasping it is not a pure loss.
                return Potential(1, {"squeeze": _unit(squeeze), "align": align})
            # Approach: jaw_segment_distance (cube centre between the gripperframe and
            # moving_fingertip sites) relative to its value at reset (d0).
            # Not clipped at 0: beyond the start value the term goes negative, so every position
            # still points toward the cube (stage 0 stays below stage 1, whose floor is 1).
            approach = min(1.0, 1.0 - jaw_segment_distance / max(self.d0, np.finfo(float).eps))
            # Alignment counts once the jaws touch (stage 1): rolling the wrist far from the cube
            # earned up to the full term at once and the v9 teacher chased it instead of the cube.
            return Potential(0, {"approach": approach})

        d_place = float(np.linalg.norm(cube - self.place_pose))
        if self.d_lift is None:
            self.d_lift = d_place
        if self.rel_at_lift is None:
            self.rel_at_lift = np.asarray(cube_in_gripperframe, dtype=float).copy()
        if not judge.resting_inside:
            # Net slip as a potential term: contact jitter cancels, only net motion in the grip counts.
            slip = float(np.linalg.norm(np.asarray(cube_in_gripperframe) - self.rel_at_lift))
            return Potential(2, {"carry": _remaining(d_place, self.d_lift), "grip_hold": _remaining(slip, CUBE_HALF)})
        if self.grip_at_place is None:
            self.grip_at_place = grip
        if not judge.released:
            # Opening from the angle held at placement: squeezing earlier leaves no dead zone here.
            place = self.grip_at_place
            opening = (grip - place) / max(self.grip_upper - place, np.finfo(float).eps)
            return Potential(3, {"opening": _unit(opening)})
        return Potential(4, {
            "visibility": _unit(n_visible / N_VISIBILITY_RAYS),
            "hold": _unit(judge.hold_steps / HOLD_STEPS_REQUIRED),
        })


class GraspOutcomePenalties:
    """Release displacement: cube xy motion, once a lifted cube has rested inside the target,
    on steps where the two jaws do not hold it (opening pushes, retreat bumps). Moving the cube
    while both jaws still hold it is repositioning, not a release disturbance. A cube pushed into
    the target without a lift never starts the charge."""

    def __init__(self, cube: np.ndarray, weight: float = DISTANCE_WEIGHT) -> None:
        self.weight = float(weight)  # default week11 distance_weight; config reward.outcome_penalty_weight for sweeps
        self.prev_xy = cube[:2].copy()
        self.has_placed = False
        self.release_displacement_m: float | None = None

    def observe(self, judge: PickPlaceJudge, *, cube: np.ndarray, both_jaws: bool) -> float:
        self.has_placed |= judge.lifted and judge.resting_inside
        release_displacement = 0.0
        if self.has_placed and not both_jaws:
            displacement_m = float(np.linalg.norm(cube[:2] - self.prev_xy))
            self.release_displacement_m = (self.release_displacement_m or 0.0) + displacement_m
            release_displacement = -self.weight * displacement_m / CUBE_HALF

        self.prev_xy[:] = cube[:2]
        return release_displacement


def compute_step_reward(
    phi_prev: float,
    phi_next: float,
    *,
    success: bool,
    failed: bool,
    floor_touched: bool = False,
    release_displacement: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """k * (Phi' - Phi) plus the week11 success / failure terms.

    Not potential-based shaping. PBRS, k (gamma Phi' - Phi), pays progress back through -k (1 - gamma) Phi
    on every step it is held, so once the critic learns that payback the progress signal is gone
    (the v9 teacher's toward/away Q gap shrank from 0.066 to 0.028 by 300k steps). Here progress is
    paid once when made and charged once when lost; holding it costs nothing. The undiscounted
    episode return is k (Phi_T - Phi_0) plus bonuses, so the learner wants to end high, early.
    Holding any stage earns 0, so success (+100) is preferred over holding; failing costs 100 and
    never pays. Trade-off: a gain followed n steps later by the same loss nets k dPhi (1 - gamma^n) > 0,
    e.g. about +0.5 for a grasp dropped 5 steps later, small next to the kept gain of a lift.

    Evaluation counts any robot-floor contact as a collision, so an episode that touched the floor
    cannot be a valid success; it earns no success bonus but keeps running (exploration). That is
    the only floor cost.
    """
    terms = {
        "progress": DISTANCE_WEIGHT * (phi_next - phi_prev),
        "success": SUCCESS_BONUS if success and not floor_touched else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "release_displacement": release_displacement,
    }
    return sum(terms.values()), terms
