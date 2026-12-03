"""Staged rewards for the v18 approach, v19 lift and v20 enclosed-grasp experiments."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF, TARGET_XY
from .vision import N_VISIBILITY_RAYS

REWARD_VERSION = "v20"
REWARD_VERSIONS = ("v18", "v19", REWARD_VERSION, "v20-fit")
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

    @property
    def value(self) -> float:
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


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    length_sq = float(ab @ ab)
    t = 0.0 if length_sq <= 0.0 else float(np.clip((p - a) @ ab / length_sq, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def jaw_wedge(pivot: np.ndarray, gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> tuple[float, bool, float]:
    """The jaw wedge is the triangle of the moving-jaw hinge (MJCF body ``moving_jaw_so101_v1``),
    the fixed-jaw site (``gripperframe``) and the moving-jaw site (``moving_fingertip``).

    Returns (distance from the cube centre to the triangle, whether the centre projects inside it,
    out-of-plane offset). A real grasp holds the cube deep in the jaws, about 18 mm from the line
    between the two tips (scripted physics grasp), so the tip segment of v12-v13 was the wrong goal."""
    a, b, c, p = (np.asarray(v, dtype=float) for v in (pivot, gripperframe, fingertip, cube))
    normal = np.cross(b - a, c - a)
    area2 = float(np.linalg.norm(normal))
    if area2 <= np.finfo(float).eps:
        return min(_point_segment_distance(p, a, b), _point_segment_distance(p, a, c)), False, float("inf")
    normal /= area2
    height = float((p - a) @ normal)
    q = p - height * normal
    v0, v1, v2 = b - a, c - a, q - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = bool(v > 0.0 and w > 0.0 and v + w < 1.0)
    if inside:
        return abs(height), True, abs(height)
    edges = min(_point_segment_distance(p, a, b), _point_segment_distance(p, b, c), _point_segment_distance(p, c, a))
    return edges, False, abs(height)


def cube_between_jaws(pivot: np.ndarray, gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> bool:
    """Stage 1 ends here: the cube centre projects inside the jaw wedge and lies within CUBE_HALF
    (PDF) of its plane, so the plane the jaws close in cuts the cube."""
    _, inside, out_of_plane = jaw_wedge(pivot, gripperframe, fingertip, cube)
    return inside and out_of_plane <= CUBE_HALF


def side_face_distances(points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distance from a point set (one jaw's MJCF collision vertices, in the cube geom frame) to each
    finite side-face rectangle of the cube box with half sizes ``half`` (MJCF geom_size).

    Returns a (2, 2) array: [side axis x / y][outward sign + / -]. Points above the top face and
    inside its outline are ignored: jaws pressed on the top near two opposite edges would otherwise be
    as close to both side faces as jaws beside them (B8 review). inf when no point is left."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    hx, hy, hz = (float(v) for v in half)
    over_top = (p[:, 2] > hz) & (np.abs(p[:, 0]) <= hx) & (np.abs(p[:, 1]) <= hy)
    p = p[~over_top]
    if not len(p):
        return np.full((2, 2), np.inf)
    over_z = np.maximum(np.abs(p[:, 2]) - hz, 0.0) ** 2
    over_x = np.maximum(np.abs(p[:, 0]) - hx, 0.0) ** 2
    over_y = np.maximum(np.abs(p[:, 1]) - hy, 0.0) ** 2
    out = np.empty((2, 2))
    for axis, lateral, h in ((0, over_y + over_z, hx), (1, over_x + over_z, hy)):
        out[axis, 0] = np.min((p[:, axis] - h) ** 2 + lateral)
        out[axis, 1] = np.min((p[:, axis] + h) ** 2 + lateral)
    return np.sqrt(out)


def pair_distance(fixed: np.ndarray, moving: np.ndarray) -> float:
    """e_pair (B8): over both pairs of opposite side faces and both jaw assignments, the smallest
    distance of the farther jaw. Only both jaws near opposite faces make it small."""
    return float(min(
        max(fixed[axis, k], moving[axis, 1 - k]) for axis in (0, 1) for k in (0, 1)
    ))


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
    """Four stages, each with its own score. The stage comes from the current state and
    the judge's PDF latches, never from a stage reached earlier, so leaving a stage's condition drops
    the level at once (a stage cannot be banked and then abandoned).

    1 approach  until the cube centre is between the jaws:  closeness(e_pair, its value at the ready pose),
                                                             multiplied by opening only in v18
    2 close     until both jaws hold the cube:              closing fraction of the MJCF gripper range,
                                                             antipodal alignment of the jaws to the cube faces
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
        approach = closeness(pair_distance(), self.d0)
        if self.reward_version in ("v19", "v20"):
            return Potential(0, {"approach": approach})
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
