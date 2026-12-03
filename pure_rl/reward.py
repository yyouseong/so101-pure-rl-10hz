"""Potential-based shaping for contact-judged pick-and-place."""

from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF, TARGET_HALF, TARGET_XY
from .timing import HOLD_STEPS_REQUIRED
from .vision import N_VISIBILITY_RAYS

REWARD_VERSION = "v7"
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


def antipodal_alignment(closing_axis: np.ndarray, cube_rot: np.ndarray) -> float:
    """1 when the jaw closing axis is normal to a pair of opposite cube side faces (parallel-jaw
    antipodal grasp, Nguyen 1988); 0 when it is vertical. Side faces are the cube's local x / y."""
    axis = np.asarray(closing_axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), np.finfo(float).eps)
    rot = np.asarray(cube_rot, dtype=float).reshape(3, 3)
    return _unit(max(abs(float(axis @ rot[:, 0])), abs(float(axis @ rot[:, 1]))))


class PickPlacePotential:
    """Keep the episode's start distance and the most recent valid grasp and lift references."""

    def __init__(self, d0: float, board_top: float, grip_upper: float, grip_lower: float) -> None:
        self.d0 = d0
        self.place_pose = np.r_[TARGET_XY, board_top + CUBE_HALF]  # Upright cube on the MJCF board
        self.grip_upper = grip_upper
        self.grip_lower = grip_lower
        self.d_lift: float | None = None
        self.grip_at_grasp: float | None = None
        # Cube centre in the gripperframe at the lift step; stage 2 measures net slip from it.
        self.rel_at_lift: np.ndarray | None = None
        self.had_both_jaws = False

    def references(self) -> tuple[float, float, float, np.ndarray]:
        """Latched values Phi depends on, so a privileged observation can make Phi Markov."""
        return (
            self.d0,
            0.0 if self.d_lift is None else self.d_lift,
            0.0 if self.grip_at_grasp is None else self.grip_at_grasp,
            np.zeros(3) if self.rel_at_lift is None else self.rel_at_lift.copy(),
        )

    def observe(
        self,
        judge: PickPlaceJudge,
        *,
        both_jaws: bool,
        cube: np.ndarray,
        jaw_mid: np.ndarray,
        closing_axis: np.ndarray,
        cube_rot: np.ndarray,
        cube_in_gripperframe: np.ndarray,
        grip: float,
        n_visible: int,
    ) -> Potential:
        if both_jaws and (self.grip_at_grasp is None or (not self.had_both_jaws and not judge.lifted)):
            self.grip_at_grasp = grip
        self.had_both_jaws = both_jaws
        if not judge.lifted:
            self.d_lift = None
            self.rel_at_lift = None
            if both_jaws:
                # Squeeze: closing from the grasp angle toward the MJCF closed limit (mirror of opening).
                grasp = self.grip_at_grasp
                squeeze = (grasp - grip) / max(grasp - self.grip_lower, np.finfo(float).eps)
                return Potential(1, {"squeeze": _unit(squeeze)})
            # Approach: midpoint of the two jaw sites (gripperframe on the fixed jaw face,
            # moving_fingertip on the moving jaw) to the cube centre.
            distance = float(np.linalg.norm(cube - jaw_mid))
            return Potential(0, {
                "approach": _remaining(distance, self.d0),
                "align": antipodal_alignment(closing_axis, cube_rot),
            })

        d_place = float(np.linalg.norm(cube - self.place_pose))
        if self.d_lift is None:
            self.d_lift = d_place
        if self.rel_at_lift is None:
            self.rel_at_lift = np.asarray(cube_in_gripperframe, dtype=float).copy()
        if not judge.resting_inside:
            # Net slip as a potential term: contact jitter cancels, only net motion in the grip counts.
            slip = float(np.linalg.norm(np.asarray(cube_in_gripperframe) - self.rel_at_lift))
            return Potential(2, {"carry": _remaining(d_place, self.d_lift), "grip_hold": _remaining(slip, CUBE_HALF)})
        if not judge.released:
            # A valid lift necessarily came from both jaw contacts.
            grasp = self.grip_at_grasp
            opening = (grip - grasp) / max(self.grip_upper - grasp, np.finfo(float).eps)
            return Potential(3, {"opening": _unit(opening)})
        return Potential(4, {
            "visibility": _unit(n_visible / N_VISIBILITY_RAYS),
            "hold": _unit(judge.hold_steps / HOLD_STEPS_REQUIRED),
        })


class GraspOutcomePenalties:
    """Release displacement: cube xy motion after the first placement (latched)."""

    def __init__(self, cube: np.ndarray, weight: float = DISTANCE_WEIGHT) -> None:
        self.weight = float(weight)  # default week11 distance_weight; config reward.outcome_penalty_weight for sweeps
        self.prev_xy = cube[:2].copy()
        self.has_rested_inside = False
        self.release_displacement_m: float | None = None

    def observe(self, judge: PickPlaceJudge, *, cube: np.ndarray) -> float:
        self.has_rested_inside |= judge.resting_inside
        release_displacement = 0.0
        if self.has_rested_inside:
            displacement_m = float(np.linalg.norm(cube[:2] - self.prev_xy))
            self.release_displacement_m = (self.release_displacement_m or 0.0) + displacement_m
            release_displacement = -self.weight * displacement_m / CUBE_HALF

        self.prev_xy[:] = cube[:2]
        return release_displacement


def floor_contact_penalty(facts, weight: float = DISTANCE_WEIGHT) -> float:
    """Robot on the floor: sliding along it plus pressing into it, in CUBE_HALF units, scaled by k.

    Same form as the release displacement term (week11 distance_weight, PDF cube half side)."""
    return -float(weight) * (facts.floor_drag_m + facts.floor_press_m) / CUBE_HALF


def compute_step_reward(
    phi_prev: float,
    phi_next: float,
    *,
    gamma: float,
    success: bool,
    failed: bool,
    terminated: bool = False,
    release_displacement: float = 0.0,
    floor_contact: float = 0.0,
) -> tuple[float, dict[str, float]]:
    # Episodic PBRS (Ng et al. 1999; Grzes 2017): a terminal state has potential 0. Time-limit
    # truncation is not terminal; the learner bootstraps through it.
    phi_after = 0.0 if terminated else phi_next
    terms = {
        "potential": DISTANCE_WEIGHT * (gamma * phi_after - phi_prev),
        "success": SUCCESS_BONUS if success else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "release_displacement": release_displacement,
        "floor_contact": floor_contact,
    }
    return sum(terms.values()), terms
