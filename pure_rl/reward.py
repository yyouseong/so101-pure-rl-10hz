"""Potential-based shaping for contact-judged pick-and-place."""

from dataclasses import dataclass

import numpy as np

from .judge import PickPlaceJudge
from .kinematics import CUBE_HALF, TARGET_HALF, TARGET_XY
from .timing import HOLD_STEPS_REQUIRED
from .vision import N_VISIBILITY_RAYS

REWARD_VERSION = "v4"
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


class PickPlacePotential:
    """Keep the episode's start distance and the most recent valid grasp and lift references."""

    def __init__(self, d0: float, board_top: float, grip_upper: float) -> None:
        self.d0 = d0
        self.place_pose = np.r_[TARGET_XY, board_top + CUBE_HALF]  # Upright cube on the MJCF board
        self.grip_upper = grip_upper
        self.d_lift: float | None = None
        self.grip_at_grasp: float | None = None
        self.had_both_jaws = False

    def observe(
        self,
        judge: PickPlaceJudge,
        *,
        both_jaws: bool,
        cube: np.ndarray,
        moving_fingertip: np.ndarray,
        grip: float,
        n_visible: int,
    ) -> Potential:
        if both_jaws and (self.grip_at_grasp is None or (not self.had_both_jaws and not judge.lifted)):
            self.grip_at_grasp = grip
        self.had_both_jaws = both_jaws
        if not judge.lifted:
            self.d_lift = None
            if both_jaws:
                return Potential(1, {})
            distance = float(np.linalg.norm(cube - moving_fingertip))
            return Potential(0, {"approach": _remaining(distance, self.d0)})

        d_place = float(np.linalg.norm(cube - self.place_pose))
        if self.d_lift is None:
            self.d_lift = d_place
        if not judge.resting_inside:
            return Potential(2, {"carry": _remaining(d_place, self.d_lift)})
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
    """Compare consecutive step endpoints and latch the first placement."""

    def __init__(self, cube: np.ndarray, cube_in_gripperframe: np.ndarray, weight: float = DISTANCE_WEIGHT) -> None:
        self.weight = float(weight)  # default week11 distance_weight; config reward.outcome_penalty_weight for sweeps
        self.prev_xy = cube[:2].copy()
        self.prev_relative = cube_in_gripperframe.copy()
        self.has_rested_inside = False
        self.release_displacement_m: float | None = None

    def observe(
        self,
        judge: PickPlaceJudge,
        *,
        both_jaws: bool,
        cube: np.ndarray,
        cube_in_gripperframe: np.ndarray,
    ) -> tuple[float, float]:
        self.has_rested_inside |= judge.resting_inside
        slip = 0.0
        release_displacement = 0.0
        if judge.lifted and both_jaws:
            slip = -self.weight * float(np.linalg.norm(cube_in_gripperframe - self.prev_relative)) / CUBE_HALF
        if self.has_rested_inside:
            displacement_m = float(np.linalg.norm(cube[:2] - self.prev_xy))
            self.release_displacement_m = (self.release_displacement_m or 0.0) + displacement_m
            release_displacement = -self.weight * displacement_m / CUBE_HALF

        self.prev_xy[:] = cube[:2]
        self.prev_relative[:] = cube_in_gripperframe
        return slip, release_displacement


def compute_step_reward(
    phi_prev: float,
    phi_next: float,
    *,
    gamma: float,
    success: bool,
    failed: bool,
    slip: float = 0.0,
    release_displacement: float = 0.0,
) -> tuple[float, dict[str, float]]:
    terms = {
        "potential": DISTANCE_WEIGHT * (gamma * phi_next - phi_prev),
        "success": SUCCESS_BONUS if success else 0.0,
        "failure": -FAILURE_PENALTY if failed else 0.0,
        "slip": slip,
        "release_displacement": release_displacement,
    }
    return sum(terms.values()), terms
