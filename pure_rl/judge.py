"""Contact-based task judge shared by training, evaluation and deployment."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import CUBE_X, CUBE_Y, SceneMonitor
from .action import FRAME_SKIP
from .timing import EPISODE_TIME_LIMIT_S, HOLD_SUBSTEPS_REQUIRED, MAX_STEPS

JUDGE_VERSION = "pdf-hold-substeps"


def target_contains_bottom(margin_mm: float) -> bool:
    return margin_mm >= 0.0


def within_time(elapsed_s: float) -> bool:
    return elapsed_s <= EPISODE_TIME_LIMIT_S + 1e-9  # Simulation clock roundoff


def cube_xy_in_workspace(xy: np.ndarray, x_max: float | None = None) -> bool:
    """Cube-out test. x_max overrides CUBE_X[1] (pbt9: task.cube_out_x_max, past the target's far edge)."""
    x, y = xy
    return bool(CUBE_X[0] <= x <= (CUBE_X[1] if x_max is None else x_max) and CUBE_Y[0] <= y <= CUBE_Y[1])


@dataclass
class StepFacts:
    """Any contacts over the step, plus final geometry. None means unobserved."""

    fixed_jaw: bool = False
    moving_jaw: bool = False
    both_jaws: bool = False
    both_jaw_substeps: int = 0  # Physics substeps of the step with both jaws on the cube (B8 metric)
    airborne_grasp_substeps: int = 0  # Both jaws on the cube and the cube off the board in the same sample
    # v21: both jaws on the cube AND the cube inside the jaw wedge, in the same physics sample
    # (mj_step's contacts and the poses it leaves in data belong to the same pre-integration state).
    enclosed_grasp_substeps: int = 0
    enclosed_airborne_substeps: int = 0  # ... and the cube off the board in that sample
    longest_enclosed_run: int = 0  # Longest run of consecutive enclosed-grasp substeps in the step
    cube_floor: bool | None = None
    robot_cube: bool | None = None
    robot_obstacle: bool | None = None
    robot_floor: bool = False
    robot_floor_depth_mm: float = 0.0  # deepest robot-floor penetration over the step (hs13)
    robot_floor_substeps: int = 0  # physics samples of the step with robot-floor contact (pbt5)
    robot_floor_drag_mm: float = 0.0  # robot sliding on the floor over the step, mm (pbt6; SceneMonitor.robot_floor_drag_mm)
    robot_monitor: bool = False
    other_obstacle: bool = False
    floor_outside: bool = False
    out_of_workspace: bool = False
    margin_mm: float = float("-inf")
    all_visible: bool = False
    # Consecutive supported, in-target and released samples at each end of the step.
    # Unobserved intervals contribute no hold time.
    hold_prefix_substeps: int = 0
    hold_suffix_substeps: int = 0


class PickPlaceJudge:
    """State machine for the PDF's lift, release and hold rules."""

    def __init__(self, floor_run_limit: int | None = None, floor_depth_mm: float | None = None,
                 contact_ends: bool = True) -> None:
        # pbt1: with contact_ends False, collisions and floor contact are recorded (collision, floor_contact)
        # but do not end the episode; only the cube leaving the workspace fails it.
        self.contact_ends = contact_ends
        # hs13 (user decision 2026-12-08): with floor_run_limit set, robot floor contact fails the episode
        # only after more than floor_run_limit consecutive control steps of contact, or deeper than
        # floor_depth_mm; shorter touches (grazing while grasping or releasing) are allowed. The PDF has
        # no floor rule; the strict rule (any touch fails) is v12's, against v11 resting a jaw on the floor.
        self.floor_run_limit = floor_run_limit
        self.floor_depth_mm = floor_depth_mm
        self.floor_run = 0          # consecutive control steps with robot floor contact, up to this one
        self.max_floor_run = 0
        self.floor_touch_steps = 0  # control steps with any robot floor contact
        self.n_steps = 0
        self.lifted = False
        self.ever_lifted = False
        self.lift_reset_count = 0
        self.drop_count = 0
        self.resting_inside = False
        self.released = False
        self.retreated = False
        self.hold_substeps = 0
        self.max_hold_substeps = 0
        self.success = False
        self.collision = False
        self.floor_contact = False
        self.out_of_workspace = False
        self.failure_reason = ""

    def advance(self, facts: StepFacts) -> None:
        self.n_steps += 1
        carry_in = self.hold_substeps
        lifted_at_start = self.lifted
        # Failure = robot touching an obstacle (monitor, frame, baskets) or the floor (board): the
        # evaluation counts floor contact as a collision. v12 ends training episodes on floor contact
        # too: the v11 teacher rested a jaw on the floor for ~280 of 600 steps at no training cost.
        # The first runs dropped this rule because random actions hit the floor in 37 of 40
        # episodes; with the action-level collision query random actions touch it ~7 steps late
        # in an episode (first contact ~step 510).
        self.collision |= bool(facts.robot_monitor or facts.other_obstacle)
        self.floor_run = self.floor_run + 1 if facts.robot_floor else 0
        self.max_floor_run = max(self.max_floor_run, self.floor_run)
        self.floor_touch_steps += int(bool(facts.robot_floor))
        if self.floor_run_limit is None:
            self.floor_contact |= bool(facts.robot_floor)
        else:
            self.floor_contact |= self.floor_run > self.floor_run_limit or (
                self.floor_depth_mm is not None and facts.robot_floor_depth_mm > self.floor_depth_mm)
        self.out_of_workspace |= facts.out_of_workspace
        if self.collision and self.contact_ends:
            self.failure_reason = "collision"
        elif self.floor_contact and self.contact_ends:
            self.failure_reason = "floor_contact"
        elif self.out_of_workspace:
            self.failure_reason = "out_of_workspace"

        if facts.both_jaws and facts.cube_floor is False:
            self.lifted = self.ever_lifted = True
        if self.lifted and facts.floor_outside:
            self.lifted = False
            self.lift_reset_count += 1
        # PDF: the cube is carried to the target and placed. A lifted cube that spends a whole step
        # neither held by both jaws nor on the floor was dropped or thrown; the lift no longer counts.
        if self.lifted and not facts.both_jaws and facts.cube_floor is False:
            self.lifted = False
            self.drop_count += 1

        self.resting_inside = facts.cube_floor is True and target_contains_bottom(facts.margin_mm)
        self.released = facts.robot_cube is False
        self.retreated = facts.all_visible
        # The prefix can complete a hold even if it breaks later in this control step.
        prefix_hold = carry_in + facts.hold_prefix_substeps if lifted_at_start else 0
        if not self.lifted or not self.resting_inside:
            self.hold_substeps = 0
        elif facts.hold_suffix_substeps == FRAME_SKIP:
            self.hold_substeps = carry_in + FRAME_SKIP
        else:
            self.hold_substeps = facts.hold_suffix_substeps
        step_max = max(prefix_hold, self.hold_substeps)
        self.max_hold_substeps = max(self.max_hold_substeps, step_max)
        self.success = not self.failure_reason and step_max >= HOLD_SUBSTEPS_REQUIRED and self.n_steps <= MAX_STEPS

    @property
    def hold_fraction(self) -> float:
        return min(1.0, self.hold_substeps / HOLD_SUBSTEPS_REQUIRED)

    @property
    def hold_steps(self) -> int:
        return self.hold_substeps // FRAME_SKIP

    @property
    def max_hold_steps(self) -> int:
        return self.max_hold_substeps // FRAME_SKIP

    @property
    def clean(self) -> bool:
        """No collision and no floor contact beyond the tolerance so far (pbt1's success needs it)."""
        return not self.collision and not self.floor_contact

    @property
    def terminated(self) -> bool:
        return self.success or bool(self.failure_reason)

    @property
    def done(self) -> bool:
        return self.terminated or self.n_steps >= MAX_STEPS


class SimStepContacts:
    """Collect the contact facts found by MuJoCo on each physics substep."""

    def __init__(self, scene: SceneMonitor) -> None:
        self.scene = scene
        self.cube_x_max: float | None = None    # cube-out x limit override (env sets it from task.cube_out_x_max)
        # Top of the MJCF floor box (the workspace board).
        self.board_top = scene.model.geom_pos[scene.floor_gid, 2] + scene.model.geom_size[scene.floor_gid, 2]
        self.clear()

    def restart(self) -> None:
        """New episode: forget the step facts."""
        self.clear()

    def clear(self) -> None:
        self.facts = StepFacts(cube_floor=False, robot_cube=False, robot_obstacle=False)
        self._enclosed_run = 0
        self._substeps = 0

    def _outside(self, data: mujoco.MjData) -> bool:
        cube = data.xpos[self.scene.cube_bid]
        return not cube_xy_in_workspace(cube[:2], self.cube_x_max) or bool(cube[2] < self.board_top)

    def observe_substep(self, data: mujoco.MjData) -> None:
        c = self.scene.contacts(data)
        f = self.facts
        f.fixed_jaw |= c["fixed"]
        f.moving_jaw |= c["moving"]
        both_jaws = c["fixed"] and c["moving"]
        f.both_jaws |= both_jaws
        f.both_jaw_substeps += int(both_jaws)
        f.airborne_grasp_substeps += int(both_jaws and not c["cube_floor"])
        # The wedge test is only needed when both jaws touch the cube in this sample.
        enclosed = both_jaws and self.scene.cube_between_jaws(data)
        f.enclosed_grasp_substeps += int(enclosed)
        f.enclosed_airborne_substeps += int(enclosed and not c["cube_floor"])
        self._enclosed_run = self._enclosed_run + 1 if enclosed else 0
        f.longest_enclosed_run = max(f.longest_enclosed_run, self._enclosed_run)
        f.cube_floor |= c["cube_floor"]
        f.robot_cube |= c["robot_cube"]
        f.robot_obstacle |= c["robot_obstacle"]
        f.robot_floor |= c["robot_floor"]
        f.robot_floor_substeps += int(c["robot_floor"])
        if c["robot_floor"]:
            f.robot_floor_depth_mm = max(f.robot_floor_depth_mm, self.scene.robot_floor_depth_mm(data))
            f.robot_floor_drag_mm += self.scene.robot_floor_drag_mm(data)
        f.robot_monitor |= c["monitor_hit"]
        f.other_obstacle |= c["other_obstacle"]
        inside = False
        if c["cube_floor"] and not f.floor_outside:
            inside = target_contains_bottom(self.scene.target_margin_mm(data))
            f.floor_outside = not inside
        if inside and not c["robot_cube"]:
            if f.hold_prefix_substeps == self._substeps:
                f.hold_prefix_substeps += 1
            f.hold_suffix_substeps += 1
        else:
            f.hold_suffix_substeps = 0
        self._substeps += 1
        f.out_of_workspace |= self._outside(data)

    def finish(self, data: mujoco.MjData, all_visible: bool) -> StepFacts:
        f = self.facts
        f.margin_mm = self.scene.target_margin_mm(data)
        f.all_visible = all_visible
        f.out_of_workspace |= self._outside(data)
        self.clear()
        return f
