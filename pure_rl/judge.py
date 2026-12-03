"""Contact-based task judge shared by training, evaluation and deployment."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import CUBE_X, CUBE_Y, SceneMonitor
from .timing import EPISODE_TIME_LIMIT_S, HOLD_STEPS_REQUIRED, MAX_STEPS


def target_contains_bottom(margin_mm: float) -> bool:
    return margin_mm >= 0.0


def within_time(elapsed_s: float) -> bool:
    return elapsed_s <= EPISODE_TIME_LIMIT_S + 1e-9  # Simulation clock roundoff


def cube_xy_in_workspace(xy: np.ndarray) -> bool:
    x, y = xy
    return bool(CUBE_X[0] <= x <= CUBE_X[1] and CUBE_Y[0] <= y <= CUBE_Y[1])


@dataclass
class StepFacts:
    """Any contacts over the step, plus final geometry. None means unobserved."""

    fixed_jaw: bool = False
    moving_jaw: bool = False
    both_jaws: bool = False
    cube_floor: bool | None = None
    robot_cube: bool | None = None
    robot_obstacle: bool | None = None
    robot_floor: bool = False
    # Horizontal sliding of robot geoms while they touch the floor, summed over substeps (m),
    # and the deepest robot-floor penetration of the step (m).
    floor_drag_m: float = 0.0
    floor_press_m: float = 0.0
    robot_monitor: bool = False
    other_obstacle: bool = False
    floor_outside: bool = False
    out_of_workspace: bool = False
    margin_mm: float = float("-inf")
    all_visible: bool = False


class PickPlaceJudge:
    """State machine for the PDF's lift, release and hold rules."""

    def __init__(self) -> None:
        self.n_steps = 0
        self.lifted = False
        self.ever_lifted = False
        self.lift_reset_count = 0
        self.drop_count = 0
        self.resting_inside = False
        self.released = False
        self.retreated = False
        self.hold_steps = 0
        self.max_hold_steps = 0
        self.success = False
        self.collision = False
        self.floor_contact = False
        self.out_of_workspace = False
        self.failure_reason = ""

    def advance(self, facts: StepFacts) -> None:
        self.n_steps += 1
        # Failure = robot touching an obstacle (monitor, frame, baskets) or the floor (board): the
        # evaluation counts floor contact as a collision. v12 ends training episodes on floor contact
        # too: the v11 teacher rested a jaw on the floor for ~280 of 600 steps at no training cost.
        # The first runs dropped this rule because random actions hit the floor in 37 of 40
        # episodes; with the action-level collision query random actions touch it ~7 steps late
        # in an episode (first contact ~step 510).
        self.collision |= bool(facts.robot_monitor or facts.other_obstacle)
        self.floor_contact |= bool(facts.robot_floor)
        self.out_of_workspace |= facts.out_of_workspace
        if self.collision:
            self.failure_reason = "collision"
        elif self.floor_contact:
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
        holding = self.lifted and self.resting_inside and self.released and self.retreated
        self.hold_steps = self.hold_steps + 1 if holding else 0
        self.max_hold_steps = max(self.max_hold_steps, self.hold_steps)
        self.success = not self.failure_reason and self.hold_steps >= HOLD_STEPS_REQUIRED and self.n_steps <= MAX_STEPS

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
        # Top of the MJCF floor box (the workspace board).
        self.board_top = scene.model.geom_pos[scene.floor_gid, 2] + scene.model.geom_size[scene.floor_gid, 2]
        self._prev_geom_xy: np.ndarray | None = None
        self.clear()

    def restart(self) -> None:
        """New episode: forget substep geometry and step facts."""
        self._prev_geom_xy = None
        self.clear()

    def clear(self) -> None:
        self.facts = StepFacts(cube_floor=False, robot_cube=False, robot_obstacle=False)

    def _outside(self, data: mujoco.MjData) -> bool:
        cube = data.xpos[self.scene.cube_bid]
        return not cube_xy_in_workspace(cube[:2]) or bool(cube[2] < self.board_top)

    def observe_substep(self, data: mujoco.MjData) -> None:
        c = self.scene.contacts(data)
        f = self.facts
        f.fixed_jaw |= c["fixed"]
        f.moving_jaw |= c["moving"]
        f.both_jaws |= c["fixed"] and c["moving"]
        f.cube_floor |= c["cube_floor"]
        f.robot_cube |= c["robot_cube"]
        f.robot_obstacle |= c["robot_obstacle"]
        f.robot_floor |= c["robot_floor"]
        f.robot_monitor |= c["monitor_hit"]
        f.other_obstacle |= c["other_obstacle"]
        if c["cube_floor"] and not f.floor_outside:
            f.floor_outside |= not target_contains_bottom(self.scene.target_margin_mm(data))
        f.out_of_workspace |= self._outside(data)
        geoms, penetration = self.scene.robot_floor_contacts(data)
        geom_xy = data.geom_xpos[:, :2].copy()
        if geoms.size:
            f.floor_press_m = max(f.floor_press_m, penetration)
            if self._prev_geom_xy is not None:
                slide = np.linalg.norm(geom_xy[geoms] - self._prev_geom_xy[geoms], axis=1)
                f.floor_drag_m += float(np.max(slide))
        self._prev_geom_xy = geom_xy

    def finish(self, data: mujoco.MjData, all_visible: bool) -> StepFacts:
        f = self.facts
        f.margin_mm = self.scene.target_margin_mm(data)
        f.all_visible = all_visible
        f.out_of_workspace |= self._outside(data)
        self.clear()
        return f
