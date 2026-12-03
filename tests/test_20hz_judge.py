"""Release, lift and hold rules using step-wide contact facts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pure_rl.action import FRAME_SKIP
from pure_rl.env import PureRLPickPlace20HzEnv
from pure_rl.judge import PickPlaceJudge, SimStepContacts, StepFacts
from pure_rl.kinematics import TARGET_XY
from pure_rl.timing import HOLD_STEPS_REQUIRED, HOLD_SUBSTEPS_REQUIRED, MAX_STEPS


_PLACED = StepFacts(cube_floor=True, robot_cube=False, margin_mm=0,
                    hold_prefix_substeps=FRAME_SKIP, hold_suffix_substeps=FRAME_SKIP)


def test_lift_hold_release_and_push_reset() -> None:
    judge = PickPlaceJudge()
    supported_grasp = StepFacts(both_jaws=True, robot_cube=True, cube_floor=True, floor_outside=True)
    airborne_grasp = replace(supported_grasp, cube_floor=False, floor_outside=False)
    placed = _PLACED
    judge.advance(supported_grasp)
    assert not judge.lifted
    for _ in range(HOLD_STEPS_REQUIRED):
        judge.advance(placed)
    assert judge.resting_inside and judge.released and not judge.success

    judge.advance(airborne_grasp)
    assert judge.lifted
    judge.advance(supported_grasp)
    assert not judge.lifted and judge.lift_reset_count == 1
    judge.advance(airborne_grasp)

    judge.advance(replace(placed, robot_cube=True, hold_prefix_substeps=0, hold_suffix_substeps=0))
    assert not judge.success and not judge.released
    assert judge.hold_steps == 0 and not judge.retreated
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(placed)
    assert not judge.success
    judge.advance(placed)
    assert judge.success and judge.terminated
    assert judge.hold_substeps == HOLD_SUBSTEPS_REQUIRED and not judge.retreated


@pytest.mark.parametrize("break_condition", ["airborne", "robot_cube", "outside_target"])
def test_hold_break_inside_a_control_step(break_condition: str) -> None:
    # A physics contact change within the control step must reach the shared judge.
    data = SimpleNamespace(xpos=np.array([[*TARGET_XY, 0.0]]), margin_mm=0.0,
                           cube_floor=True, robot_cube=False)
    scene = SimpleNamespace(
        model=SimpleNamespace(geom_pos=np.zeros((1, 3)), geom_size=np.zeros((1, 3))),
        floor_gid=0, cube_bid=0,
        target_margin_mm=lambda d: d.margin_mm,
        contacts=lambda d: dict(cube_floor=d.cube_floor, robot_cube=d.robot_cube, fixed=False, moving=False,
                                robot_obstacle=False, robot_floor=False, monitor_hit=False, other_obstacle=False),
    )
    sensor = SimStepContacts(scene)
    judge = PickPlaceJudge()
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        for _ in range(FRAME_SKIP):
            sensor.observe_substep(data)
        judge.advance(sensor.finish(data, all_visible=False))
    for substep in range(FRAME_SKIP):
        interrupted = substep == FRAME_SKIP - 2
        data.cube_floor = not (interrupted and break_condition == "airborne")
        data.robot_cube = interrupted and break_condition == "robot_cube"
        data.margin_mm = -1.0 if interrupted and break_condition == "outside_target" else 0.0
        sensor.observe_substep(data)
    judge.advance(sensor.finish(data, all_visible=False))
    assert not judge.success
    assert judge.hold_substeps == (0 if break_condition == "outside_target" else 1)
    assert judge.max_hold_substeps == HOLD_SUBSTEPS_REQUIRED - 2


def test_single_supported_sample_is_not_a_full_control_step() -> None:
    judge = PickPlaceJudge()
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(_PLACED)
    judge.advance(replace(_PLACED, hold_prefix_substeps=0, hold_suffix_substeps=1))
    assert not judge.success and judge.hold_substeps == 1


def test_hold_can_complete_before_a_later_break_in_the_same_control_step() -> None:
    judge = PickPlaceJudge()
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    judge.advance(replace(_PLACED, hold_prefix_substeps=0, hold_suffix_substeps=FRAME_SKIP - 1))
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(_PLACED)
    assert judge.hold_substeps == HOLD_SUBSTEPS_REQUIRED - 1
    judge.advance(replace(_PLACED, robot_cube=True, hold_prefix_substeps=1, hold_suffix_substeps=0))
    assert judge.success and judge.max_hold_substeps == HOLD_SUBSTEPS_REQUIRED


@pytest.mark.parametrize("last_step", [MAX_STEPS, MAX_STEPS + 1])
def test_hold_completes_only_within_the_episode_limit(last_step: int) -> None:
    judge = PickPlaceJudge()
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    judge.n_steps = last_step - HOLD_STEPS_REQUIRED
    for _ in range(HOLD_STEPS_REQUIRED):
        judge.advance(_PLACED)
    assert judge.n_steps == last_step
    assert judge.success is (last_step == MAX_STEPS)


def _step_with_contact(monkeypatch, key):
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=100)
        contacts = env.mon.contacts
        hits = iter([True])

        def hit_once(data):
            facts = contacts(data)
            if next(hits, False):
                facts["robot_obstacle"] = facts[key] = True
            return facts

        monkeypatch.setattr(env.mon, "contacts", hit_once)
        return env.step(np.zeros(env.action_space.shape))
    finally:
        env.close()


def test_transient_obstacle_contact_terminates_the_physics_step(monkeypatch) -> None:
    for key in ("monitor_hit", "other_obstacle"):
        _, reward, terminated, truncated, info = _step_with_contact(monkeypatch, key)
        assert terminated and not truncated
        assert info["episode_collision"] and info["failure_reason"] == "collision"
        assert not info["is_success"] and not info["collision_rejected"]


def test_floor_contact_ends_the_episode_without_the_failure_penalty(monkeypatch) -> None:
    _, reward, terminated, truncated, info = _step_with_contact(monkeypatch, "robot_floor")
    assert terminated and not truncated
    assert info["failure_reason"] == "floor_contact" and not info["is_success"]
    assert info["any_robot_floor"] and info["episode_robot_floor"]
    # Ends the episode without the week11 failure penalty (v13).
    assert info["reward_terms"]["failure"] == 0.0
