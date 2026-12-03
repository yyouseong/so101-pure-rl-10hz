"""Release, lift and hold rules using step-wide contact facts."""

from dataclasses import replace

import numpy as np

from pure_rl.env import PureRLPickPlace20HzEnv
from pure_rl.judge import PickPlaceJudge, StepFacts
from pure_rl.timing import DT, HOLD_STEPS_REQUIRED


def test_lift_hold_release_and_push_reset() -> None:
    judge = PickPlaceJudge()
    supported_grasp = StepFacts(both_jaws=True, robot_cube=True, cube_floor=True, floor_outside=True)
    airborne_grasp = replace(supported_grasp, cube_floor=False, floor_outside=False)
    placed = StepFacts(cube_floor=True, robot_cube=False, all_visible=True, margin_mm=0)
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

    for _ in range(HOLD_STEPS_REQUIRED):
        judge.advance(replace(placed, robot_cube=True))
    assert not judge.success and not judge.released
    # Re-touching the cube or leaving the target restarts the hold count.
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(placed)
    judge.advance(replace(placed, robot_cube=True))
    assert judge.hold_steps == 0
    for _ in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(placed)
    judge.advance(replace(placed, margin_mm=-0.1))
    assert judge.hold_steps == 0
    # Occluded top-view points do not stop the count: success is the PDF's physical condition only.
    for step in range(HOLD_STEPS_REQUIRED - 1):
        judge.advance(replace(placed, all_visible=step % 2 == 0))
    assert not judge.success and judge.hold_steps == HOLD_STEPS_REQUIRED - 1
    judge.advance(replace(placed, all_visible=False))
    assert judge.success and judge.terminated and not judge.retreated
    assert judge.hold_steps * DT == 2.0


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
