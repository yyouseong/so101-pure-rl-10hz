"""Closed-loop physics trajectories exercising the redesigned reward."""

import mujoco
import numpy as np
import pytest

from pure_rl.action import ACTION_SCALE_XYZ_M, DRIVER_MAX_VEL_RAD_S, MAX_JOINT_DELTA_RAD, READY_QPOS
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv
from pure_rl.judge import PickPlaceJudge, StepFacts
from pure_rl.kinematics import CUBE_HALF, SURFACE_Z, TARGET_XY
from pure_rl.real_controller import PureRLLoopbackBackend, PureRLRealController
from pure_rl.reward import (
    DISTANCE_WEIGHT, FAILURE_PENALTY, INNER_WIDTH, SUCCESS_BONUS,
    GraspOutcomePenalties, PickPlacePotential, Potential, compute_step_reward, jaw_segment_distance,
)
from pure_rl.timing import DT, HOLD_STEPS_REQUIRED

SCRIPTED_SEED = 955  # Nearly axis-aligned cube near X = 0.28 m, found by simulator search.


def _scripted_episode(outcome: str, actions: list[np.ndarray] | None = None):
    env = PureRLPickPlace20HzEnv(dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        env.reset(seed=SCRIPTED_SEED)
        arm = env.action_interface
        scratch = mujoco.MjData(env.model)
        results = []
        done = False
        has_rested_inside = False
        release_displacement_m = 0.0
        grasp_depth_m = None

        def move(goal, steps=100, *, settle=False):
            nonlocal done, has_rested_inside, release_displacement_m, grasp_depth_m
            for _ in range(steps):
                if done:
                    break
                q = env.get_q_meas()
                if not settle and np.max(np.abs((q - goal)[:5])) < .012 and abs(q[-1] - goal[-1]) < .03:
                    break
                # Test controller overdrives the driver by 30% to track a joint waypoint.
                rate = DRIVER_MAX_VEL_RAD_S * DT * 1.3
                delta = np.clip(goal - q, -rate, rate)
                xyz = arm.eef_for_joints(q + delta) - arm.eef_for_joints(q)
                action = np.r_[xyz / ACTION_SCALE_XYZ_M, delta[3:] / MAX_JOINT_DELTA_RAD]
                if actions is not None:
                    actions.append(action)
                cube_before = env._cube_pos()
                _, reward, terminated, truncated, info = env.step(action)
                terms = info["reward_terms"]
                if info["reached_lift"] and grasp_depth_m is None:
                    grasp_depth_m = np.linalg.norm(env._cube_pos() - env._moving_fingertip())
                assert info["grasp_depth_m"] == pytest.approx(grasp_depth_m)
                has_rested_inside |= info["resting_inside"]
                if has_rested_inside:
                    travel = np.linalg.norm((env._cube_pos() - cube_before)[:2])
                    release_displacement_m += travel
                    assert terms["release_displacement"] == pytest.approx(-DISTANCE_WEIGHT * travel / CUBE_HALF)
                    assert info["release_displacement_m"] == pytest.approx(release_displacement_m)
                else:
                    assert terms["release_displacement"] == 0.0
                    assert info["release_displacement_m"] is None
                assert "slip" not in terms
                results.append((reward, info))
                done = terminated or truncated
                assert not info["episode_collision"]

        # Simulator contact search identified a shallow grip at these test-only site coordinates.
        def waypoint(cube, grip):
            def residual(q):
                scratch.qpos[arm.qadr[:5]] = q
                mujoco.mj_kinematics(env.model, scratch)
                rotation = scratch.site_xmat[arm.sid_eef].reshape(3, 3)
                point = scratch.site_xpos[arm.sid_eef] + rotation @ [-.012, .015, .010]
                return np.r_[(point - cube) * 10, rotation[2, 0] - np.sin(-.3), rotation[2, 2]]

            q = np.array([0.0, -.8, 1.4, -.7, np.pi / 2])
            # Numerical test IK, including wrist orientation. The policy still uses ActionInterface.
            for _ in range(45):
                error = residual(q)
                if np.linalg.norm(error) < 1e-8:
                    break
                jac = np.column_stack([(residual(q + axis * 1e-5) - error) * 1e5 for axis in np.eye(5)])
                delta = np.linalg.solve(jac.T @ jac + np.eye(5) * 1e-4, -jac.T @ error)
                q = np.clip(q + np.clip(delta, -.1, .1), *arm.ranges[:5].T)
            assert np.linalg.norm(residual(q)) < 1e-6
            return np.r_[q, grip]

        # Waypoints, grip angles and dwell lengths were checked in this simulator trajectory.
        spawn = env._cube_pos()
        approach_open, pinch, release_open = .6, .055, .95
        lift = 2 * CUBE_HALF
        move(READY_QPOS + [0, -.3, -.2, 0, 0, approach_open - READY_QPOS[-1]])
        move(waypoint(spawn + [0, 0, lift], approach_open))
        move(waypoint(spawn, approach_open))
        if outcome == "push":
            move(waypoint(spawn + [CUBE_HALF, 0, 0], approach_open), HOLD_STEPS_REQUIRED, settle=True)
            assert np.linalg.norm(env._cube_pos()[:2] - spawn[:2]) > 1e-6
            assert not env.judge.ever_lifted
            move(env.get_q_meas(), env.max_steps, settle=True)
            assert done
            return results

        move(waypoint(spawn, pinch), 20, settle=True)
        move(waypoint(spawn + [0, 0, lift], pinch), 60, settle=True)
        assert env.judge.lifted
        if outcome == "hold":
            assert all(not info["fully_released"] for _, info in results[-HOLD_STEPS_REQUIRED:])
            move(waypoint(spawn + [0, 0, lift], pinch), env.max_steps, settle=True)
            assert done
            return results
        destination = np.r_[TARGET_XY - [.7 * CUBE_HALF, 0], SURFACE_Z + CUBE_HALF]
        for x in np.linspace(spawn[0], destination[0], 5)[1:]:
            move(waypoint([x, destination[1], destination[2] + lift], pinch), 30, settle=True)
        hover = destination + [0, 0, lift - CUBE_HALF / 5]
        move(waypoint(hover, pinch), 12, settle=True)
        release_start = len(results)
        move(waypoint(hover, release_open), 28, settle=True)
        assert any(info["reward_terms"]["release_displacement"] < 0.0 for _, info in results[release_start:])
        move(waypoint(hover + [0, -.018, 0], release_open), 15, settle=True)
        move(waypoint(destination + [0, -.018, lift], release_open), 15, settle=True)
        move(waypoint(destination + [-.08, -.018, lift], release_open), 60)
        assert env.judge.success and done
        return results
    finally:
        env.close()


@pytest.fixture(scope="module")
def successful_trajectory():
    actions = []
    return _scripted_episode("success", actions), actions


def test_scripted_trajectory_potential_and_return(successful_trajectory) -> None:
    success, _ = successful_trajectory
    assert success[-1][1]["reward_terms"]["success"] == SUCCESS_BONUS
    assert success[-1][1]["hold_steps"] == HOLD_STEPS_REQUIRED
    assert success[-1][1]["is_success"]
    stages = [info["stage_idx"] for _, info in success]
    assert stages[0] == 0 and {1, 2, 4}.issubset(stages)
    for (_, prev), (reward, info) in zip(success, success[1:]):
        if info["stage_idx"] != prev["stage_idx"]:
            assert info["phi"] > prev["phi"]
        assert reward == pytest.approx(sum(info["reward_terms"].values()))

    gamma = 0.99  # week11 config.yaml training.gamma
    success_return = sum(gamma**i * r for i, (r, _) in enumerate(success))
    # Replay the same shallow grasp and judge outcomes with a stationary cube after placement.
    no_shove_return = sum(
        gamma**i * compute_step_reward(
            info["phi_prev"], info["phi"], success=info["is_success"],
            failed=bool(info["failure_reason"]), release_displacement=0.0,
        )[0]
        for i, (_, info) in enumerate(success)
    )
    assert success_return < no_shove_return
    for scenario in ("push", "hold"):
        failure = _scripted_episode(scenario)
        assert not any(info["is_success"] for _, info in failure)
        assert sum(gamma**i * r for i, (r, _) in enumerate(failure)) < success_return
    for stage in range(5):
        low = Potential(stage, {"term": 0}).value
        high = Potential(stage, {"term": 1}).value
        assert 0 <= low == stage <= high == stage + INNER_WIDTH < stage + 1 <= 5
    # Stage 0 may go below 0 (approach beyond the start distance); every later stage sits at or above its floor.
    assert all(info["phi"] < 5 and (info["stage_idx"] == 0 or info["phi"] >= info["stage_idx"]) for _, info in success)
    for _, info in success:
        if info["stage_idx"] == 1:
            squeeze, align = info["potential_terms"]["squeeze"], info["potential_terms"]["align"]
            assert "align" not in next(i for _, i in success if i["stage_idx"] == 0)["potential_terms"]
            assert 0.0 <= squeeze <= 1.0 and 0.0 <= align <= 1.0
            assert info["phi"] == pytest.approx(1.0 + INNER_WIDTH * (squeeze + align) / 2)

    reward, terms = compute_step_reward(1.0, 2.0, success=False, failed=True)
    assert terms["failure"] == -FAILURE_PENALTY
    assert reward == pytest.approx(DISTANCE_WEIGHT * (2 - 1) - FAILURE_PENALTY)


def test_latency_loopback_replays_successful_physics_trajectory(successful_trajectory) -> None:
    steps, actions = successful_trajectory
    actions_remaining = iter(actions)

    class ReplayPolicy:
        def predict(self, observation, deterministic=True):
            assert deterministic and observation.shape == backend.env.observation_space.shape
            return next(actions_remaining), None

    backend = PureRLLoopbackBackend(dr_config=DRConfig.latency())
    ctrl = PureRLRealController(vision=backend.vision, policy_model=ReplayPolicy())
    try:
        backend.reset(SCRIPTED_SEED)
        result = ctrl.run_episode(backend)
        assert result.success, result.sim_metrics
        assert result.n_steps == len(steps)
        assert result.hold_steps == HOLD_STEPS_REQUIRED
        assert result.elapsed_time_s == pytest.approx(result.n_steps * DT)
        assert result.init_contour_area_px > 0.0
        assert not result.sim_metrics["abnormal_collision"]
        assert result.sim_metrics["vision_latency_s"] > 0
    finally:
        ctrl.close()
        backend.close()


def test_placement_while_still_touching_stays_in_release_stage() -> None:
    from pure_rl.vision import N_VISIBILITY_RAYS

    judge = PickPlaceJudge()
    model = PureRLPickPlace20HzEnv()
    try:
        lower, upper = model.action_interface.ranges[-1]
        potential = PickPlacePotential(CUBE_HALF, SURFACE_Z, upper, lower)
        placed = potential.place_pose
        judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
        potential.observe(
            judge, both_jaws=True, cube=placed, jaw_segment_distance=0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), cube_in_gripperframe=np.zeros(3), grip=lower, n_visible=N_VISIBILITY_RAYS,
        )

        # Placement latches the closed grip angle; opening is measured from it.
        judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, all_visible=True, margin_mm=0))
        placing = potential.observe(
            judge, both_jaws=True, cube=placed, jaw_segment_distance=0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), cube_in_gripperframe=np.zeros(3), grip=lower, n_visible=N_VISIBILITY_RAYS,
        )
        assert placing.stage == 3 and placing.terms["opening"] == 0.0
        for _ in range(HOLD_STEPS_REQUIRED):
            judge.advance(StepFacts(cube_floor=True, robot_cube=True, all_visible=True, margin_mm=0))
            holding = potential.observe(
                judge, both_jaws=False, cube=placed, jaw_segment_distance=0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), cube_in_gripperframe=np.zeros(3), grip=(lower + upper) / 2,
                n_visible=N_VISIBILITY_RAYS,
            )
            assert holding.stage == 3 and holding.terms["opening"] == pytest.approx(0.5)
            assert not judge.success
    finally:
        model.close()


def test_grip_hold_potential_measures_net_slip_in_the_gripperframe() -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=100)
        site = env.data.site("gripperframe")
        held_relative = np.array([-CUBE_HALF, 0.0, CUBE_HALF])
        potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0)
        judge = PickPlaceJudge()
        judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
        assert judge.lifted

        def observe(cube):
            return potential.observe(
                judge, both_jaws=True, cube=cube, jaw_segment_distance=0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3),
                cube_in_gripperframe=env._cube_in_gripperframe(cube), grip=0.0, n_visible=0,
            )

        held_cube = site.xpos + site.xmat.reshape(3, 3) @ held_relative
        assert observe(held_cube).terms["grip_hold"] == pytest.approx(1.0)
        # Move and rotate the arm while keeping the same gripper-relative cube centre.
        pan = env.action_interface.qadr[0]
        env.data.qpos[pan] = env.action_interface.ranges[0, 1]
        mujoco.mj_kinematics(env.model, env.data)
        rotated_cube = site.xpos + site.xmat.reshape(3, 3) @ held_relative
        assert not np.allclose(held_cube, rotated_cube)
        assert observe(rotated_cube).terms["grip_hold"] == pytest.approx(1.0)
        # A back-and-forth jitter leaves no lasting cost; a net slip of CUBE_HALF empties the term.
        jitter = rotated_cube + site.xmat.reshape(3, 3) @ [0.0, 0.0, 0.5 * CUBE_HALF]
        assert observe(jitter).terms["grip_hold"] == pytest.approx(0.5)
        assert observe(rotated_cube).terms["grip_hold"] == pytest.approx(1.0)
        slipped_cube = rotated_cube + site.xmat.reshape(3, 3) @ [0.0, 0.0, CUBE_HALF]
        assert observe(slipped_cube).terms["grip_hold"] == pytest.approx(0.0)
    finally:
        env.close()


def test_progress_is_paid_once_and_holding_it_costs_nothing() -> None:
    _, up = compute_step_reward(2.5, 2.6, success=False, failed=False)
    assert up["progress"] == pytest.approx(DISTANCE_WEIGHT * 0.1)
    _, hold = compute_step_reward(2.6, 2.6, success=False, failed=False)
    assert hold["progress"] == 0.0
    _, terminal = compute_step_reward(2.5, 2.6, success=False, failed=True)
    assert terminal["progress"] == pytest.approx(DISTANCE_WEIGHT * 0.1)  # no terminal zeroing
    assert terminal["failure"] == -FAILURE_PENALTY


def test_displacement_is_charged_after_a_lifted_placement_when_the_jaws_do_not_hold() -> None:
    judge = PickPlaceJudge()
    placed = np.r_[TARGET_XY, SURFACE_Z + CUBE_HALF]
    just_before = placed - [CUBE_HALF, 0.0, 0.0]
    penalties = GraspOutcomePenalties(just_before)

    # Pushed into the target without a lift: never charged.
    judge.advance(StepFacts(cube_floor=True, robot_cube=True, margin_mm=0.0))
    assert judge.resting_inside and not judge.lifted
    assert penalties.observe(judge, cube=placed, both_jaws=False) == 0.0
    assert not penalties.has_placed

    # Lift, then place: repositioning with both jaws is free, an open-jaw shove is charged.
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    lifted = placed + [0.0, 0.0, CUBE_HALF]
    assert penalties.observe(judge, cube=lifted, both_jaws=True) == 0.0
    judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, margin_mm=0.0))
    assert judge.lifted and judge.resting_inside
    assert penalties.observe(judge, cube=placed, both_jaws=True) == 0.0
    assert penalties.has_placed
    nudged = placed + [0.0, CUBE_HALF, 0.0]
    assert penalties.observe(judge, cube=nudged, both_jaws=True) == 0.0
    judge.advance(StepFacts(cube_floor=True, robot_cube=True, margin_mm=0.0))
    assert penalties.observe(judge, cube=placed, both_jaws=False) == pytest.approx(-DISTANCE_WEIGHT)


def test_a_dropped_cube_loses_its_lift() -> None:
    judge = PickPlaceJudge()
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    assert judge.lifted
    judge.advance(StepFacts(both_jaws=False, cube_floor=False, robot_cube=False))
    assert not judge.lifted and judge.drop_count == 1
    # A placed cube that the jaws release stays lifted (it rests on the floor).
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    judge.advance(StepFacts(both_jaws=False, cube_floor=True, robot_cube=False, margin_mm=0.0))
    assert judge.lifted and judge.resting_inside


def test_floor_contact_withholds_the_success_bonus_only() -> None:
    clean, clean_terms = compute_step_reward(4.4, 4.5, success=True, failed=False)
    touched, touched_terms = compute_step_reward(4.4, 4.5, success=True, failed=False, floor_touched=True)
    assert clean_terms["success"] == SUCCESS_BONUS and touched_terms["success"] == 0.0
    assert clean - touched == pytest.approx(SUCCESS_BONUS)
    assert touched_terms["progress"] == clean_terms["progress"]


def test_squeeze_rewards_closing_after_both_jaw_contact() -> None:
    judge = PickPlaceJudge()
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0)
    cube = np.zeros(3)

    def grasp(grip):
        return potential.observe(
            judge, both_jaws=True, cube=cube, jaw_segment_distance=0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), cube_in_gripperframe=np.zeros(3), grip=grip, n_visible=0,
        )

    assert grasp(0.5).terms["squeeze"] == pytest.approx(0.0)  # grasp angle latched
    half = grasp(-0.25)
    assert half.stage == 1 and half.terms["squeeze"] == pytest.approx(0.5)
    assert grasp(-1.0).terms["squeeze"] == pytest.approx(1.0)
    assert grasp(0.9).terms["squeeze"] == 0.0


def test_jaw_segment_distance_is_zero_only_with_the_cube_between_the_jaws() -> None:
    gf, tip = np.array([0.0, 0.0, 0.0]), np.array([0.06, 0.0, 0.0])
    assert jaw_segment_distance(gf, tip, np.array([0.02, 0.0, 0.0])) == pytest.approx(0.0)
    # Beside the jaws: the perpendicular offset, the same for any opening (v11 excess shrank with it).
    assert jaw_segment_distance(gf, tip, np.array([0.03, 0.01, 0.0])) == pytest.approx(0.01)
    assert jaw_segment_distance(gf, 4 * tip, np.array([0.03, 0.01, 0.0])) == pytest.approx(0.01)
    # Past the moving jaw: distance to that end.
    assert jaw_segment_distance(gf, tip, np.array([0.09, 0.0, 0.0])) == pytest.approx(0.03)
    assert jaw_segment_distance(gf, gf, np.array([0.0, 0.02, 0.0])) == pytest.approx(0.02)


def test_approach_keeps_pointing_at_the_cube_beyond_the_start_distance() -> None:
    judge = PickPlaceJudge()
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0)
    cube = np.zeros(3)

    def at(distance):
        return potential.observe(
            judge, both_jaws=False, cube=cube, jaw_segment_distance=distance,
            closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), cube_in_gripperframe=np.zeros(3), grip=0.0, n_visible=0,
        )

    assert at(0.0).terms["approach"] == pytest.approx(1.0)
    assert at(0.1).terms["approach"] == pytest.approx(0.0)
    assert at(0.2).terms["approach"] == pytest.approx(-1.0)
    assert at(0.3).value < at(0.2).value < at(0.1).value < 1.0


def test_dragging_a_jaw_along_the_floor_is_measured() -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=100)
        contacts = env._step_contacts
        floor = env.mon.floor_gid
        jaw = int(np.flatnonzero(env.mon.is_robot & (env.model.geom_contype != 0))[-1])
        moves = iter([np.zeros(2), np.array([CUBE_HALF, 0.0])])

        def fake_contacts(data):
            return np.array([jaw]), 0.001

        env.mon.robot_floor_contacts = fake_contacts
        contacts.restart()
        for shift in moves:
            env.data.geom_xpos[jaw, :2] += shift
            contacts.observe_substep(env.data)
        facts = contacts.finish(env.data, True)
        assert facts.floor_drag_m == pytest.approx(CUBE_HALF)
        assert facts.floor_press_m == pytest.approx(0.001)
        assert floor != jaw
    finally:
        env.close()


def test_visited_state_resets_replay_the_policys_own_stage_entries(successful_trajectory) -> None:
    _, actions = successful_trajectory
    env = PureRLPickPlace20HzEnv(dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert not env.visited_state_resets  # evaluation never restarts from archived states
        env.visited_state_resets = True
        env.reset(seed=SCRIPTED_SEED)
        original = []
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(action)
            original.append((obs, reward, info["stage_idx"]))
            if terminated or truncated:
                break
        assert {1, 2, 4}.issubset(env.stage_archive)
        assert all(len(states) == 1 for states in env.stage_archive.values())  # first entry only

        first_lift = next(i for i, (_, _, stage) in enumerate(original) if stage == 2)
        obs, info = env._restore(2, env.stage_archive[2][0])
        assert info["reset_stage"] == "visited_stage_2" and info["stage_idx"] == 2
        np.testing.assert_array_equal(obs, original[first_lift][0])
        for (obs_ref, reward_ref, _), action in zip(original[first_lift + 1 :], actions[first_lift + 1 :]):
            obs, reward, terminated, truncated, info = env.step(action)
            assert reward == pytest.approx(reward_ref)
            np.testing.assert_allclose(obs, obs_ref)
        assert info["is_success"]
        # Restored episodes do not re-archive the stage they started from.
        assert len(env.stage_archive[2]) == 1

        starts = set()
        for _ in range(40):
            _, info = env.reset()
            starts.add(info["reset_stage"])
        assert "ready" in starts and any(s.startswith("visited_stage_") for s in starts)
    finally:
        env.close()


def test_antipodal_alignment_uses_cube_side_faces() -> None:
    from pure_rl.reward import antipodal_alignment

    yaw = np.radians(30.0)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    assert antipodal_alignment(rot[:, 0], rot) == pytest.approx(1.0)
    assert antipodal_alignment(-rot[:, 1], rot) == pytest.approx(1.0)  # either face pair, either sign
    assert antipodal_alignment(np.array([0.0, 0.0, 1.0]), rot) == pytest.approx(0.0)  # pinching top/bottom
    diagonal = (rot[:, 0] + rot[:, 1]) / np.sqrt(2.0)
    assert antipodal_alignment(diagonal, rot) == pytest.approx(0.0, abs=1e-12)  # across a cube diagonal
    half_way = rot @ np.array([np.cos(np.pi / 8), np.sin(np.pi / 8), 0.0])
    assert antipodal_alignment(half_way, rot) == pytest.approx(np.cos(np.pi / 4))


def test_ready_pose_is_clear_and_sees_the_cube_over_dev_seeds() -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        for seed in range(100, 130):
            _, info = env.reset(seed=seed)  # reset raises if the ready pose touches anything
            assert info["observation_visible"]
            assert env._jaw_mid()[2] > env._cube_pos()[2] + CUBE_HALF
    finally:
        env.close()
