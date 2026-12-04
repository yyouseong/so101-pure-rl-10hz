"""Closed-loop physics trajectories exercising the redesigned reward."""

import mujoco
import numpy as np
import pytest
import yaml

from pure_rl.action import ACTION_SCALE_XYZ_M, DRIVER_MAX_VEL_RAD_S, FRAME_SKIP, MAX_JOINT_DELTA_RAD, READY_QPOS
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge, StepFacts
from pure_rl.kinematics import CUBE_HALF, SURFACE_Z, TARGET_XY
from pure_rl.real_controller import PureRLLoopbackBackend, PureRLRealController
from pure_rl.reward import (
    FAILURE_PENALTY, N_STAGES, SUCCESS_BONUS,
    PickPlacePotential, Potential, antipodal_alignment, ReleaseDisplacementMonitor, closeness, compute_step_reward,
    cube_between_jaws, jaw_wedge, pair_distance, side_face_distances,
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
                    assert info["release_displacement_m"] == pytest.approx(release_displacement_m)
                else:
                    assert info["release_displacement_m"] is None
                assert set(terms) == {"stage_level", "success", "failure"}
                assert reward >= 0.0  # no step reward below zero (reward v14)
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
        assert any(info["release_displacement_m"] for _, info in results[release_start:])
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


def test_scripted_trajectory_levels_and_return(successful_trajectory) -> None:
    success, _ = successful_trajectory
    assert success[-1][1]["reward_terms"]["success"] == SUCCESS_BONUS
    assert success[-1][1]["hold_steps"] == HOLD_STEPS_REQUIRED
    assert success[-1][1]["is_success"]
    stages = [info["stage_idx"] for _, info in success]
    assert stages[0] == 0 and {1, 2, 3}.issubset(stages)
    for (_, prev), (reward, info) in zip(success, success[1:]):
        if info["stage_idx"] > prev["stage_idx"]:
            assert info["phi"] > prev["phi"]
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        assert info["reward_terms"]["stage_level"] == pytest.approx(info["phi"])
    # Every state of a stage scores inside its own band, below every state of the next stage.
    assert all(
        info["stage_idx"] / N_STAGES <= info["phi"] < (info["stage_idx"] + 1) / N_STAGES for _, info in success
    )
    for stage in range(N_STAGES):
        assert Potential(stage, {"term": 0.0}).value == pytest.approx(stage / N_STAGES)
        assert Potential(stage, {"term": 1.0}).value == pytest.approx((stage + 1) / N_STAGES)
    # The two-jaw approach peaks on the last step before the cube centre is between the jaws.
    # (v21-fit names it fit_approach: the scripted gripper is open, so the fit factor is 1.)
    approach = [next(iter(info["potential_terms"].values())) for _, info in success if info["stage_idx"] == 0]
    first_close = next(i for i, (_, info) in enumerate(success) if info["stage_idx"] == 1)
    assert len(approach) == first_close and approach[-1] == max(approach) > 0.8
    # Simultaneous-contact substeps: 0 without a both-jaw step, at most the 25 physics substeps.
    for _, info in success:
        assert (info["both_jaw_substeps"] > 0) == info["both_jaws"]
        assert 0 <= info["airborne_grasp_substeps"] <= info["both_jaw_substeps"] <= FRAME_SKIP
        assert 0 <= info["enclosed_airborne_substeps"] <= info["enclosed_grasp_substeps"] <= info["both_jaw_substeps"]
        assert info["longest_enclosed_run"] <= info["enclosed_grasp_substeps"]
        if info["stage_idx"] == 2 and not info["has_lifted"]:
            # v21 (default): a pre-lift stage-2 grasp is a full-step same-sample enclosed hold.
            assert info["potential_terms"]["lifted"] == 0.0 and info["enclosed_grasp_substeps"] == FRAME_SKIP
        frac = info["both_jaw_substep_frac"]
        assert frac is None or 0.0 < frac <= 1.0
    for _, info in success:
        if "grasp_hold" in info["potential_terms"]:
            # v21: a partial-step same-sample hold, interpolated below the stage-2 level.
            assert info["potential_terms"]["grasp_hold"] == pytest.approx(info["enclosed_grasp_substeps"] / FRAME_SKIP)
            assert 0 < info["enclosed_grasp_substeps"] < FRAME_SKIP and info["phi"] < 2 / N_STAGES
        elif info["stage_idx"] == 1:
            closing, align = info["potential_terms"]["closing"], info["potential_terms"]["align"]
            assert 0.0 <= closing < 1.0 and 0.0 <= align <= 1.0
            assert info["phi"] == pytest.approx((1.0 + (closing + align) / 2) / N_STAGES)

    gamma = 0.99  # week11 config.yaml training.gamma
    success_return = sum(gamma**i * r for i, (r, _) in enumerate(success))
    for scenario in ("push", "hold"):
        failure = _scripted_episode(scenario)
        assert not any(info["is_success"] for _, info in failure)
        assert sum(gamma**i * r for i, (r, _) in enumerate(failure)) < success_return

    reward, terms = compute_step_reward(0.6, success=False, failed=True)
    assert terms["failure"] == -FAILURE_PENALTY
    assert reward == pytest.approx(0.6 - FAILURE_PENALTY)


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
            judge, both_jaws=True, between_jaws=True, cube=placed, pair_distance=lambda: 0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), grip=lower, n_visible=N_VISIBILITY_RAYS,
        )

        # Placement latches the closed grip angle; opening is measured from it.
        judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, all_visible=True, margin_mm=0))
        placing = potential.observe(
            judge, both_jaws=True, between_jaws=True, cube=placed, pair_distance=lambda: 0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), grip=lower, n_visible=N_VISIBILITY_RAYS,
        )
        assert placing.stage == 3 and placing.terms["opening"] == 0.0
        for _ in range(HOLD_STEPS_REQUIRED):
            judge.advance(StepFacts(cube_floor=True, robot_cube=True, all_visible=True, margin_mm=0))
            holding = potential.observe(
                judge, both_jaws=False, between_jaws=True, cube=placed, pair_distance=lambda: 0.0, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), grip=(lower + upper) / 2,
                n_visible=N_VISIBILITY_RAYS,
            )
            assert holding.stage == 3 and holding.terms["opening"] == pytest.approx(0.5)
            assert not judge.success
    finally:
        model.close()


def _observe(potential, judge, *, both_jaws=False, between_jaws=False, cube=np.zeros(3), distance=0.0, grip=0.0):
    return potential.observe(
        judge, both_jaws=both_jaws, between_jaws=between_jaws, cube=cube, pair_distance=lambda: distance,
        closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), grip=grip, n_visible=0,
    )


def test_carry_pays_the_lift_and_3d_closeness_and_resets_on_floor_contact_outside() -> None:
    # v19 rule: any both-jaw contact enters stage 2 (v20 adds the between-jaws condition, tested below).
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0, reward_version="v19")
    goal = potential.place_pose
    judge = PickPlaceJudge()
    start = goal + [-0.1, 0.0, 0.0]
    # Grasped on the floor: carry stage, but no score change until the cube leaves the floor.
    judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, margin_mm=-10.0))
    on_floor = _observe(potential, judge, both_jaws=True, cube=start)
    assert on_floor.stage == 2 and on_floor.terms == {"lifted": 0.0, "closeness": 0.0}
    # Lifted: the lift term, and closeness 1/2 at the lift distance (the reference).
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    lifted = _observe(potential, judge, both_jaws=True, cube=start + [0, 0, CUBE_HALF])
    assert lifted.terms["lifted"] == 1.0 and lifted.terms["closeness"] == pytest.approx(0.5)
    nearer = _observe(potential, judge, both_jaws=True, cube=goal + [0, 0, CUBE_HALF])
    assert nearer.value > lifted.value > on_floor.value
    # Touching the floor outside the target cancels the lift: back to the on-floor score.
    judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, floor_outside=True, margin_mm=-10.0))
    reset = _observe(potential, judge, both_jaws=True, cube=goal + [-0.05, 0, 0])
    assert not judge.lifted and reset.value == pytest.approx(on_floor.value)
    # The next lift takes a new reference distance.
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    relift = _observe(potential, judge, both_jaws=True, cube=goal + [-0.05, 0, CUBE_HALF])
    assert relift.terms["closeness"] == pytest.approx(0.5)
    assert potential.d_lift == pytest.approx(np.linalg.norm([-0.05, 0, CUBE_HALF]))


def test_step_reward_is_the_level_and_never_negative() -> None:
    for level in (0.0, 0.3, 0.99):
        reward, _ = compute_step_reward(level, success=False, failed=False)
        assert reward == pytest.approx(level) and reward >= 0.0
    # Success must beat staying just below it forever: the best stream left is below 1 / (1 - gamma).
    gamma = 0.99  # week11 config.yaml training.gamma
    assert SUCCESS_BONUS >= 1.0 / (1.0 - gamma)


def test_release_displacement_is_measured_after_a_lifted_placement_when_the_jaws_do_not_hold() -> None:
    judge = PickPlaceJudge()
    placed = np.r_[TARGET_XY, SURFACE_Z + CUBE_HALF]
    monitor = ReleaseDisplacementMonitor(placed - [CUBE_HALF, 0.0, 0.0])

    # Pushed into the target without a lift: never measured.
    judge.advance(StepFacts(cube_floor=True, robot_cube=True, margin_mm=0.0))
    monitor.observe(judge, cube=placed, both_jaws=False)
    assert not monitor.has_placed and monitor.release_displacement_m is None

    # Lift, then place: repositioning with both jaws is not counted, an open-jaw shove is.
    judge.advance(StepFacts(both_jaws=True, cube_floor=False, robot_cube=True))
    monitor.observe(judge, cube=placed + [0.0, 0.0, CUBE_HALF], both_jaws=True)
    judge.advance(StepFacts(both_jaws=True, cube_floor=True, robot_cube=True, margin_mm=0.0))
    monitor.observe(judge, cube=placed, both_jaws=True)
    assert monitor.has_placed and monitor.release_displacement_m is None
    monitor.observe(judge, cube=placed + [0.0, CUBE_HALF, 0.0], both_jaws=True)
    judge.advance(StepFacts(cube_floor=True, robot_cube=True, margin_mm=0.0))
    monitor.observe(judge, cube=placed, both_jaws=False)
    assert monitor.release_displacement_m == pytest.approx(CUBE_HALF)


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
    clean, clean_terms = compute_step_reward(0.9, success=True, failed=False)
    touched, touched_terms = compute_step_reward(0.9, success=True, failed=False, floor_touched=True)
    assert clean_terms["success"] == SUCCESS_BONUS and touched_terms["success"] == 0.0
    assert clean - touched == pytest.approx(SUCCESS_BONUS)
    assert touched_terms["stage_level"] == clean_terms["stage_level"]


def test_close_stage_pays_closing_with_the_cube_between_the_jaws_only() -> None:
    judge = PickPlaceJudge()
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0, reward_version="v19")
    assert _observe(potential, judge, between_jaws=True, grip=1.0).terms["closing"] == pytest.approx(0.0)
    half = _observe(potential, judge, between_jaws=True, grip=0.0)
    assert half.stage == 1 and half.terms["closing"] == pytest.approx(0.5)
    assert _observe(potential, judge, between_jaws=True, grip=-1.0).terms["closing"] < 1.0
    tight = _observe(potential, judge, between_jaws=True, grip=-0.9)
    # Closing with the cube outside the jaws is still the approach stage.
    assert _observe(potential, judge, between_jaws=False, distance=0.05, grip=-1.0).stage == 0
    # Both jaws on the cube: the carry stage scores above any closing state.
    grasped = _observe(potential, judge, both_jaws=True, between_jaws=True, grip=0.0)
    assert grasped.stage == 2 and grasped.value > tight.value


# Jaw wedge in the xy plane: hinge at the origin, fixed-jaw site on +x, moving-jaw site on +y.
PIVOT, GF, TIP = np.zeros(3), np.array([0.06, 0.0, 0.0]), np.array([0.0, 0.06, 0.0])


def test_jaw_wedge_distance_is_the_out_of_plane_offset_inside_and_the_edge_distance_outside() -> None:
    assert jaw_wedge(PIVOT, GF, TIP, np.array([0.02, 0.02, 0.0])) == (pytest.approx(0.0), True, pytest.approx(0.0))
    assert jaw_wedge(PIVOT, GF, TIP, np.array([0.02, 0.02, 0.01]))[0] == pytest.approx(0.01)
    # Beyond the tips (outside the hypotenuse): the distance to that edge.
    distance, inside, _ = jaw_wedge(PIVOT, GF, TIP, np.array([0.04, 0.04, 0.0]))
    assert not inside and distance == pytest.approx(np.hypot(0.01, 0.01))
    # Closed jaws (degenerate wedge): nothing is inside.
    assert not jaw_wedge(PIVOT, GF, GF, np.array([0.03, 0.0, 0.0]))[1]


def test_cube_between_jaws_needs_the_wedge_to_cut_the_cube() -> None:
    assert cube_between_jaws(PIVOT, GF, TIP, np.array([0.02, 0.02, 0.0]))
    assert cube_between_jaws(PIVOT, GF, TIP, np.array([0.02, 0.02, CUBE_HALF * 0.99]))
    assert not cube_between_jaws(PIVOT, GF, TIP, np.array([0.02, 0.02, CUBE_HALF * 1.01]))
    assert not cube_between_jaws(PIVOT, GF, TIP, np.array([0.04, 0.04, 0.0]))  # beyond the tips
    assert not cube_between_jaws(PIVOT, GF, TIP, np.array([-0.001, 0.02, 0.0]))  # behind the fixed jaw


def test_approach_keeps_pointing_at_the_cube_and_stays_positive() -> None:
    judge = PickPlaceJudge()
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0)

    def at(distance):
        return _observe(potential, judge, distance=distance)

    assert at(0.0).terms["approach"] == pytest.approx(1.0)
    assert at(0.1).terms["approach"] == pytest.approx(0.5)
    assert at(0.2).terms["approach"] == pytest.approx(closeness(0.2, 0.1)) == pytest.approx(1 / 3)
    assert 0.0 < at(0.3).value < at(0.2).value < at(0.1).value < at(0.0).value <= 1.0 / N_STAGES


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
        assert {1, 2, 3}.issubset(env.stage_archive)
        assert all(len(states) == 1 for states in env.stage_archive.values())  # first entry only

        saved_state = env.stage_archive[2][0]
        saved_step = saved_state[1]["judge"].n_steps - 1
        e_pair0 = env._potential.d0
        env.reset(seed=SCRIPTED_SEED + 1, options={"reset_stage": "ready"})
        assert env._potential.d0 != e_pair0
        obs, info = env._restore(2, saved_state)
        # The restored episode keeps the approach scale measured at its own ready pose (B8).
        assert env._potential.d0 == e_pair0
        assert info["reset_stage"] == "visited_stage_2" and info["stage_idx"] == 2
        np.testing.assert_array_equal(obs, original[saved_step][0])
        for (obs_ref, reward_ref, _), action in zip(original[saved_step + 1 :], actions[saved_step + 1 :]):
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


def test_training_archive_waits_for_a_grasp_at_the_saved_pose(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=False, dr_config=DRConfig.clean(), visited_state_resets=True)
    try:
        env.reset(seed=SCRIPTED_SEED, options={"reset_stage": "ready"})
        # The archive rule is about a one-sample touch scoring stage 2, which v19 allows at the ready pose.
        env.reward_version = env._potential.reward_version = "v19"
        scene_contacts = env.mon.contacts
        for keep_at_boundary in (False, True):
            samples = iter(range(FRAME_SKIP + 1))

            def contacts(data):
                sample = next(samples)
                both = sample == 0 or (keep_at_boundary and sample == FRAME_SKIP)
                return scene_contacts(data) | dict(fixed=both, moving=both, robot_cube=both, cube_floor=True)

            monkeypatch.setattr(env.mon, "contacts", contacts)
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            assert not terminated and not truncated and info["stage_idx"] == 2
            assert info["both_jaw_substeps"] == 1
            assert (2 in env.stage_archive) == keep_at_boundary
        archived = env.stage_archive[2][0][1]
        assert archived["_reached_grasp"] and archived["_max_stage"] == 2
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


@pytest.mark.parametrize(("version", "lift_term"), [("v18", 0.0), ("v19", 1 / FRAME_SKIP)])
def test_partial_lift_requires_two_jaws_and_no_floor_in_the_same_sample(monkeypatch, tmp_path, version, lift_term) -> None:
    settings = load_config()
    settings["reward_version"] = version
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings))
    env = PureRLPickPlace20HzEnv(config_path=config)
    try:
        env.reset(seed=SCRIPTED_SEED)
        contacts = env.mon.contacts
        samples = iter([(True, True), (False, False), (True, False)])

        def sample(data):
            both_jaws, on_floor = next(samples, (False, True))
            return contacts(data) | dict(fixed=True, moving=both_jaws, cube_floor=on_floor, robot_cube=True)

        monkeypatch.setattr(env.mon, "contacts", sample)
        _, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated and not truncated and info["stage_idx"] == 2
        assert not info["reached_lift"] and not info["is_success"]
        assert info["airborne_grasp_substeps"] == 1
        assert info["both_jaw_substeps"] == 2
        assert info["potential_terms"] == {"lifted": lift_term, "closeness": 0.0}
        assert reward == pytest.approx((2 + lift_term / 2) / N_STAGES)
    finally:
        env.close()


HALF = np.full(3, CUBE_HALF)


def _jaw_pad(centre, normal_axis: int) -> np.ndarray:
    """Synthetic jaw: a 10 x 10 mm grid of points around ``centre`` in the plane normal to an axis."""
    grid = np.linspace(-0.005, 0.005, 5)
    a, b = [ax for ax in range(3) if ax != normal_axis]
    pts = np.zeros((25, 3))
    pts[:, a], pts[:, b] = np.repeat(grid, 5), np.tile(grid, 5)
    return pts + centre


def test_pair_distance_is_set_by_the_farther_jaw_and_needs_opposite_faces() -> None:
    gap = 0.002
    beside_plus = _jaw_pad([CUBE_HALF + gap, 0, 0], 0)
    beside_minus = _jaw_pad([-CUBE_HALF - gap, 0, 0], 0)
    fixed, moving = side_face_distances(beside_plus, HALF), side_face_distances(beside_minus, HALF)
    assert fixed[0, 0] == pytest.approx(gap) and moving[0, 1] == pytest.approx(gap)
    assert pair_distance(fixed, moving) == pytest.approx(gap)
    # One jaw close, the other 40 mm out: the far jaw decides.
    far = side_face_distances(_jaw_pad([-CUBE_HALF - 0.04, 0, 0], 0), HALF)
    assert pair_distance(fixed, far) == pytest.approx(0.04)
    # Both jaws beside the SAME face is no grasp: the best pair is then the neighbouring faces,
    # reached only past the cube's corner (sqrt(2^2 + 7.5^2) mm for this 10 mm pad).
    assert pair_distance(fixed, fixed) == pytest.approx(np.hypot(gap, CUBE_HALF - 0.005))


def test_pair_distance_is_the_same_for_a_cube_turned_90_degrees() -> None:
    rng = np.random.default_rng(3)
    fixed_pts, moving_pts = rng.normal(0, 0.03, (40, 3)), rng.normal(0, 0.03, (40, 3))
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    base = pair_distance(side_face_distances(fixed_pts, HALF), side_face_distances(moving_pts, HALF))
    turned = pair_distance(side_face_distances(fixed_pts @ turn.T, HALF), side_face_distances(moving_pts @ turn.T, HALF))
    assert turned == pytest.approx(base)


def test_jaws_pressed_on_the_top_face_do_not_score_as_a_side_grasp() -> None:
    inset = 0.002
    on_top_plus = _jaw_pad([CUBE_HALF - 0.005 - inset, 0, CUBE_HALF + 0.0005], 2)
    on_top_minus = _jaw_pad([-CUBE_HALF + 0.005 + inset, 0, CUBE_HALF + 0.0005], 2)
    # Without the top-face rule these points are ~2 mm from the side faces' top edges.
    assert np.all(np.isinf(side_face_distances(on_top_plus, HALF)))
    assert pair_distance(side_face_distances(on_top_plus, HALF), side_face_distances(on_top_minus, HALF)) == np.inf
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0)
    assert _observe(potential, PickPlaceJudge(), distance=np.inf).terms["approach"] == 0.0
    # Jaws hanging past the edges, beside the faces, still count.
    beside = _jaw_pad([CUBE_HALF + inset, 0, CUBE_HALF], 0)
    assert side_face_distances(beside, HALF)[0, 0] == pytest.approx(inset)


def test_env_pair_distance_matches_every_jaw_vertex_and_cube_symmetry() -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=False)
    try:
        model, data, mon = env.model, env.data, env.mon
        centre_of = lambda: (data.geom_xpos[mon.cube_gid], data.geom_xmat[mon.cube_gid].reshape(3, 3))

        def brute():
            centre, rot = centre_of()
            out = []
            for mask in (mon.is_fixed_jaw, mon.is_moving_jaw):
                pts = []
                for g in np.flatnonzero(mask):
                    mid = model.geom_dataid[g]
                    v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                    pts.append(data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T)
                out.append(side_face_distances((np.concatenate(pts) - centre) @ rot, model.geom_size[mon.cube_gid]))
            return out

        rng = np.random.default_rng(5)
        for seed in (101, 102, 103):
            env.reset(seed=seed)
            assert np.isfinite(env._potential.d0) and env._potential.d0 == env._pair_distance()
            for _ in range(15):
                env.step(rng.uniform(-1, 1, 6))
                for fast, slow in zip(env._jaw_faces(data), brute()):
                    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12)
            # Turning the cube by 90 deg about its vertical axis leaves e_pair unchanged.
            before = env._pair_distance()
            q = data.qpos[mon.cube_qadr + 3 : mon.cube_qadr + 7].copy()
            turn = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
            mujoco.mju_mulQuat(data.qpos[mon.cube_qadr + 3 : mon.cube_qadr + 7], q, turn)
            mujoco.mj_kinematics(model, data)
            assert env._pair_distance() == pytest.approx(before, abs=1e-9)
    finally:
        env.close()


def test_stage_zero_needs_open_jaws_around_the_cube() -> None:
    """v18: v16 parked closed ~20 mm from the cube; v17 (mean of the terms) opened at once and hovered
    far above it. The product scores only open jaws that are also close."""
    judge = PickPlaceJudge()
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0, reward_version="v18")
    closed_near = _observe(potential, judge, distance=0.0, grip=-1.0)
    open_far = _observe(potential, judge, distance=0.3, grip=1.0)
    open_near = _observe(potential, judge, distance=0.01, grip=1.0)
    assert set(closed_near.terms) == {"open_approach"}
    assert closed_near.terms["open_approach"] == 0.0
    assert open_far.terms["open_approach"] == pytest.approx(closeness(0.3, 0.1))
    # Both halves are needed: halving either the opening or the closeness halves the score.
    half_open = _observe(potential, judge, distance=0.01, grip=0.0)
    assert half_open.terms["open_approach"] == pytest.approx(open_near.terms["open_approach"] / 2)
    assert closed_near.value < open_far.value < open_near.value < 1.0 / N_STAGES



def _observe_v20(version="v20", *, both_jaws=False, between_jaws=False, fraction=0.0, grip=0.0, distance=0.05, gap=0.04):
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0, reward_version=version)
    return potential.observe(
        PickPlaceJudge(), both_jaws=both_jaws, between_jaws=between_jaws, cube=np.zeros(3),
        pair_distance=lambda: distance, closing_axis=np.array([1.0, 0, 0]), cube_rot=np.eye(3), grip=grip,
        n_visible=0, both_jaw_fraction=fraction, jaw_gap=gap,
    )


def test_v20_counts_a_grasp_only_with_the_cube_between_the_jaws() -> None:
    """v16ph reached its 'grasps' with closed jaws pressed on the outside of the cube."""
    outside = _observe_v20(both_jaws=True, between_jaws=False, fraction=1.0, grip=-1.0)
    no_contact = _observe_v20(both_jaws=False, between_jaws=False, grip=-1.0)
    assert outside.stage == 0 and outside == no_contact
    # Inside the jaws: 0, 1 and 25 simultaneous substeps score in that order (docs/NEXT_RUN.md check 1).
    before = _observe_v20(between_jaws=True, grip=-0.5)
    zero = _observe_v20(both_jaws=True, between_jaws=True, fraction=0.0, grip=-0.5)
    one = _observe_v20(both_jaws=True, between_jaws=True, fraction=1 / FRAME_SKIP, grip=-0.5)
    full = _observe_v20(both_jaws=True, between_jaws=True, fraction=1.0, grip=-0.5)
    assert zero.value == pytest.approx(before.value)
    assert before.value < one.value < full.value == pytest.approx(2 / N_STAGES)
    assert full.stage == 2 and one.stage == 1
    # L = L_before + f (L_grasp - L_before)
    f = 7 / FRAME_SKIP
    mid = _observe_v20(both_jaws=True, between_jaws=True, fraction=f, grip=-0.5)
    assert mid.value == pytest.approx(before.value + f * (2 / N_STAGES - before.value))
    assert 1 / N_STAGES <= mid.value < 2 / N_STAGES
    # v19 keeps paying an outside contact as a grasp: the exploit v20 removes.
    assert _observe_v20("v19", both_jaws=True, between_jaws=False, grip=-1.0).stage == 2


def test_v20_fit_pays_opening_only_until_the_cube_fits_between_the_tips() -> None:
    closed = _observe_v20("v20-fit", grip=-1.0, gap=0.0056)
    fits = _observe_v20("v20-fit", grip=0.0, gap=2 * CUBE_HALF)
    wide = _observe_v20("v20-fit", grip=1.0, gap=0.136)
    assert closed.terms["fit_approach"] == pytest.approx(closeness(0.05, 0.1) * 0.0056 / (2 * CUBE_HALF))
    assert fits.terms["fit_approach"] == pytest.approx(closeness(0.05, 0.1)) == wide.terms["fit_approach"]
    # v20 itself keeps the v16 approach in stage 0.
    assert _observe_v20("v20", grip=-1.0, gap=0.0056).terms == {"approach": pytest.approx(closeness(0.05, 0.1))}



def _observe_v21(version="v21", *, both_jaws=True, between_jaws=False, enclosed=0.0, grip=-0.5, distance=0.05,
                  gap=0.0056, axis=(1.0, 0.0, 0.0)):
    potential = PickPlacePotential(0.1, SURFACE_Z, 1.0, -1.0, reward_version=version)
    return potential.observe(
        PickPlaceJudge(), both_jaws=both_jaws, between_jaws=between_jaws, cube=np.zeros(3),
        pair_distance=lambda: distance, closing_axis=np.array(axis, dtype=float), cube_rot=np.eye(3), grip=grip,
        n_visible=0, both_jaw_fraction=1.0, enclosed_fraction=enclosed, jaw_gap=gap,
    )


@pytest.mark.parametrize("version", ["v21", "v21-fit", "v21-fit-align"])
def test_v21_counts_only_samples_with_contact_and_enclosure_together(version) -> None:
    # Both jaws touched in every sample (v20's f = 1) but never with the cube in the wedge: no grasp.
    for between in (False, True):
        assert _observe_v21(version, between_jaws=between, enclosed=0.0) == _observe_v21(
            version, both_jaws=False, between_jaws=between, enclosed=0.0)
    # Interpolation from the level without the contact, in the order 0 < 1 < 25 samples.
    for between in (False, True):
        before = _observe_v21(version, both_jaws=False, between_jaws=between).value
        one = _observe_v21(version, between_jaws=between, enclosed=1 / FRAME_SKIP)
        f = 9 / FRAME_SKIP
        mid = _observe_v21(version, between_jaws=between, enclosed=f)
        full = _observe_v21(version, between_jaws=between, enclosed=1.0)
        assert before < one.value < mid.value < full.value == pytest.approx(2 / N_STAGES)
        assert mid.value == pytest.approx(before + f * (2 / N_STAGES - before))
        assert full.stage == 2
        for p in (one, mid):
            # The label is the band the interpolated level lies in.
            assert p.stage / N_STAGES <= p.value < (p.stage + 1) / N_STAGES and p.stage <= 1


def test_v21_fit_stage0_pays_opening_only_until_the_cube_fits() -> None:
    """v21 3M pressed the cube with closed jaws (5.6 mm tip gap); v21-fit scales stage 0 by the gap
    over the PDF cube width, saturating once the cube fits (no pay for opening wider, unlike v18)."""
    approach = closeness(0.05, 0.1)
    closed = _observe_v21("v21-fit", both_jaws=False, grip=-1.0, gap=0.0056)
    fits = _observe_v21("v21-fit", both_jaws=False, grip=0.0, gap=2 * CUBE_HALF)
    wide = _observe_v21("v21-fit", both_jaws=False, grip=1.0, gap=0.136)
    assert closed.stage == fits.stage == wide.stage == 0
    assert closed.terms == {"fit_approach": pytest.approx(approach * 0.0056 / (2 * CUBE_HALF))}
    assert fits.terms == wide.terms == {"fit_approach": pytest.approx(approach)}
    assert closed.value < fits.value == pytest.approx(wide.value)
    # Pressing the outside with closed jaws (no same-sample enclosure) scores as the closed stage 0.
    assert _observe_v21("v21-fit", grip=-1.0, gap=0.0056, enclosed=0.0) == closed
    # v21 keeps the v16 approach whatever the gap.
    assert _observe_v21("v21", both_jaws=False, gap=0.0056).terms == {"approach": pytest.approx(approach)}
    # Stage 1 and the hold interpolation from it do not depend on the gap.
    for gap in (0.0056, 0.136):
        assert _observe_v21("v21-fit", between_jaws=True, enclosed=0.4, gap=gap) == _observe_v21(
            "v21", between_jaws=True, enclosed=0.4, gap=gap)
    # The hold interpolation in stage 0 starts from the fit-scaled level.
    f = 9 / FRAME_SKIP
    mid = _observe_v21("v21-fit", enclosed=f, gap=0.0056)
    assert mid.value == pytest.approx(closed.value + f * (2 / N_STAGES - closed.value))


def test_v21_fit_align_stage0_slopes_toward_a_horizontal_axis_facing_a_side_face() -> None:
    """v21-fit hovered with the closing axis tilted (moving jaw hanging low); v21-fit-align multiplies
    the v21-fit stage 0 by cos^2 of the axis angle to the nearest side-face normal."""
    fit_only = _observe_v21("v21-fit", both_jaws=False, gap=2 * CUBE_HALF)
    value = lambda axis, gap=2 * CUBE_HALF: _observe_v21(
        "v21-fit-align", both_jaws=False, gap=gap, axis=axis).terms["aligned_fit_approach"]
    tilt = lambda deg: (np.cos(np.radians(deg)), 0.0, np.sin(np.radians(deg)))
    # On a face normal it equals v21-fit; it falls monotonically as the axis tilts toward vertical ...
    assert value((1.0, 0.0, 0.0)) == pytest.approx(fit_only.terms["fit_approach"])
    tilts = [value(tilt(d)) for d in (0, 15, 33, 60, 89)]
    assert all(a > b > 0.0 for a, b in zip(tilts, tilts[1:]))
    assert value((0.0, 0.0, 1.0)) == 0.0
    # ... and as the yaw turns from a face normal to the diagonal (1/2 there, not 0 as the clipped align).
    yaw = lambda deg: (np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0)
    yaws = [value(yaw(d)) for d in (0, 20, 45)]
    assert yaws[0] > yaws[1] > yaws[2] == pytest.approx(yaws[0] / 2)
    assert value(yaw(90)) == pytest.approx(yaws[0]) and value((-1.0, 0.0, 0.0)) == pytest.approx(yaws[0])
    # Where the clipped stage-1 align is flat at 0 (tilt > 45 deg) the factor still has a slope.
    assert antipodal_alignment(np.array(tilt(50)), np.eye(3)) == 0.0 == antipodal_alignment(np.array(tilt(70)), np.eye(3))
    assert value(tilt(50)) > value(tilt(70)) > 0.0
    # The fit factor still applies (closed jaws score less), and stage 1 is unchanged.
    assert value((1.0, 0.0, 0.0), gap=0.0056) == pytest.approx(value((1.0, 0.0, 0.0)) * 0.0056 / (2 * CUBE_HALF))
    for axis in ((1.0, 0.0, 0.0), tilt(60)):
        assert _observe_v21("v21-fit-align", between_jaws=True, enclosed=0.4, axis=axis) == _observe_v21(
            "v21", between_jaws=True, enclosed=0.4, axis=axis)
    # v21-fit is unchanged by the axis.
    assert _observe_v21("v21-fit", both_jaws=False, gap=2 * CUBE_HALF, axis=tilt(60)) == fit_only


def test_same_sample_counters_pair_each_contact_with_its_own_pose(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        env.reset(seed=SCRIPTED_SEED)
        scene_contacts = env.mon.contacts
        contact_at = {0, 1, 2, 5, 6, 7}
        wedge_at = {1, 2, 3, 6, 7, 8}
        counter = iter(range(10 * FRAME_SKIP))
        current = {"i": -1}

        def contacts(data):
            current["i"] = next(counter)
            both = current["i"] in contact_at
            return scene_contacts(data) | dict(fixed=both, moving=both, robot_cube=both, cube_floor=current["i"] != 7)

        monkeypatch.setattr(env.mon, "contacts", contacts)
        monkeypatch.setattr(env.mon, "cube_between_jaws", lambda data: current["i"] in wedge_at)
        _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated and not truncated
        assert info["both_jaw_substeps"] == 6
        assert info["enclosed_grasp_substeps"] == 4  # samples 1, 2, 6, 7
        assert info["enclosed_airborne_substeps"] == 1  # sample 7
        assert info["longest_enclosed_run"] == 2
        assert info["reached_same_sample_enclosed_grasp"]
    finally:
        env.close()


@pytest.mark.parametrize("version", ["v21", "v21-fit", "v21-fit-align"])
def test_v21_archive_needs_the_cube_in_the_wedge_at_the_saved_pose(monkeypatch, tmp_path, version) -> None:
    settings = load_config()
    settings["reward_version"] = version
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings))
    env = PureRLPickPlace20HzEnv(config_path=config, eval_mode=False, dr_config=DRConfig.clean(),
                                 visited_state_resets=True)
    try:
        assert env.reward_version == version
        env.reset(seed=SCRIPTED_SEED, options={"reset_stage": "ready"})
        scene_contacts = env.mon.contacts
        monkeypatch.setattr(env.mon, "contacts", lambda data: scene_contacts(data) | dict(
            fixed=True, moving=True, robot_cube=True, cube_floor=True))
        for wedge_at_saved_pose in (False, True):
            calls = iter(range(FRAME_SKIP + 1))
            # Enclosed in all 25 samples; the extra call is the archive check at the step-end pose.
            monkeypatch.setattr(env.mon, "cube_between_jaws",
                                lambda data: next(calls) < FRAME_SKIP or wedge_at_saved_pose)
            _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
            assert info["stage_idx"] == 2 and info["enclosed_grasp_substeps"] == FRAME_SKIP
            assert (2 in env.stage_archive) == wedge_at_saved_pose
    finally:
        env.close()
