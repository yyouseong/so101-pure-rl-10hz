"""Simulation geometry regressions for the 20 Hz environment."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from pure_rl.env import PureRLPickPlace20HzEnv
from pure_rl.kinematics import CUBE_CENTER_Z, SPAWN_X, SPAWN_Y
from pure_rl.vision import N_VISIBILITY_RAYS, cube_top_visible


def test_pose_updates_only_when_the_entire_cube_top_is_visible() -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        _, info = env.reset(seed=100)
        assert cube_top_visible(env.model, env.data) == (True, N_VISIBILITY_RAYS)

        # Put the cube under the ready gripperframe, then back in the PDF spawn area.
        x, y = env._tcp_gt()[:2]
        env._set_cube_pose(x, y, CUBE_CENTER_Z, 0.0)
        mujoco.mj_forward(env.model, env.data)
        visible, n_visible = cube_top_visible(env.model, env.data)
        assert not visible and 0 < n_visible < N_VISIBILITY_RAYS
        env._update_vision()
        np.testing.assert_array_equal(env.cube_observation.xy, info["observed_xy"])
        assert env.cube_observation.yaw == info["observed_yaw"]

        x, y = np.mean(SPAWN_X), np.mean(SPAWN_Y)
        env._set_cube_pose(x, y, CUBE_CENTER_Z, 0.0)
        mujoco.mj_forward(env.model, env.data)
        env._update_vision()
        assert env.all_visible and env.n_visible == N_VISIBILITY_RAYS
        np.testing.assert_array_equal(env.cube_observation.xy, [x, y])
        assert env.cube_observation.yaw == 0.0
    finally:
        env.close()


def test_grip_reference_is_free_and_half_a_millimetre_deeper_collides() -> None:
    from pure_rl.action import READY_QPOS
    from pure_rl.pocket import SEARCH_RESOLUTION_M, cube_penetrates_robot, place_cube_in_gripper

    env = PureRLPickPlace20HzEnv()
    try:
        model, action = env.model, env.action_interface
        data = mujoco.MjData(model)
        data.qpos[action.qadr] = READY_QPOS
        data.qpos[action.qadr[-1]] = action.ranges[-1, 1]
        mujoco.mj_forward(model, data)
        offset = env.grip_reference_offset
        place_cube_in_gripper(model, data, action, env.mon, offset)
        assert not cube_penetrates_robot(data, action, env.mon.cube_gid)
        # Two increments of the specified 0.25 mm search grid.
        deeper = offset - [2 * SEARCH_RESOLUTION_M, 0.0, 0.0]
        place_cube_in_gripper(model, data, action, env.mon, deeper)
        assert cube_penetrates_robot(data, action, env.mon.cube_gid)
    finally:
        env.close()


def test_latency_changes_observations_without_changing_control(monkeypatch) -> None:
    from pure_rl.action import FRAME_SKIP
    from pure_rl.env import DRConfig
    from pure_rl.latency import JOINT_STATE_PERIOD_S, VISION_PERIOD_S

    clean = PureRLPickPlace20HzEnv()
    delayed = PureRLPickPlace20HzEnv(dr_config=DRConfig.latency(), obs_mode="privileged")
    try:
        seed = 100
        clean.reset(seed=seed)
        _, info = delayed.reset(seed=seed)
        assert 0 < info["vision_latency_s"] <= VISION_PERIOD_S
        assert 0 < info["joint_latency_s"] <= JOINT_STATE_PERIOD_S
        np.testing.assert_array_equal(clean.data.qpos, delayed.data.qpos)

        joints, cube_xy = [delayed.get_q_meas()], [delayed._cube_pos()[:2]]
        step = mujoco.mj_step

        def record(model, data):
            step(model, data)
            if data is delayed.data:
                joints.append(delayed.get_q_meas())
                start = delayed.mon.cube_qadr
                cube_xy.append(data.qpos[start : start + 2].copy())

        monkeypatch.setattr(mujoco, "mj_step", record)
        # Give the cube an observable XY change during the test step.
        for env in (clean, delayed):
            env.data.qvel[env.mon.cube_dadr] = 0.1
        action = np.array([0, 0, 1, 0, 0, 1])
        clean.step(action)
        _, _, _, _, info = delayed.step(action)

        assert len(joints) == FRAME_SKIP + 1
        np.testing.assert_array_equal(delayed._q_obs, joints[delayed._joint_read_substep])
        np.testing.assert_array_equal(info["observed_xy"], cube_xy[delayed._vision_read_substep])
        assert not np.array_equal(delayed._q_obs, delayed.get_q_meas())
        assert not np.array_equal(info["observed_xy"], delayed._cube_pos()[:2])
        np.testing.assert_array_equal(delayed.q_target, clean.q_target)
        np.testing.assert_array_equal(delayed.data.qpos, clean.data.qpos)
        np.testing.assert_array_equal(delayed.data.ctrl, clean.data.ctrl)
    finally:
        clean.close()
        delayed.close()


def test_training_spawns_apply_pdf_tolerance_inside_task_area() -> None:
    from pure_rl.env import PLACEMENT_ERROR_M

    train = PureRLPickPlace20HzEnv(eval_mode=False)
    clean = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        for seed in range(100, 104):
            _, nominal = clean.reset(seed=seed)
            _, placed = train.reset(seed=seed)
            xy = np.array(placed["spawn_xy"])
            assert np.all(np.abs(xy - nominal["spawn_xy"]) <= PLACEMENT_ERROR_M)
            assert np.any(xy != nominal["spawn_xy"])
            assert SPAWN_X[0] <= xy[0] <= SPAWN_X[1] and SPAWN_Y[0] <= xy[1] <= SPAWN_Y[1]
            assert train.dr_config.enabled
    finally:
        train.close()
        clean.close()


def test_occluded_ready_spawn_uses_the_pdf_prior() -> None:
    from types import SimpleNamespace

    env = PureRLPickPlace20HzEnv()
    try:
        # The MuJoCo spawn-grid diagnostic found this valid pose blocks one corner ray.
        pose = iter((SPAWN_X[0], -0.010, np.deg2rad(25)))
        env._rng = SimpleNamespace(uniform=lambda *_bounds: next(pose))
        _, info = env.reset()
        assert info["n_visible"] == N_VISIBILITY_RAYS - 1
        assert not info["observation_visible"]
        np.testing.assert_array_equal(info["observed_xy"], [np.mean(SPAWN_X), np.mean(SPAWN_Y)])
        assert info["observed_yaw"] == 0.0
    finally:
        env.close()
