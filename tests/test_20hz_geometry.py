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
        np.testing.assert_array_equal(env._latched_xy, info["latched_xy"])
        assert env._latched_yaw == info["latched_yaw"]

        x, y = np.mean(SPAWN_X), np.mean(SPAWN_Y)
        env._set_cube_pose(x, y, CUBE_CENTER_Z, 0.0)
        mujoco.mj_forward(env.model, env.data)
        env._update_vision()
        assert env.all_visible and env.n_visible == N_VISIBILITY_RAYS
        np.testing.assert_array_equal(env._latched_xy, [x, y])
        assert env._latched_yaw == 0.0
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
