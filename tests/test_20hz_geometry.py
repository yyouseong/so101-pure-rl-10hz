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
