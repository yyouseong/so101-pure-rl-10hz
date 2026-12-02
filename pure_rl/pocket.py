"""Find the deepest free cube placement in the open gripper's site frame."""

import mujoco
import numpy as np

from .action import READY_QPOS, ActionInterface
from .kinematics import SceneMonitor

# Search domain and resolution specified by the redesign's simulator search (metres).
U_BOUNDS = (-0.060, -0.030)
W_BOUNDS = (0.010, 0.020)
SEARCH_RESOLUTION_M = 0.00025


def place_cube_in_gripper(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    action: ActionInterface,
    scene: SceneMonitor,
    offset: np.ndarray,
) -> None:
    site = action.sid_eef
    rotation = data.site_xmat[site].copy()
    start = scene.cube_qadr
    data.qpos[start : start + 3] = data.site_xpos[site] + rotation.reshape(3, 3) @ offset
    mujoco.mju_mat2Quat(data.qpos[start + 3 : start + 7], rotation)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)


def cube_penetrates_robot(data: mujoco.MjData, action: ActionInterface, cube_gid: int) -> bool:
    for contact in data.contact:
        first, second = contact.geom
        if contact.dist < 0 and (
            (first == cube_gid and action.is_robot_geom[second])
            or (second == cube_gid and action.is_robot_geom[first])
        ):
            return True
    return False


def find_grip_reference(action: ActionInterface, scene: SceneMonitor) -> np.ndarray:
    model = action.model
    data = mujoco.MjData(model)
    data.qpos[action.qadr] = READY_QPOS
    data.qpos[action.qadr[-1]] = action.ranges[-1, 1]
    mujoco.mj_forward(model, data)
    u_lo, u_hi = U_BOUNDS
    w_lo, w_hi = W_BOUNDS
    us = np.linspace(u_lo, u_hi, round((u_hi - u_lo) / SEARCH_RESOLUTION_M) + 1)
    ws = np.linspace(w_lo, w_hi, round((w_hi - w_lo) / SEARCH_RESOLUTION_M) + 1)
    for u in us:
        for w in ws:
            offset = np.array([u, 0.0, w])
            place_cube_in_gripper(model, data, action, scene, offset)
            if not cube_penetrates_robot(data, action, scene.cube_gid):
                offset.setflags(write=False)
                return offset
    raise RuntimeError("No free cube placement in the grip reference search")
