"""Top-camera visibility and the last camera observation of the cube."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .kinematics import FACE_SIGNS, SPAWN_X, SPAWN_Y, cube_face

N_VISIBILITY_RAYS = 1 + len(FACE_SIGNS)  # Face centre and corners


@dataclass
class CubeObservation:
    """Retain the pose from the most recent unobstructed sample."""

    xy: np.ndarray = field(default_factory=lambda: np.array([np.mean(SPAWN_X), np.mean(SPAWN_Y)]))
    yaw: float = 0.0  # Midpoint of the TERM_PROJECT.pdf yaw range
    all_visible: bool = False

    def update(self, all_visible: bool, xy: np.ndarray, yaw: float) -> None:
        self.all_visible = all_visible
        if all_visible:
            self.xy = xy.copy()
            self.yaw = float(yaw)


def cube_top_visible(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, int]:
    """With current kinematics, raycast from top_view to five points on the cube's top face."""
    cube = model.body("object_cube").id
    cube_geom = model.geom("object_cube_geom").id
    camera = data.cam_xpos[model.camera("top_view").id]
    centre, corners = cube_face(data.xpos[cube], data.xmat[cube].reshape(3, 3), 1)
    groups = np.ones(mujoco.mjNGROUP, dtype=np.uint8)
    hit_geom = np.empty(1, dtype=np.int32)
    n_visible = 0
    for point in np.vstack([centre, corners]):
        ray = point - camera
        distance = np.linalg.norm(ray)
        hit = mujoco.mj_ray(model, data, camera, ray / distance, groups, 1, -1, hit_geom)
        blocked = hit_geom[0] != cube_geom and 0 <= hit < distance - 1e-6
        n_visible += int(not blocked)
    return n_visible == N_VISIBILITY_RAYS, n_visible
