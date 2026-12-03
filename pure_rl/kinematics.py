"""Geometry and contact queries for the SO-101 scene."""

from __future__ import annotations

from itertools import product

import mujoco
import numpy as np

SURFACE_Z = -0.0048495945  # physicai_arm.xml floor centre z + floor half-height
CUBE_HALF = 0.0125  # TERM_PROJECT.pdf and pick_place_scene.xml object_cube_geom
CUBE_CENTER_Z = SURFACE_Z + CUBE_HALF + 0.0005
TARGET_XY = np.array([0.390, 0.000], dtype=np.float64)  # TERM_PROJECT.pdf
TARGET_HALF = 0.025  # 50 x 50 mm Advanced target square
SPAWN_X = (0.270, 0.330)  # TERM_PROJECT.pdf
SPAWN_Y = (-0.060, 0.060)  # TERM_PROJECT.pdf
CUBE_X = (0.14, 0.41)  # week11 config.yaml task.workspace.cube_x
CUBE_Y = (-0.13, 0.13)  # week11 config.yaml task.workspace.cube_y

# The four combinations of the two in-plane signs give the square's corners.
FACE_SIGNS = np.array(list(product((-1, 1), repeat=2)))


def cube_face(centre: np.ndarray, rotation: np.ndarray, vertical_sign: int) -> tuple[np.ndarray, np.ndarray]:
    """Centre and corners of the face with its outward normal closest to vertical."""
    normal_axis = int(np.argmax(np.abs(rotation[2])))
    direction = vertical_sign * np.copysign(1.0, rotation[2, normal_axis])
    face_centre = centre + direction * CUBE_HALF * rotation[:, normal_axis]
    in_plane = rotation[:, np.arange(rotation.shape[1]) != normal_axis]
    return face_centre, face_centre + (FACE_SIGNS * CUBE_HALF) @ in_plane.T


def yaw_mod_90(yaw_rad: float) -> float:
    """Fold cube yaw into [-pi/4, +pi/4] ([-45, +45] deg) via 4-fold symmetry."""
    return float(((yaw_rad + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi)


class SceneMonitor:
    """Exact contact, geometry, monitor-clearance, and TERM_PROJECT Advanced success evaluator."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.cube_gid = int(model.geom("object_cube_geom").id)
        self.cube_bid = int(model.body("object_cube").id)
        self.floor_gid = int(model.geom("floor").id)
        self.monitor_gid = int(model.geom("monitor_collision").id)
        self.sid_tcp = int(model.site("gripperframe").id)
        cube_jid = int(model.joint("object_cube_free").id)
        self.cube_qadr = int(model.jnt_qposadr[cube_jid])
        self.cube_dadr = int(model.jnt_dofadr[cube_jid])

        base_bid = int(model.body("base").id)
        root_of_geom = model.body_rootid[model.geom_bodyid]
        self.is_robot = root_of_geom == base_bid
        names = [model.geom(g).name or "" for g in range(model.ngeom)]
        self.is_fixed_jaw = np.array([n.startswith("fixed_jaw_collision") for n in names])
        self.is_moving_jaw = np.array([n.startswith("moving_jaw_collision") for n in names])
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.is_env_obstacle = collidable & ~self.is_robot & (model.geom_bodyid != self.cube_bid)

        robot_col_gids = [
            g
            for g in range(model.ngeom)
            if self.is_robot[g] and model.geom_group[g] == 3 and model.geom_bodyid[g] != base_bid
        ]
        dirs = np.array(
            [
                [dx, dy, dz]
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if not (dx == 0 and dy == 0 and dz == 0)
            ],
            dtype=np.float64,
        )
        body_pts_map: dict[int, list[np.ndarray]] = {}
        for g in robot_col_gids:
            bid = int(model.geom_bodyid[g])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(model.geom_dataid[g])
                vadr = int(model.mesh_vertadr[mid])
                vnum = int(model.mesh_vertnum[mid])
                verts = model.mesh_vert[vadr : vadr + vnum]
                gmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(gmat, model.geom_quat[g])
                pts_b = verts @ gmat.reshape(3, 3).T + model.geom_pos[g]
                idx = np.unique(np.argmax(pts_b @ dirs.T, axis=0))
                body_pts_map.setdefault(bid, []).append(pts_b[idx])
        self._body_local_pts: list[tuple[int, np.ndarray]] = [
            (bid, np.vstack(plist)) for bid, plist in body_pts_map.items()
        ]

        d0 = mujoco.MjData(model)
        mujoco.mj_forward(model, d0)
        mon_pos = d0.geom_xpos[self.monitor_gid].copy()
        mon_sz = model.geom_size[self.monitor_gid].copy()
        self._mon_min = mon_pos - mon_sz
        self._mon_max = mon_pos + mon_sz

    def contacts(self, data: mujoco.MjData) -> dict[str, bool]:
        n = int(data.ncon)
        out = {
            "fixed": False,
            "moving": False,
            "robot_cube": False,
            "cube_floor": False,
            "robot_floor": False,
            "robot_obstacle": False,
            "monitor_hit": False,
            # robot <-> obstacle other than floor/monitor (reward-only split; ``robot_obstacle``
            # keeps covering ALL robot<->obstacle contacts for the strict collision metrics).
            "other_obstacle": False,
        }
        if n == 0:
            return out
        g = data.contact.geom[:n]
        g0, g1 = g[:, 0], g[:, 1]

        c0 = g0 == self.cube_gid
        c1 = g1 == self.cube_gid
        if c0.any() or c1.any():
            other = np.concatenate([g1[c0], g0[c1]])
            out["fixed"] = bool(np.any(self.is_fixed_jaw[other]))
            out["moving"] = bool(np.any(self.is_moving_jaw[other]))
            out["robot_cube"] = bool(np.any(self.is_robot[other]))
            out["cube_floor"] = bool(np.any(other == self.floor_gid))

        r0_o1 = self.is_robot[g0] & self.is_env_obstacle[g1]
        r1_o0 = self.is_robot[g1] & self.is_env_obstacle[g0]
        if r0_o1.any() or r1_o0.any():
            out["robot_obstacle"] = True
            obs = np.concatenate([g1[r0_o1], g0[r1_o0]])
            out["robot_floor"] = bool(np.any(obs == self.floor_gid))
            out["monitor_hit"] = bool(np.any(obs == self.monitor_gid))
            out["other_obstacle"] = bool(
                np.any((obs != self.floor_gid) & (obs != self.monitor_gid))
            )
        return out

    def robot_floor_contacts(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        """Robot geoms touching the floor (board) and the deepest penetration (m, >= 0)."""
        n = int(data.ncon)
        if n == 0:
            return np.zeros(0, dtype=np.int64), 0.0
        g = data.contact.geom[:n]
        g0, g1 = g[:, 0], g[:, 1]
        r0 = self.is_robot[g0] & (g1 == self.floor_gid)
        r1 = self.is_robot[g1] & (g0 == self.floor_gid)
        hit = r0 | r1
        if not hit.any():
            return np.zeros(0, dtype=np.int64), 0.0
        geoms = np.unique(np.concatenate([g0[r0], g1[r1]]))
        penetration = float(max(0.0, -float(np.min(data.contact.dist[:n][hit]))))
        return geoms, penetration

    def cube_corners(self, data: mujoco.MjData) -> np.ndarray:
        center = data.geom_xpos[self.cube_gid]
        rot = data.geom_xmat[self.cube_gid].reshape(3, 3)
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float64,
        )
        return center + (signs * CUBE_HALF) @ rot.T

    def cube_bottom_corners(self, data: mujoco.MjData) -> np.ndarray:
        center = data.xpos[self.cube_bid]
        rotation = data.xmat[self.cube_bid].reshape(3, 3)
        return cube_face(center, rotation, -1)[1]

    def cube_bottom_above_surface(self, data: mujoco.MjData) -> float:
        return float(np.min(self.cube_corners(data)[:, 2]) - SURFACE_Z)

    def cube_yaw(self, data: mujoco.MjData) -> float:
        rot = data.xmat[self.cube_bid].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def target_margin_mm(self, data: mujoco.MjData) -> float:
        b = self.cube_bottom_corners(data)
        mx = TARGET_HALF - np.abs(b[:, 0] - TARGET_XY[0])
        my = TARGET_HALF - np.abs(b[:, 1] - TARGET_XY[1])
        return float(min(np.min(mx), np.min(my)) * 1000.0)

    def min_monitor_clearance_mm(self, data: mujoco.MjData) -> float:
        min_d2 = 1e9
        m_min = self._mon_min
        m_max = self._mon_max
        for bid, local_pts in self._body_local_pts:
            wpts = local_pts @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid]
            diff = wpts - np.clip(wpts, m_min, m_max)
            d2 = float(np.min(np.einsum("ij,ij->i", diff, diff)))
            if d2 < min_d2:
                min_d2 = d2
        return float(np.sqrt(min_d2) * 1000.0)
