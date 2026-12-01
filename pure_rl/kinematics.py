"""Exact closed-form 6-DOF analytical IK and Advanced Pick-and-Place scene monitor for SO-101."""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np

SURFACE_Z = -0.0048495945
CUBE_HALF = 0.0125
CUBE_CENTER_Z = SURFACE_Z + CUBE_HALF + 0.0005
TARGET_XY = np.array([0.390, 0.000], dtype=np.float64)
TARGET_HALF = 0.025  # 50 x 50 mm Advanced target square
SPAWN_X = (0.270, 0.330)
SPAWN_Y = (-0.060, 0.060)

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def yaw_mod_90(yaw_rad: float) -> float:
    """Fold cube yaw into [-pi/4, +pi/4] ([-45, +45] deg) via 4-fold symmetry."""
    return float(((yaw_rad + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi)


class SO101AnalyticalIK:
    """Exact closed-form 6-DOF analytical IK for SO-101 (FK error ~5.8e-13 mm)."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        d = mujoco.MjData(model)
        mujoco.mj_resetData(model, d)
        mujoco.mj_forward(model, d)

        self.jid = {n: int(model.joint(n).id) for n in JOINT_NAMES}
        self.qadr = {n: int(model.jnt_qposadr[self.jid[n]]) for n in JOINT_NAMES}
        self.act_id = {n: int(model.actuator(n).id) for n in JOINT_NAMES}
        self.qadrs = np.array([self.qadr[n] for n in JOINT_NAMES], dtype=np.int32)
        self.act_ids = np.array([self.act_id[n] for n in JOINT_NAMES], dtype=np.int32)
        self.sid_tcp = int(model.site("gripperframe").id)
        self.ranges = np.array([model.jnt_range[self.jid[n]] for n in JOINT_NAMES], dtype=np.float64)

        self.p_pan = d.xanchor[self.jid["shoulder_pan"]].copy()
        p_sh = d.xanchor[self.jid["shoulder_lift"]].copy()
        p_el = d.xanchor[self.jid["elbow_flex"]].copy()
        p_wr_f = d.xanchor[self.jid["wrist_flex"]].copy()
        p_wr_r = d.xanchor[self.jid["wrist_roll"]].copy()
        p_tcp0 = d.site_xpos[self.sid_tcp].copy()

        self.r_sh = float(p_sh[0] - self.p_pan[0])
        self.z_sh = float(p_sh[2])
        self.y_arm_wr = float(p_wr_f[1] - self.p_pan[1])

        v1 = np.array([p_el[0] - p_sh[0], p_el[2] - p_sh[2]], dtype=np.float64)
        v2 = np.array([p_wr_f[0] - p_el[0], p_wr_f[2] - p_el[2]], dtype=np.float64)
        self.L1 = float(np.hypot(v1[0], v1[1]))
        self.L2 = float(np.hypot(v2[0], v2[1]))
        self.a1_0 = float(np.arctan2(-v1[1], v1[0]))
        self.a2_0 = float(np.arctan2(-v2[1], v2[0]))

        self.w_to_r = (p_wr_r - p_wr_f).copy()
        self.r_to_tcp0 = (p_tcp0 - p_wr_r).copy()

        a0 = -d.xaxis[self.jid["wrist_roll"]]
        h0 = d.xaxis[self.jid["gripper"]]
        c0 = np.cross(h0, a0)
        c0 /= np.linalg.norm(c0)
        self.delta0 = float(np.arctan2(-c0[1], c0[2]))

    def tcp_offset_in_wrist(self, q4: float) -> tuple[float, float, float]:
        c4, s4 = float(np.cos(q4)), float(np.sin(q4))
        dx = float(self.w_to_r[0] + self.r_to_tcp0[0])
        dy = float(self.w_to_r[1] + self.r_to_tcp0[1] * c4 + self.r_to_tcp0[2] * s4)
        dz = float(self.w_to_r[2] - self.r_to_tcp0[1] * s4 + self.r_to_tcp0[2] * c4)
        return dx, dy, dz

    def closing_axis_world(self, q0: float, pitch_rad: float, q4: float) -> np.ndarray:
        ang = q4 - self.delta0
        c_r = float(np.sin(pitch_rad) * np.cos(ang))
        c_y = float(np.sin(ang))
        c_z = float(np.cos(pitch_rad) * np.cos(ang))
        cq0, sq0 = float(np.cos(q0)), float(np.sin(q0))
        return np.array([c_r * cq0 + c_y * sq0, -c_r * sq0 + c_y * cq0, c_z], dtype=np.float64)

    def approach_axis_world(self, q0: float, pitch_rad: float) -> np.ndarray:
        cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
        cq0, sq0 = float(np.cos(q0)), float(np.sin(q0))
        return np.array([cp * cq0, -cp * sq0, -sp], dtype=np.float64)

    def roll_for_closing_yaw(self, q0: float, pitch_rad: float, desired_world_yaw: float) -> float:
        phi_arm = wrap_pi(desired_world_yaw + q0)
        sp = max(float(np.sin(pitch_rad)), 1e-4)
        ang = float(np.arctan2(sp * np.sin(phi_arm), np.cos(phi_arm)))
        q4_raw = self.delta0 + ang
        lo, hi = float(self.ranges[4, 0]), float(self.ranges[4, 1])
        candidates = [q4_raw, q4_raw - 2.0 * np.pi, q4_raw + 2.0 * np.pi]
        in_range = [c for c in candidates if lo <= c <= hi]
        if in_range:
            return min(in_range, key=abs)
        best = min(candidates, key=lambda c: min(abs(c - lo), abs(c - hi)))
        return float(np.clip(best, lo, hi))

    def solve(
        self, target_xyz: np.ndarray, pitch_rad: float, q4: float, min_wrist_z: float = 0.022
    ) -> Optional[np.ndarray]:
        dx_w, dy_w, dz_w = self.tcp_offset_in_wrist(q4)
        y_tcp_arm = self.y_arm_wr + dy_w
        dx = float(target_xyz[0] - self.p_pan[0])
        dy = float(target_xyz[1] - self.p_pan[1])
        R_xy = float(np.hypot(dx, dy))
        if R_xy < abs(y_tcp_arm) + 1e-6:
            return None
        r_tcp = float(np.sqrt(R_xy * R_xy - y_tcp_arm * y_tcp_arm))
        q0 = float(-np.arctan2(dy, dx) + np.arctan2(y_tcp_arm, r_tcp))

        cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
        r_w = r_tcp - (dx_w * cp + dz_w * sp)
        z_w = float(target_xyz[2]) - (-dx_w * sp + dz_w * cp)
        if z_w < min_wrist_z:
            return None

        dr = r_w - self.r_sh
        dz = z_w - self.z_sh
        cos_b = (dr * dr + dz * dz - self.L1 * self.L1 - self.L2 * self.L2) / (
            2.0 * self.L1 * self.L2
        )
        if cos_b < -1.0 or cos_b > 1.0:
            return None

        for sgn in (+1.0, -1.0):
            d_alpha = sgn * float(np.arccos(np.clip(cos_b, -1.0, 1.0)))
            q2 = wrap_pi(d_alpha - (self.a2_0 - self.a1_0))
            phi_target = float(np.arctan2(-dz, dr))
            k1 = self.L1 + self.L2 * float(np.cos(d_alpha))
            k2 = self.L2 * float(np.sin(d_alpha))
            alpha1 = phi_target - float(np.arctan2(k2, k1))
            q1 = wrap_pi(alpha1 - self.a1_0)
            q3 = wrap_pi(pitch_rad - q1 - q2)
            q = np.array([q0, q1, q2, q3, q4], dtype=np.float64)
            if np.all(q >= self.ranges[:5, 0] - 1e-9) and np.all(
                q <= self.ranges[:5, 1] + 1e-9
            ):
                return np.clip(q, self.ranges[:5, 0], self.ranges[:5, 1])
        return None

    def solve_with_pitch_clamp(
        self,
        target_xyz: np.ndarray,
        target_pitch_deg: float,
        q4: float,
        min_pitch_deg: float = 15.0,
        min_wrist_z: float = 0.022,
    ) -> tuple[Optional[np.ndarray], float]:
        q = self.solve(target_xyz, np.radians(target_pitch_deg), q4, min_wrist_z=min_wrist_z)
        if q is not None:
            return q, float(target_pitch_deg)
        p = float(target_pitch_deg) - 1.0
        while p >= min_pitch_deg:
            q = self.solve(target_xyz, np.radians(p), q4, min_wrist_z=min_wrist_z)
            if q is not None:
                return q, p
            p -= 1.0
        return None, float(target_pitch_deg)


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
        self.is_env_obstacle = np.array([
            n in (
                "floor",
                "monitor_collision",
                "frame_x_near",
                "frame_x_far",
                "frame_y_positive",
                "frame_y_negative",
                "rear_pillar_collision",
                "upper_frame_collision",
                "black_basket_collision",
                "white_basket_collision",
            )
            for n in names
        ])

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

    def cube_corners(self, data: mujoco.MjData) -> np.ndarray:
        center = data.geom_xpos[self.cube_gid]
        rot = data.geom_xmat[self.cube_gid].reshape(3, 3)
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float64,
        )
        return center + (signs * CUBE_HALF) @ rot.T

    def cube_bottom_corners(self, data: mujoco.MjData) -> np.ndarray:
        c = self.cube_corners(data)
        return c[np.argsort(c[:, 2])[:4]]

    def cube_bottom_above_surface(self, data: mujoco.MjData) -> float:
        return float(np.min(self.cube_corners(data)[:, 2]) - SURFACE_Z)

    def cube_yaw(self, data: mujoco.MjData) -> float:
        rot = data.xmat[self.cube_bid].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def cube_speed(self, data: mujoco.MjData) -> float:
        return float(np.linalg.norm(data.qvel[self.cube_dadr : self.cube_dadr + 3]))

    def target_margin_mm(self, data: mujoco.MjData) -> float:
        b = self.cube_bottom_corners(data)
        mx = TARGET_HALF - np.abs(b[:, 0] - TARGET_XY[0])
        my = TARGET_HALF - np.abs(b[:, 1] - TARGET_XY[1])
        return float(min(np.min(mx), np.min(my)) * 1000.0)

    def resting_on_floor(self, data: mujoco.MjData) -> bool:
        b = self.cube_bottom_corners(data)
        flat = float(np.max(b[:, 2]) - SURFACE_Z) <= 0.002
        return bool(flat and self.contacts(data)["cube_floor"] and self.cube_speed(data) < 0.02)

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
