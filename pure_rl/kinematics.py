"""Geometry and contact queries for the SO-101 scene."""

from __future__ import annotations

from itertools import product

import mujoco
import numpy as np

SURFACE_Z = -0.0048495945  # physicai_arm.xml floor centre z + floor half-height
CUBE_HALF = 0.0125  # TERM_PROJECT.pdf and pick_place_scene.xml object_cube_geom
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


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    length_sq = float(ab @ ab)
    t = 0.0 if length_sq <= 0.0 else float(np.clip((p - a) @ ab / length_sq, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def jaw_wedge(pivot: np.ndarray, gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> tuple[float, bool, float]:
    """The jaw wedge is the triangle of the moving-jaw hinge (MJCF body ``moving_jaw_so101_v1``),
    the fixed-jaw site (``gripperframe``) and the moving-jaw site (``moving_fingertip``).

    Returns (distance from the cube centre to the triangle, whether the centre projects inside it,
    out-of-plane offset). A real grasp holds the cube deep in the jaws, about 18 mm from the line
    between the two tips (scripted physics grasp), so the tip segment of v12-v13 was the wrong goal."""
    a, b, c, p = (np.asarray(v, dtype=float) for v in (pivot, gripperframe, fingertip, cube))
    normal = np.cross(b - a, c - a)
    area2 = float(np.linalg.norm(normal))
    if area2 <= np.finfo(float).eps:
        return min(_point_segment_distance(p, a, b), _point_segment_distance(p, a, c)), False, float("inf")
    normal /= area2
    height = float((p - a) @ normal)
    q = p - height * normal
    v0, v1, v2 = b - a, c - a, q - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = bool(v > 0.0 and w > 0.0 and v + w < 1.0)
    if inside:
        return abs(height), True, abs(height)
    edges = min(_point_segment_distance(p, a, b), _point_segment_distance(p, b, c), _point_segment_distance(p, c, a))
    return edges, False, abs(height)


def cube_between_jaws(pivot: np.ndarray, gripperframe: np.ndarray, fingertip: np.ndarray, cube: np.ndarray) -> bool:
    """Stage 1 ends here: the cube centre projects inside the jaw wedge and lies within CUBE_HALF
    (PDF) of its plane, so the plane the jaws close in cuts the cube."""
    _, inside, out_of_plane = jaw_wedge(pivot, gripperframe, fingertip, cube)
    return inside and out_of_plane <= CUBE_HALF


def side_face_distances(points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distance from a point set (one jaw's MJCF collision vertices, in the cube geom frame) to each
    finite side-face rectangle of the cube box with half sizes ``half`` (MJCF geom_size).

    Returns a (2, 2) array: [side axis x / y][outward sign + / -]. Points above the top face and
    inside its outline are ignored: jaws pressed on the top near two opposite edges would otherwise be
    as close to both side faces as jaws beside them (B8 review). inf when no point is left."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    hx, hy, hz = (float(v) for v in half)
    over_top = (p[:, 2] > hz) & (np.abs(p[:, 0]) <= hx) & (np.abs(p[:, 1]) <= hy)
    p = p[~over_top]
    if not len(p):
        return np.full((2, 2), np.inf)
    over_z = np.maximum(np.abs(p[:, 2]) - hz, 0.0) ** 2
    over_x = np.maximum(np.abs(p[:, 0]) - hx, 0.0) ** 2
    over_y = np.maximum(np.abs(p[:, 1]) - hy, 0.0) ** 2
    out = np.empty((2, 2))
    for axis, lateral, h in ((0, over_y + over_z, hx), (1, over_x + over_z, hy)):
        out[axis, 0] = np.min((p[:, axis] - h) ** 2 + lateral)
        out[axis, 1] = np.min((p[:, axis] + h) ** 2 + lateral)
    return np.sqrt(out)


def pair_distance(fixed: np.ndarray, moving: np.ndarray) -> float:
    """e_pair (B8): over both pairs of opposite side faces and both jaw assignments, the smallest
    distance of the farther jaw. Only both jaws near opposite faces make it small."""
    return float(min(
        max(fixed[axis, k], moving[axis, 1 - k]) for axis in (0, 1) for k in (0, 1)
    ))


class SceneMonitor:
    """Exact contact, geometry, monitor-clearance, and TERM_PROJECT Advanced success evaluator."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.cube_gid = int(model.geom("object_cube_geom").id)
        self.cube_bid = int(model.body("object_cube").id)
        self.floor_gid = int(model.geom("floor").id)
        self.monitor_gid = int(model.geom("monitor_collision").id)
        self.sid_tcp = int(model.site("gripperframe").id)
        self.sid_fingertip = int(model.site("moving_fingertip").id)
        self.moving_jaw_bid = int(model.body("moving_jaw_so101_v1").id)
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

    def cube_between_jaws(self, data: mujoco.MjData) -> bool:
        """reward wedge test on the poses stored in ``data`` (after mj_step: the same pre-integration
        sample as its contacts)."""
        return cube_between_jaws(
            data.xpos[self.moving_jaw_bid], data.site_xpos[self.sid_tcp],
            data.site_xpos[self.sid_fingertip], data.xpos[self.cube_bid],
        )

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
        center = data.xpos[self.cube_bid]
        rotation = data.xmat[self.cube_bid].reshape(3, 3)
        return cube_face(center, rotation, -1)[1]

    def cube_bottom_above_surface(self, data: mujoco.MjData) -> float:
        return float(np.min(self.cube_corners(data)[:, 2]) - SURFACE_Z)

    def cube_yaw(self, data: mujoco.MjData) -> float:
        rot = data.xmat[self.cube_bid].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def robot_floor_depth_mm(self, data: mujoco.MjData) -> float:
        """Deepest robot-floor penetration in this sample, mm (0 without such a contact)."""
        n = int(data.ncon)
        if n == 0:
            return 0.0
        g = data.contact.geom[:n]
        dist = data.contact.dist[:n]
        mask = ((g[:, 0] == self.floor_gid) & self.is_robot[g[:, 1]]) | ((g[:, 1] == self.floor_gid) & self.is_robot[g[:, 0]])
        return float(max(0.0, -1000.0 * dist[mask].min())) if mask.any() else 0.0

    def robot_floor_drag_mm(self, data: mujoco.MjData) -> float:
        """Robot drag on the floor in this sample, mm: largest horizontal speed of a robot geom touching the floor x timestep."""
        n = int(data.ncon)
        if n == 0:
            return 0.0
        g = data.contact.geom[:n]
        a, b = g[:, 0], g[:, 1]
        gids = set(b[(a == self.floor_gid) & self.is_robot[b]].tolist()) | set(a[(b == self.floor_gid) & self.is_robot[a]].tolist())
        v6 = np.zeros(6)
        speed = 0.0
        for gid in gids:
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_GEOM, int(gid), v6, 0)
            speed = max(speed, float(np.hypot(v6[3], v6[4])))
        return 1000.0 * speed * float(self.model.opt.timestep)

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


class JawFaceDistances:
    """B8 geometry: vertices of the MJCF jaw collision meshes (``fixed_jaw_collision_*`` and
    ``moving_jaw_collision_*``), expressed in the cube geom frame each step.

    The result equals reward.side_face_distances of every vertex; a bounding-sphere hierarchy only
    skips vertices that cannot change it. Each mesh's vertices are split at the median of their
    widest axis into groups of at most CHUNK_VERTICES (an implementation size; any value gives the
    same result). Meshes in this model are convex pieces whose hull is their vertex set."""

    CHUNK_VERTICES = 64

    def __init__(self, model: mujoco.MjModel, scene: "SceneMonitor") -> None:
        self.cube_gid = scene.cube_gid
        self.half = model.geom_size[scene.cube_gid].copy()
        gids = np.r_[np.flatnonzero(scene.is_fixed_jaw), np.flatnonzero(scene.is_moving_jaw)]
        jaw_of_geom = np.r_[np.zeros(scene.is_fixed_jaw.sum(), int), np.ones(scene.is_moving_jaw.sum(), int)]
        if not scene.is_fixed_jaw.any() or not scene.is_moving_jaw.any() or np.any(
            model.geom_type[gids] != mujoco.mjtGeom.mjGEOM_MESH
        ):
            raise ValueError("Both jaws need MJCF collision meshes")
        mesh, centres, radii, verts = [], [], [], []
        for k, g in enumerate(gids):
            mid = model.geom_dataid[g]
            adr, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            for chunk in self._split(model.mesh_vert[adr : adr + n].astype(float)):
                centre = 0.5 * (chunk.min(axis=0) + chunk.max(axis=0))
                mesh.append(k)
                centres.append(centre)
                radii.append(float(np.max(np.linalg.norm(chunk - centre, axis=1))))
                verts.append(chunk)
        self.gids = gids
        self.mesh = np.array(mesh)
        self.jaw = jaw_of_geom[self.mesh]  # 0 fixed, 1 moving, per chunk
        self.centres = np.array(centres)
        self.radii = np.array(radii)
        self.sizes = np.array([len(v) for v in verts])
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]]
        self.flat = np.concatenate(verts)
        self.flat_mesh = np.repeat(self.mesh, self.sizes)

    @classmethod
    def _split(cls, v: np.ndarray) -> list[np.ndarray]:
        if len(v) <= cls.CHUNK_VERTICES:
            return [v]
        axis = int(np.argmax(np.ptp(v, axis=0)))
        order = np.argsort(v[:, axis], kind="stable")
        half = len(v) // 2
        return cls._split(v[order[:half]]) + cls._split(v[order[half:]])

    def _exact(self, chunks: np.ndarray, to_cube: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """(2, 4) distances of the vertices of ``chunks`` (rows: fixed, moving)."""

        n = self.sizes[chunks]
        idx = np.repeat(self.starts[chunks] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        k = self.flat_mesh[idx]
        local = (self.flat[idx][:, None, :] @ to_cube[k])[:, 0] + shift[k]
        jaw = np.repeat(self.jaw[chunks], n)
        return np.stack([side_face_distances(local[jaw == j], self.half).ravel() for j in (0, 1)])

    def __call__(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        centre = data.geom_xpos[self.cube_gid]
        rot = data.geom_xmat[self.cube_gid].reshape(3, 3)
        # Geom frame -> cube frame: v (R_g^T R_c) + (x_g - x_c) R_c.
        to_cube = data.geom_xmat[self.gids].reshape(-1, 3, 3).transpose(0, 2, 1) @ rot
        shift = (data.geom_xpos[self.gids] - centre) @ rot
        c = (self.centres[:, None, :] @ to_cube[self.mesh])[:, 0] + shift[self.mesh]
        # Lower bound per chunk and face: the distance is 1-Lipschitz, every vertex lies within the
        # chunk radius of its centre, and ignoring vertices only raises it.
        lower = side_face_distances_unfiltered(c, self.half) - self.radii[:, None]
        # Pass 1: per jaw and face, the chunk with the smallest bound gives an exact upper bound.
        masked = np.where(self.jaw[:, None] == 0, lower, np.inf), np.where(self.jaw[:, None] == 1, lower, np.inf)
        first = np.unique(np.r_[np.argmin(masked[0], axis=0), np.argmin(masked[1], axis=0)])
        best = self._exact(first, to_cube, shift)
        # Pass 2: only chunks whose bound beats their jaw's for some face can change the result.
        rest = np.setdiff1d(np.flatnonzero(np.any(lower < best[self.jaw], axis=1)), first, assume_unique=True)
        if len(rest):
            best = np.minimum(best, self._exact(rest, to_cube, shift))
        return best[0].reshape(2, 2), best[1].reshape(2, 2)


def side_face_distances_unfiltered(points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Per point, distance to the four side-face rectangles (x+, x-, y+, y-), no top-face filter."""
    p = np.asarray(points, dtype=float)
    over_z = np.maximum(np.abs(p[:, 2]) - half[2], 0.0) ** 2
    cols = []
    for axis in (0, 1):
        lateral = np.maximum(np.abs(p[:, 1 - axis]) - half[1 - axis], 0.0) ** 2 + over_z
        for sign in (1.0, -1.0):
            normal = sign * p[:, axis] - half[axis]
            cols.append(np.sqrt(normal * normal + lateral))
    return np.stack(cols, axis=1)
