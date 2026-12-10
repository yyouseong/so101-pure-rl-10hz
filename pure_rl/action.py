"""20 Hz action interface shared by the simulator and the real controller (week11 structure).

Action (6D, each in [-1, 1]):
  0:3  ``gripperframe`` position change in base_link xyz -> 3-joint DLS IK (week11 ``_solve_ik``)
  3:6  direct joint changes of wrist_flex, wrist_roll and gripper (week11 ``max_joint_delta_rad``)

Every constant below comes from the course material; the source is noted next to it.
No task logic lives here: the module only maps a policy action to a joint target and refuses a
target whose pose would touch the environment (simulator collision query, no distance margin).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
IK_JOINTS = 3  # week11 IK_JOINT_NAMES = shoulder_pan, shoulder_lift, elbow_flex
ACTION_DIM = 6

# Control period: week11 config.yaml control.frame_skip 25 x model timestep 0.002 s = 50 ms (20 Hz).
FRAME_SKIP = 25
# week11 config.yaml control.action_scale_m
ACTION_SCALE_XYZ_M = np.array([0.008, 0.008, 0.005], dtype=np.float64)
# week11 config.yaml control.max_joint_delta_rad (per-step joint change limit)
MAX_JOINT_DELTA_RAD = 0.22
# week11 config.yaml control.ik_iterations / ik_damping / max_accepted_ik_error_m
IK_ITERATIONS = 45
IK_DAMPING = 0.015
IK_MAX_ACCEPTED_ERROR_M = 0.01
# week11 env.py _solve_ik: per-iteration joint update clip and convergence tolerance
IK_ITER_STEP_CLIP_RAD = 0.12
IK_CONVERGED_M = 1.0e-5
# week11 env.py step(): requested-move retry scales when IK error is too large
IK_RETRY_SCALES = (1.0, 0.5, 0.25, 0.125)
# week11 config.yaml task.workspace.eef_x / eef_y / eef_z lower bound (base_link, m).
# The week11 z upper bound (0.035) belongs to the push task; lifting needs more, so z has no upper
# bound here (the IK reach and the joint ranges limit it).
EEF_LOW = np.array([0.15, -0.14, 0.008], dtype=np.float64)
EEF_HIGH = np.array([0.40, 0.14, np.inf], dtype=np.float64)
# Ready pose: week6 lecture.md FK example joints (pan 0, lift -0.80, elbow 0.60, wrist_flex 1.20,
# roll 0) with the week11 initial gripper 0.2 rad. The gripper starts 106 mm above the board with
# the fingers pointing down; the week11 initial_qpos (push task) starts the TCP at cube height.
READY_QPOS = np.array([0.0, -0.80, 0.60, 1.20, 0.0, 0.2], dtype=np.float64)
# week6 arm_driver (lecture.md 1.2 / real_deploy.yaml driver.profiles.arm_driver.max_vel_rad_s):
# joint speed limit and 100 Hz control loop. The simulator applies the same rate limit.
DRIVER_MAX_VEL_RAD_S = np.array([1.0, 1.0, 1.0, 1.5, 2.0, 2.0], dtype=np.float64)
DRIVER_CONTROL_HZ = 100.0

# ---- pbt2 action mode (user decision 2026-12-08): 4D = gripperframe xyz change + absolute gripper ----
ACTION_MODES = ("joint6", "xyz_grip4", "side4")
# Finger tilt from vertical (outward along the radial direction) by target x, degrees. Measured in this
# MJCF (pitch joints share one axis, so the finger pitch is pi/2 - (lift + elbow + wrist_flex)): the
# least tilt reaching z 8-100 mm at |y| <= 120 mm with < 1 mm error is 0 up to x 0.300, 15-25 at 0.325-0.35
# (z 8 mm / 30 mm), 30-35 at 0.35, 40-45 at 0.375 and 45-50 at 0.40; the table adds about 5 degrees.
TILT_X_M = (0.300, 0.325, 0.350, 0.375, 0.400)
TILT_DEG = (0.0, 20.0, 40.0, 50.0, 55.0)


def tilt_rad(x: float) -> float:
    return float(np.radians(np.interp(float(x), TILT_X_M, TILT_DEG)))


# ---- pbt3 side grasp (user decision 2026-12-08): fingers 75 degrees from vertical, wrist_roll +90 degrees ----
# Measured in this MJCF (fixed joint targets, DEV seeds 101-112): jaw midpoint on the cube centre with the
# gripperframe held at the 8 mm workspace floor, close, lift 50 mm: 11 / 12 lifted, any cube yaw. Tilt 90
# puts the wrist on its limit and the jaws on the floor; tilt 60 touches the floor. The pose reaches x 0.25-0.41,
# |y| <= 80 mm, 8-70 mm (171 / 180 exactly, the rest x <= 0.27 low with 68-73 degrees, wrist at its limit).
SIDE_TILT_RAD = float(np.radians(75.0))
SIDE_ROLL_RAD = float(np.pi / 2)
SIDE_GRIP_OPEN_RAD = 1.0  # jaw gap 94 mm (25 mm cube: closed on it at 0.11 rad, 28 mm); the MJCF limit 1.745 gives 136 mm


@dataclass
class ActionResult:
    q_target: np.ndarray  # 6 joint targets sent to the driver
    ik_error_m: float
    ik_rejected: bool  # week11 meaning: no retry scale reached the accepted IK error
    collision_rejected: bool  # target pose would touch the environment -> previous target kept


class ActionInterface:
    """Maps a 6D policy action to joint targets with week11 IK and a simulator collision check."""

    def __init__(self, model: mujoco.MjModel, mode: str = "joint6", collision_rejection: bool = True,
                 eef_x_max: float | None = None) -> None:
        if mode not in ACTION_MODES:
            raise ValueError(f"action mode must be one of {ACTION_MODES}, got {mode!r}")
        self.model = model
        self.mode = mode
        # pbt10 (user decision 2026-12-10): gripperframe x upper bound. The week11 0.40 was a push-task box; in the
        # side grasp the cube sits up to ~40 mm inside the gripperframe, so 0.40 kept deep grasps off the target.
        self.eef_low = EEF_LOW.copy()
        self.eef_high = EEF_HIGH.copy()
        if eef_x_max is not None:
            self.eef_high[0] = float(eef_x_max)
        # pbt5 (user decision 2026-12-09): off = the ~/real_degraded way, no environment collision query;
        # only the workspace box (EEF_LOW / EEF_HIGH) limits the target.
        self.collision_rejection = bool(collision_rejection)
        self.action_dim = ACTION_DIM if mode == "joint6" else 4
        self._ik_data = mujoco.MjData(model)
        self._col_data = mujoco.MjData(model)
        self.jid = [int(model.joint(n).id) for n in JOINT_NAMES]
        self.qadr = np.array([int(model.jnt_qposadr[j]) for j in self.jid], dtype=np.int64)
        self.dadr = np.array([int(model.jnt_dofadr[j]) for j in self.jid], dtype=np.int64)
        self.ranges = np.array([model.jnt_range[j] for j in self.jid], dtype=np.float64)
        self.sid_eef = int(model.site("gripperframe").id)
        self.sid_base = int(model.site("baseframe").id)
        self.robot_root = int(model.body_rootid[int(model.site_bodyid[self.sid_base])])
        cube_bid = int(model.body("object_cube").id)
        geom_root = model.body_rootid[model.geom_bodyid]
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.is_robot_geom = geom_root == self.robot_root
        self.is_obstacle_geom = collidable & ~self.is_robot_geom & (model.geom_bodyid != cube_bid)
        # Driver ticks per control step: FRAME_SKIP x MJCF timestep x week6 100 Hz.
        self.driver_ticks = round(FRAME_SKIP * float(model.opt.timestep) * DRIVER_CONTROL_HZ)

    # ---- frames -------------------------------------------------------------------------
    @staticmethod
    def _base_pose(data: mujoco.MjData, sid_base: int) -> tuple[np.ndarray, np.ndarray]:
        return data.site_xpos[sid_base].copy(), data.site_xmat[sid_base].reshape(3, 3).copy()

    def eef_base(self, data: mujoco.MjData) -> np.ndarray:
        """``gripperframe`` position in base_link coordinates."""
        p, r = self._base_pose(data, self.sid_base)
        return r.T @ (data.site_xpos[self.sid_eef] - p)

    def eef_for_joints(self, q_meas: np.ndarray) -> np.ndarray:
        """Reconstruct the measured gripperframe from joint feedback."""
        d = self._ik_data
        d.qpos[self.qadr] = q_meas
        mujoco.mj_kinematics(self.model, d)
        return self.eef_base(d)

    # ---- IK (week11 _solve_ik, generalised to the current wrist joints) -------------------
    def _solve_ik(self, qpos: np.ndarray, target_base: np.ndarray) -> tuple[np.ndarray, float]:
        d = self._ik_data
        d.qpos[:] = qpos
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        p, r = self._base_pose(d, self.sid_base)
        target_world = p + r @ target_base
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        ik_adr = self.qadr[:IK_JOINTS]
        ik_dof = self.dadr[:IK_JOINTS]
        joint_target = d.qpos[ik_adr].copy()
        err_norm = float("inf")
        for _ in range(IK_ITERATIONS):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            err = target_world - d.site_xpos[self.sid_eef]
            err_norm = float(np.linalg.norm(err))
            if err_norm < IK_CONVERGED_M:
                break
            jac[:] = 0.0
            mujoco.mj_jacSite(self.model, d, jac, None, self.sid_eef)
            red = jac[:, ik_dof]
            delta = red.T @ np.linalg.solve(red @ red.T + IK_DAMPING**2 * np.eye(3), err)
            delta = np.clip(delta, -IK_ITER_STEP_CLIP_RAD, IK_ITER_STEP_CLIP_RAD)
            joint_target = np.clip(joint_target + delta, self.ranges[:IK_JOINTS, 0], self.ranges[:IK_JOINTS, 1])
            d.qpos[ik_adr] = joint_target
        return joint_target.copy(), err_norm

    def _solve_ik_tilt(self, qpos: np.ndarray, target_base: np.ndarray, tilt: float,
                       roll: float = 0.0) -> tuple[np.ndarray, float]:
        """pbt2: position IK over pan, lift and elbow with wrist_flex = pi/2 - tilt - lift - elbow (finger
        tilt from vertical fixed by the rule), so the wrist column enters the lift and elbow columns."""
        d = self._ik_data
        d.qpos[:] = qpos
        d.qvel[:] = 0.0
        d.qpos[self.qadr[4]] = float(roll)
        pitch = 0.5 * np.pi - float(tilt)
        q = d.qpos[self.qadr[:4]].copy()
        wr = self.ranges[3]
        q[3] = np.clip(pitch - q[1] - q[2], wr[0], wr[1])
        d.qpos[self.qadr[:4]] = q
        mujoco.mj_kinematics(self.model, d)
        p, r = self._base_pose(d, self.sid_base)
        target_world = p + r @ target_base
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        err_norm = float("inf")
        for _ in range(IK_ITERATIONS):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            err = target_world - d.site_xpos[self.sid_eef]
            err_norm = float(np.linalg.norm(err))
            if err_norm < IK_CONVERGED_M:
                break
            jac[:] = 0.0
            mujoco.mj_jacSite(self.model, d, jac, None, self.sid_eef)
            j = jac[:, self.dadr[:4]]
            # The wrist follows lift and elbow unless it sits at its limit (then it stays there).
            free = wr[0] < pitch - q[1] - q[2] < wr[1]
            red = np.stack([j[:, 0], j[:, 1] - j[:, 3], j[:, 2] - j[:, 3]], axis=1) if free else j[:, :3]
            delta = red.T @ np.linalg.solve(red @ red.T + IK_DAMPING**2 * np.eye(3), err)
            delta = np.clip(delta, -IK_ITER_STEP_CLIP_RAD, IK_ITER_STEP_CLIP_RAD)
            q[:3] = np.clip(q[:3] + delta, self.ranges[:IK_JOINTS, 0], self.ranges[:IK_JOINTS, 1])
            q[3] = np.clip(pitch - q[1] - q[2], wr[0], wr[1])
            d.qpos[self.qadr[:4]] = q
        return q.copy(), err_norm

    # ---- collision query -------------------------------------------------------------------
    def touches_environment(self, qpos: np.ndarray, q_target: np.ndarray) -> bool:
        """True if the robot at joint pose ``q_target`` (cube where it is now) touches any
        non-robot, non-cube geom (floor, monitor, frame, baskets)."""
        d = self._col_data
        d.qpos[:] = qpos
        d.qpos[self.qadr] = q_target
        d.qvel[:] = 0.0
        # Geometry and contacts only; the query never needs dynamics.
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_collision(self.model, d)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (self.is_robot_geom[g1] and self.is_obstacle_geom[g2]) or (
                self.is_robot_geom[g2] and self.is_obstacle_geom[g1]
            ):
                return True
        return False

    def path_touches_environment(self, qpos: np.ndarray, q_command: np.ndarray, q_target: np.ndarray) -> bool:
        """Query the target and every week6 driver command of the next control step.

        The driver rate-limits each joint separately, so the commanded path leaves the straight
        IK path and can dip below a contact-free target.
        """
        if not self.collision_rejection:
            return False
        if self.touches_environment(qpos, q_target):
            return True
        command = np.asarray(q_command, dtype=np.float64)
        for _ in range(self.driver_ticks):
            command = driver_rate_limit(command, q_target, 1.0 / DRIVER_CONTROL_HZ)
            if self.touches_environment(qpos, command):
                return True
        return False

    # ---- main mapping ----------------------------------------------------------------------
    def compute_target(
        self,
        qpos: np.ndarray,
        action: np.ndarray,
        q_meas: np.ndarray,
        eef_meas_base: np.ndarray,
        q_prev_target: Optional[np.ndarray] = None,
    ) -> ActionResult:
        """``qpos``: full simulator state used for IK / collision geometry (the real controller
        passes a model state built from measured joints). ``q_meas`` / ``eef_meas_base``: measured
        joints and measured ``gripperframe`` position the action is applied to (week11: relative
        to the current EEF, never to an accumulated command). The collision query replays the
        rate-limited driver ticks of the coming control step from ``q_meas``, which the simulator
        and the real controller share."""
        if self.mode != "joint6":
            return self._compute_target_4d(qpos, action, q_meas, eef_meas_base, q_prev_target)
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(6)
        q_prev = q_meas.copy() if q_prev_target is None else np.asarray(q_prev_target, dtype=np.float64)

        # Position: week11 target relative to the measured EEF, workspace clip.
        eef = np.asarray(eef_meas_base, dtype=np.float64).reshape(3)
        target = np.clip(eef + a[:3] * ACTION_SCALE_XYZ_M, self.eef_low, self.eef_high)
        requested = target - eef
        ik_q = np.array(qpos, dtype=np.float64)
        best_err = float("inf")
        ik_rejected = True
        # week11 retry scales, applied to the whole requested move (xyz and the wrist/gripper joint
        # change): the largest scale whose IK error is accepted and whose driver path stays clear of
        # the environment is taken. Before v11 a move that touched anything was dropped whole, so a
        # policy pushing into the floor froze in place: every action gave the same next state.
        for scale in IK_RETRY_SCALES:
            q_new = self._wrist_gripper(q_meas, scale * a[3:])
            ik_q[self.qadr] = q_new
            jt, err = self._solve_ik(ik_q, eef + scale * requested)
            best_err = min(best_err, err)
            if err > IK_MAX_ACCEPTED_ERROR_M:
                continue
            ik_rejected = False
            q_new[:IK_JOINTS] = np.clip(jt, q_meas[:IK_JOINTS] - MAX_JOINT_DELTA_RAD, q_meas[:IK_JOINTS] + MAX_JOINT_DELTA_RAD)
            if not self.path_touches_environment(qpos, q_meas, q_new):
                return ActionResult(q_target=q_new, ik_error_m=err, ik_rejected=False, collision_rejected=False)
        # No accepted position move is clear: hold the measured position joints (the week11 result
        # when IK fails) and apply the wrist/gripper change at the largest clear scale.
        for scale in IK_RETRY_SCALES:
            q_new = self._wrist_gripper(q_meas, scale * a[3:])
            q_new[:IK_JOINTS] = q_meas[:IK_JOINTS]
            if not self.path_touches_environment(qpos, q_meas, q_new):
                # A clear move with every position move refused by IK is the week11 IK rejection.
                return ActionResult(q_target=q_new, ik_error_m=best_err, ik_rejected=ik_rejected, collision_rejected=not ik_rejected)
        # Keep the previous target when the driver can follow it without contact; otherwise hold
        # the measured pose.
        fallback = q_meas if self.path_touches_environment(qpos, q_meas, q_prev) else q_prev
        return ActionResult(q_target=fallback.copy(), ik_error_m=best_err, ik_rejected=ik_rejected, collision_rejected=True)

    def embed(self, action: np.ndarray) -> np.ndarray:
        """The action in the 6D observation slots: xyz, wrist_flex, wrist_roll, gripper (4D: wrist slots 0)."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_dim), -1.0, 1.0)
        if self.mode == "joint6":
            return a
        return np.array([a[0], a[1], a[2], 0.0, 0.0, a[3]])

    def gripper_target(self, a_grip: float) -> float:
        """pbt2: absolute gripper target, -1 = MJCF closed limit, +1 = open limit."""
        lo, hi = self.ranges[5]
        if self.mode == "side4":
            hi = SIDE_GRIP_OPEN_RAD
        return float(lo + 0.5 * (float(a_grip) + 1.0) * (hi - lo))

    def _compute_target_4d(self, qpos, action, q_meas, eef_meas_base, q_prev_target) -> ActionResult:
        """pbt2: xyz as in joint6 (week11 relative move, workspace clip, retry scales, driver-path collision
        query); wrist_flex from the tilt rule, wrist_roll 0, gripper toward the absolute target. Every
        joint moves at most MAX_JOINT_DELTA_RAD per step (the gripper and the wrist as in joint6)."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(6)
        q_prev = q_meas.copy() if q_prev_target is None else np.asarray(q_prev_target, dtype=np.float64)
        eef = np.asarray(eef_meas_base, dtype=np.float64).reshape(3)
        target = np.clip(eef + a[:3] * ACTION_SCALE_XYZ_M, self.eef_low, self.eef_high)
        requested = target - eef
        g_move = np.clip(self.gripper_target(a[3]) - q_meas[5], -MAX_JOINT_DELTA_RAD, MAX_JOINT_DELTA_RAD)
        lim = lambda q, k: np.clip(q, q_meas[k] - MAX_JOINT_DELTA_RAD, q_meas[k] + MAX_JOINT_DELTA_RAD)
        side = self.mode == "side4"
        roll = float(lim(SIDE_ROLL_RAD if side else 0.0, 4))  # commanded this step (the joint limit per step)
        ik_q = np.array(qpos, dtype=np.float64)
        best_err = float("inf")
        ik_rejected = True
        # side4: the finger tilt moves toward 75 degrees by at most one joint step per control step (from the
        # ready pose, 33 degrees, the side pose is out of reach); where 75 is unreachable the current tilt is kept.
        # The commanded tilt (previous target), not the measured one: the joints lag the driver by a few degrees.
        tilt_now = 0.5 * np.pi - float(q_prev[1] + q_prev[2] + q_prev[3])
        side_tilts = (float(np.clip(SIDE_TILT_RAD, tilt_now - MAX_JOINT_DELTA_RAD, tilt_now + MAX_JOINT_DELTA_RAD)), tilt_now)
        for scale in IK_RETRY_SCALES:
            goal = eef + scale * requested
            for tilt in (side_tilts if side else (tilt_rad(goal[0]),)):
                ik_q[self.qadr] = q_meas
                q4, err = self._solve_ik_tilt(ik_q, goal, tilt, roll)
                if err <= IK_MAX_ACCEPTED_ERROR_M:
                    break
            best_err = min(best_err, err)
            if err > IK_MAX_ACCEPTED_ERROR_M:
                continue
            ik_rejected = False
            q_new = q_meas.copy()
            q_new[:4] = lim(q4, slice(0, 4))
            q_new[4] = roll
            q_new[5] = q_meas[5] + scale * g_move
            if not self.path_touches_environment(qpos, q_meas, q_new):
                return ActionResult(q_target=q_new, ik_error_m=err, ik_rejected=False, collision_rejected=False)
        for scale in IK_RETRY_SCALES:
            q_new = q_meas.copy()
            q_new[5] = q_meas[5] + scale * g_move
            if not self.path_touches_environment(qpos, q_meas, q_new):
                return ActionResult(q_target=q_new, ik_error_m=best_err, ik_rejected=ik_rejected, collision_rejected=not ik_rejected)
        fallback = q_meas if self.path_touches_environment(qpos, q_meas, q_prev) else q_prev
        return ActionResult(q_target=fallback.copy(), ik_error_m=best_err, ik_rejected=ik_rejected, collision_rejected=True)

    def _wrist_gripper(self, q_meas: np.ndarray, a_joint: np.ndarray) -> np.ndarray:
        """Wrist and gripper: direct joint change (week11 max_joint_delta_rad), MJCF joint range."""
        q_new = q_meas.copy()
        q_new[3:] = np.clip(q_meas[3:] + a_joint * MAX_JOINT_DELTA_RAD, self.ranges[3:, 0], self.ranges[3:, 1])
        return q_new


def driver_rate_limit(ctrl: np.ndarray, q_target: np.ndarray, dt: float) -> np.ndarray:
    """week6 arm_driver: per control tick the command moves at most ``max_vel * dt`` toward the target."""
    step = DRIVER_MAX_VEL_RAD_S * float(dt)
    return np.asarray(ctrl, dtype=np.float64) + np.clip(np.asarray(q_target) - np.asarray(ctrl), -step, step)
