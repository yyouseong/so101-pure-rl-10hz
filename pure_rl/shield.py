"""Shared sim/real safety shield for the 10 Hz pure-RL controller (docs/archive/pure_rl_10hz_design.md §3.2, steps 1-6).

Equipment protection only (zero task logic). The same ``SafetyShield.step`` runs inside
``PureRLPickPlace20HzEnv`` and the real ROS 2 controller so sim and hardware commands match 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from .kinematics import SURFACE_Z, SceneMonitor, SO101AnalyticalIK, wrap_pi

from .timing import DT
ACTION_SCALE = np.array([0.015, 0.015, 0.015, np.radians(8.0), 0.200, 0.200], dtype=np.float64)
MAX_VEL_NOMINAL = np.array([1.0, 1.0, 1.0, 1.5, 2.0, 2.0], dtype=np.float64)
TCP_BOUNDS_LO = np.array([0.15, -0.14, SURFACE_Z + 0.009], dtype=np.float64)
TCP_BOUNDS_HI = np.array([0.44, 0.14, SURFACE_Z + 0.20], dtype=np.float64)
PITCH_BOUNDS_RAD = (float(np.radians(30.0)), float(np.radians(82.0)))
Q4_BOUNDS_RAD = (-1.80, 1.80)
GRIP_BOUNDS_RAD = (0.00, 0.65)
MAX_TCP_LEAD_M = 0.030
MIN_MONITOR_CLEARANCE_MM = 18.0

READY_TCP = np.array([0.23, 0.0, 0.14], dtype=np.float64)
READY_PITCH_RAD = float(np.radians(55.0))
READY_Q4_RAD = 0.0
READY_GRIP_RAD = 0.50

PITCH_SEARCH_STEP_RAD = float(np.radians(2.0))
TRANSLATION_SHRINK_ALPHAS = (0.5, 0.25, 0.0)
MONITOR_SHRINK_FACTORS = (0.5, 0.25, 0.0)


@dataclass
class CommandState:
    """Integrated command state. ``tcp/pitch/q4/grip`` are always ``FK(q_cmd)`` after a step."""

    q_cmd: np.ndarray
    tcp_cmd: np.ndarray
    pitch_cmd: float
    q4_cmd: float
    grip_cmd: float

    def copy(self) -> "CommandState":
        return CommandState(
            q_cmd=self.q_cmd.copy(),
            tcp_cmd=self.tcp_cmd.copy(),
            pitch_cmd=float(self.pitch_cmd),
            q4_cmd=float(self.q4_cmd),
            grip_cmd=float(self.grip_cmd),
        )


@dataclass
class ShieldResult:
    state: CommandState
    q_next: np.ndarray
    ik_projected: bool
    monitor_clamped: bool
    shield_hard: bool
    shield_vel_scale: float
    monitor_clearance_mm: float
    max_vel_ratio: float


def solve_nearest(
    ik: SO101AnalyticalIK,
    target_xyz: np.ndarray,
    pitch_rad: float,
    q4: float,
    q_ref: np.ndarray,
    min_wrist_z: float = 0.022,
) -> Optional[np.ndarray]:
    """Closed-form IK evaluating BOTH elbow branches and returning the feasible 5D solution
    closest (L2) to ``q_ref[:5]``."""
    dx_w, dy_w, dz_w = ik.tcp_offset_in_wrist(q4)
    y_tcp_arm = ik.y_arm_wr + dy_w
    dx = float(target_xyz[0] - ik.p_pan[0])
    dy = float(target_xyz[1] - ik.p_pan[1])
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

    dr = r_w - ik.r_sh
    dz = z_w - ik.z_sh
    cos_b = (dr * dr + dz * dz - ik.L1 * ik.L1 - ik.L2 * ik.L2) / (2.0 * ik.L1 * ik.L2)
    if cos_b < -1.0 or cos_b > 1.0:
        return None

    lo5, hi5 = ik.ranges[:5, 0], ik.ranges[:5, 1]
    q_ref5 = np.asarray(q_ref, dtype=np.float64).reshape(-1)[:5]
    phi_target = float(np.arctan2(-dz, dr))
    best: Optional[np.ndarray] = None
    best_d = np.inf
    for sgn in (+1.0, -1.0):
        d_alpha = sgn * float(np.arccos(np.clip(cos_b, -1.0, 1.0)))
        q2 = wrap_pi(d_alpha - (ik.a2_0 - ik.a1_0))
        k1 = ik.L1 + ik.L2 * float(np.cos(d_alpha))
        k2 = ik.L2 * float(np.sin(d_alpha))
        alpha1 = phi_target - float(np.arctan2(k2, k1))
        q1 = wrap_pi(alpha1 - ik.a1_0)
        q3 = wrap_pi(pitch_rad - q1 - q2)
        q = np.array([q0, q1, q2, q3, q4], dtype=np.float64)
        if np.all(q >= lo5 - 1e-9) and np.all(q <= hi5 + 1e-9):
            q = np.clip(q, lo5, hi5)
            dist = float(np.linalg.norm(q - q_ref5))
            if dist < best_d:
                best_d = dist
                best = q
    return best


class SafetyShield:
    """Steps 1-6 of §3.2. Owns a scratch ``MjData`` for FK / monitor clearance queries."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ik: Optional[SO101AnalyticalIK] = None,
        mon: Optional[SceneMonitor] = None,
        dt: float = DT,
        action_scale: np.ndarray = ACTION_SCALE,
        max_vel: np.ndarray = MAX_VEL_NOMINAL,
        tcp_bounds_lo: np.ndarray = TCP_BOUNDS_LO,
        tcp_bounds_hi: np.ndarray = TCP_BOUNDS_HI,
        pitch_bounds_rad: tuple[float, float] = PITCH_BOUNDS_RAD,
        q4_bounds_rad: tuple[float, float] = Q4_BOUNDS_RAD,
        grip_bounds_rad: tuple[float, float] = GRIP_BOUNDS_RAD,
        max_tcp_lead_m: float = MAX_TCP_LEAD_M,
        min_monitor_clearance_mm: float = MIN_MONITOR_CLEARANCE_MM,
        ready_tcp: np.ndarray = READY_TCP,
        ready_pitch_rad: float = READY_PITCH_RAD,
        ready_q4_rad: float = READY_Q4_RAD,
        ready_grip_rad: float = READY_GRIP_RAD,
    ) -> None:
        self.model = model
        self.ik = ik if ik is not None else SO101AnalyticalIK(model)
        self.mon = mon if mon is not None else SceneMonitor(model)
        self.dt = float(dt)
        self.action_scale = np.asarray(action_scale, dtype=np.float64).reshape(6).copy()
        self.max_vel = np.asarray(max_vel, dtype=np.float64).reshape(6).copy()
        self.tcp_bounds_lo = np.asarray(tcp_bounds_lo, dtype=np.float64).reshape(3).copy()
        self.tcp_bounds_hi = np.asarray(tcp_bounds_hi, dtype=np.float64).reshape(3).copy()
        self.pitch_bounds_rad = (float(pitch_bounds_rad[0]), float(pitch_bounds_rad[1]))
        self.q4_bounds_rad = (float(q4_bounds_rad[0]), float(q4_bounds_rad[1]))
        self.grip_bounds_rad = (float(grip_bounds_rad[0]), float(grip_bounds_rad[1]))
        self.max_tcp_lead_m = float(max_tcp_lead_m)
        self.min_clearance_mm = float(min_monitor_clearance_mm)
        self._scratch = mujoco.MjData(model)
        mujoco.mj_resetData(model, self._scratch)
        mujoco.mj_kinematics(model, self._scratch)

        q_r5, _ = self.ik.solve_with_pitch_clamp(
            np.asarray(ready_tcp, dtype=np.float64),
            float(np.degrees(ready_pitch_rad)),
            float(ready_q4_rad),
        )
        if q_r5 is None:
            raise RuntimeError("Ready pose is IK-infeasible")
        self.q_ready = np.concatenate([q_r5, [float(ready_grip_rad)]]).astype(np.float64)

    def _set_scratch(self, q6: np.ndarray) -> None:
        self._scratch.qpos[self.ik.qadrs] = np.asarray(q6, dtype=np.float64).reshape(6)
        mujoco.mj_kinematics(self.model, self._scratch)

    def fk_tcp(self, q6: np.ndarray) -> np.ndarray:
        self._set_scratch(q6)
        return self._scratch.site_xpos[self.ik.sid_tcp].copy()

    def min_monitor_clearance_mm(self, q6: np.ndarray) -> float:
        self._set_scratch(q6)
        return float(self.mon.min_monitor_clearance_mm(self._scratch))

    def make_command_state(self, q6: np.ndarray) -> CommandState:
        q = np.asarray(q6, dtype=np.float64).reshape(6).copy()
        return CommandState(
            q_cmd=q,
            tcp_cmd=self.fk_tcp(q),
            pitch_cmd=float(q[1] + q[2] + q[3]),
            q4_cmd=float(q[4]),
            grip_cmd=float(q[5]),
        )

    def make_ready_state(self) -> CommandState:
        return self.make_command_state(self.q_ready)

    def _pitch_candidates(self, pitch0: float) -> list[float]:
        lo, hi = self.pitch_bounds_rad
        out = [pitch0]
        k = 1
        while True:
            lo_c = pitch0 - k * PITCH_SEARCH_STEP_RAD
            hi_c = pitch0 + k * PITCH_SEARCH_STEP_RAD
            lo_ok = lo_c >= lo - 1e-12
            hi_ok = hi_c <= hi + 1e-12
            if not lo_ok and not hi_ok:
                break
            if lo_ok:
                out.append(lo_c)
            if hi_ok:
                out.append(hi_c)
            k += 1
        return out

    def _solve_pitch_search(
        self, tcp: np.ndarray, pitch0: float, q4: float, q_ref: np.ndarray, skip_first: bool = False
    ) -> Optional[np.ndarray]:
        cands = self._pitch_candidates(pitch0)
        if skip_first:
            cands = cands[1:]
        for p in cands:
            q = solve_nearest(self.ik, tcp, p, q4, q_ref)
            if q is not None:
                return q
        return None

    def step(self, cmd_state: CommandState, action: np.ndarray, q_meas: np.ndarray) -> ShieldResult:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(6), -1.0, 1.0)
        q_cmd = np.asarray(cmd_state.q_cmd, dtype=np.float64).reshape(6).copy()

        if not np.any(a):
            clr = self.min_monitor_clearance_mm(q_cmd)
            return ShieldResult(
                state=self.make_command_state(q_cmd),
                q_next=q_cmd.copy(),
                ik_projected=False,
                monitor_clamped=False,
                shield_hard=False,
                shield_vel_scale=1.0,
                monitor_clearance_mm=clr,
                max_vel_ratio=0.0,
            )

        d = a * self.action_scale
        # 1. Range clamp
        tcp_next = np.clip(cmd_state.tcp_cmd + d[:3], self.tcp_bounds_lo, self.tcp_bounds_hi)
        pitch_next = float(np.clip(cmd_state.pitch_cmd + d[3], *self.pitch_bounds_rad))
        q4_next = float(np.clip(cmd_state.q4_cmd + d[4], *self.q4_bounds_rad))
        grip_next = float(np.clip(cmd_state.grip_cmd + d[5], *self.grip_bounds_rad))

        # 2. Lead limit around FK(q_meas)
        tcp_meas = self.fk_tcp(q_meas)
        lead = tcp_next - tcp_meas
        lead_n = float(np.linalg.norm(lead))
        if lead_n > self.max_tcp_lead_m:
            tcp_next = tcp_meas + self.max_tcp_lead_m * lead / lead_n

        # 3. Pitch-priority IK projection (never None)
        ik_projected = False
        q_ik = solve_nearest(self.ik, tcp_next, pitch_next, q4_next, q_cmd)
        if q_ik is None:
            ik_projected = True
            q_ik = self._solve_pitch_search(tcp_next, pitch_next, q4_next, q_cmd, skip_first=True)
        if q_ik is None:
            d_tcp = tcp_next - cmd_state.tcp_cmd
            for alpha in TRANSLATION_SHRINK_ALPHAS:
                tcp_try = cmd_state.tcp_cmd + alpha * d_tcp
                q_ik = self._solve_pitch_search(tcp_try, pitch_next, q4_next, q_cmd)
                if q_ik is not None:
                    break
        if q_ik is None:
            q_ik = q_cmd[:5].copy()
        q_cand = np.concatenate([q_ik, [grip_next]])

        # 4. Direction-preserving uniform velocity scale
        dq = q_cand - q_cmd
        lim = self.max_vel * self.dt
        ratios = np.abs(dq) / lim
        max_vel_ratio = float(np.max(ratios))
        s_vel = float(min(1.0, float(np.min(lim / np.maximum(np.abs(dq), 1e-12)))))
        q_vel = q_cmd + s_vel * dq

        # 5. Monitor clearance
        monitor_clamped = False
        q_next = q_vel
        clr = self.min_monitor_clearance_mm(q_vel)
        if clr < self.min_clearance_mm:
            monitor_clamped = True
            for m in MONITOR_SHRINK_FACTORS:
                q_try = q_cmd + m * (q_vel - q_cmd)
                clr = self.min_monitor_clearance_mm(q_try)
                q_next = q_try
                if clr >= self.min_clearance_mm:
                    break

        # 6. Resync integrator to FK(q_cmd)
        state = self.make_command_state(q_next)
        return ShieldResult(
            state=state,
            q_next=state.q_cmd.copy(),
            ik_projected=ik_projected,
            monitor_clamped=monitor_clamped,
            shield_hard=bool(ik_projected or monitor_clamped),
            shield_vel_scale=s_vel,
            monitor_clearance_mm=float(clr),
            max_vel_ratio=max_vel_ratio,
        )
