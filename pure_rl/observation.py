"""Single 1D 66D real-sensor-only observation builder (design doc §3.3).

Mirrors Week 11's ``ObservationBuilder`` pattern so standard SB3 ``SAC("MlpPolicy", ...)``
connects directly without Dict observations or custom feature extractors.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from gymnasium import spaces

from .kinematics import SURFACE_Z, TARGET_XY, SO101AnalyticalIK
from .shield import DT, GRIP_BOUNDS_RAD, MAX_TCP_LEAD_M, MAX_VEL_NOMINAL, PITCH_BOUNDS_RAD

ACTOR_FRAME_DIM = 40
HISTORY_SNAP_DIM = 13
OBSERVATION_SIZE = 66  # 40D current frame + 2 * 13D history
EPISODE_TIME_LIMIT_S = 30.0

# Plan B (Phase 2B): privileged 91D TEACHER observation = 66D actor obs + 25D simulator-only state.
# The teacher is NEVER deployable (strict version isolation); only the 66D DAgger student is.
ACTOR_ENV_VERSION = "pure_rl_6dof_10hz_obs66_v1"
TEACHER_ENV_VERSION = "pure_rl_6dof_10hz_obs91_teacher_v1"
PRIVILEGED_EXTRA_DIM = 25
PRIVILEGED_OBS_SIZE = OBSERVATION_SIZE + PRIVILEGED_EXTRA_DIM  # 91

# Vision-Honest 76D TEACHER = 66D actor obs + 10D contact/phase/height state. Deliberately carries
# NO ground-truth cube xy, NO ground-truth cube yaw and NO target margin, so the teacher cannot
# "see through" the vision latch / DR bias -> its behaviour is imitable by the 66D student.
HONEST_EXTRA_DIM = 10
HONEST_OBS_SIZE = OBSERVATION_SIZE + HONEST_EXTRA_DIM  # 76
assert HONEST_OBS_SIZE == 76
HONEST_TEACHER_ENV_VERSION = "pure_rl_6dof_10hz_obs76_honest_v1"

OBS_MODES = ("actor_66d", "privileged", "privileged_honest")
TEACHER_ENV_VERSIONS = (TEACHER_ENV_VERSION, HONEST_TEACHER_ENV_VERSION)

_OBS_MODE_TO_VERSION: dict[str, str] = {
    "actor_66d": ACTOR_ENV_VERSION,
    "privileged": TEACHER_ENV_VERSION,
    "privileged_honest": HONEST_TEACHER_ENV_VERSION,
}
_OBS_MODE_TO_SIZE: dict[str, int] = {
    "actor_66d": OBSERVATION_SIZE,
    "privileged": PRIVILEGED_OBS_SIZE,
    "privileged_honest": HONEST_OBS_SIZE,
}


def expected_version_for_obs_mode(obs_mode: str) -> str:
    """``actor_66d -> ENV_VERSION``, ``privileged -> TEACHER_ENV_VERSION``,
    ``privileged_honest -> HONEST_TEACHER_ENV_VERSION``."""
    if obs_mode not in _OBS_MODE_TO_VERSION:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
    return _OBS_MODE_TO_VERSION[obs_mode]


def obs_size_for_obs_mode(obs_mode: str) -> int:
    """Flat observation size per ``obs_mode`` (66 / 91 / 76)."""
    if obs_mode not in _OBS_MODE_TO_SIZE:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
    return _OBS_MODE_TO_SIZE[obs_mode]

WS_LO = np.array([0.15, -0.15, SURFACE_Z], dtype=np.float64)
WS_HI = np.array([0.45, 0.15, SURFACE_Z + 0.22], dtype=np.float64)


def lin_norm(x, lo, hi) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    return np.clip(2.0 * (x - lo) / np.maximum(hi - lo, 1e-9) - 1.0, -1.0, 1.0)


def build_actor_frame_40d(
    q_meas: np.ndarray,
    q_meas_prev: Optional[np.ndarray],
    tcp_meas: np.ndarray,
    tcp_cmd: np.ndarray,
    grip_cmd: float,
    latched_xy: np.ndarray,
    latched_yaw: float,
    is_latched: bool,
    prev_action: np.ndarray,
    elapsed_time_s: float,
    ik: SO101AnalyticalIK,
    dt: float = DT,
    is_first_step: bool = False,
) -> np.ndarray:
    """Current-frame 40D real-sensor features, all normalized in [-1, 1] (§3.3 ①)."""
    q = np.asarray(q_meas, dtype=np.float64).reshape(6)
    tcp = np.asarray(tcp_meas, dtype=np.float64).reshape(3)
    lxy = np.asarray(latched_xy, dtype=np.float64).reshape(2)

    q_norm = lin_norm(q, ik.ranges[:, 0], ik.ranges[:, 1])
    if is_first_step or q_meas_prev is None:
        dq_norm = np.zeros(6, dtype=np.float64)
    else:
        q_prev = np.asarray(q_meas_prev, dtype=np.float64).reshape(6)
        dq_norm = np.clip(((q - q_prev) / float(dt)) / MAX_VEL_NOMINAL, -1.0, 1.0)
    tcp_norm = lin_norm(tcp, WS_LO, WS_HI)

    pitch_meas = float(q[1] + q[2] + q[3])
    pitch_norm = float(lin_norm(pitch_meas, PITCH_BOUNDS_RAD[0], PITCH_BOUNDS_RAD[1]))
    c = ik.closing_axis_world(float(q[0]), pitch_meas, float(q[4]))
    psi_ee = float(np.arctan2(c[1], c[0]))

    track = np.clip((np.asarray(tcp_cmd, dtype=np.float64).reshape(3) - tcp) / MAX_TCP_LEAD_M, -1.0, 1.0)
    grip_norm = float(lin_norm(grip_cmd, GRIP_BOUNDS_RAD[0], GRIP_BOUNDS_RAD[1]))
    lxy_norm = lin_norm(lxy, WS_LO[:2], WS_HI[:2])
    yaw4 = [np.cos(4.0 * latched_yaw), np.sin(4.0 * latched_yaw)]
    rel_cube_tcp = np.clip((lxy - tcp[:2]) / 0.20, -1.0, 1.0)
    rel_tgt_cube = np.clip((TARGET_XY - lxy) / 0.20, -1.0, 1.0)
    rel_tgt_tcp = np.clip((TARGET_XY - tcp[:2]) / 0.20, -1.0, 1.0)
    latch_flag = 1.0 if is_latched else -1.0
    pa = np.clip(np.asarray(prev_action, dtype=np.float64).reshape(6), -1.0, 1.0)
    t_norm = float(np.clip(2.0 * (float(elapsed_time_s) / EPISODE_TIME_LIMIT_S) - 1.0, -1.0, 1.0))

    frame = np.concatenate([
        q_norm,                                        # 0:6
        dq_norm,                                       # 6:12
        tcp_norm,                                      # 12:15
        [pitch_norm, np.cos(psi_ee), np.sin(psi_ee)],  # 15:18
        track,                                         # 18:21
        [grip_norm],                                   # 21:22
        lxy_norm,                                      # 22:24
        yaw4,                                          # 24:26
        rel_cube_tcp,                                  # 26:28
        rel_tgt_cube,                                  # 28:30
        rel_tgt_tcp,                                   # 30:32
        [latch_flag],                                  # 32:33
        pa,                                            # 33:39
        [t_norm],                                      # 39:40
    ])
    assert frame.shape == (ACTOR_FRAME_DIM,)
    return np.clip(frame, -1.0, 1.0).astype(np.float32)


def build_history_snap_13d(
    q_meas: np.ndarray, grip_cmd: float, prev_action: np.ndarray, ik: SO101AnalyticalIK
) -> np.ndarray:
    """``snap(k) = [q_meas_norm(k) (6), grip_cmd_norm(k) (1), a_{k-1} (6)]``."""
    q = np.asarray(q_meas, dtype=np.float64).reshape(6)
    snap = np.concatenate([
        lin_norm(q, ik.ranges[:, 0], ik.ranges[:, 1]),
        [float(lin_norm(grip_cmd, GRIP_BOUNDS_RAD[0], GRIP_BOUNDS_RAD[1]))],
        np.clip(np.asarray(prev_action, dtype=np.float64).reshape(6), -1.0, 1.0),
    ])
    assert snap.shape == (HISTORY_SNAP_DIM,)
    return snap.astype(np.float32)


def assemble_actor_obs_66d(
    frame_40d: np.ndarray, hist_t1: np.ndarray, hist_t2: np.ndarray
) -> np.ndarray:
    """``[curr(t) 40D, snap(t-1) 13D, snap(t-2) 13D]`` -> shape ``(66,)``, ``float32``."""
    obs = np.concatenate([
        np.asarray(frame_40d, dtype=np.float32).reshape(ACTOR_FRAME_DIM),
        np.asarray(hist_t1, dtype=np.float32).reshape(HISTORY_SNAP_DIM),
        np.asarray(hist_t2, dtype=np.float32).reshape(HISTORY_SNAP_DIM),
    ])
    return np.clip(obs, -1.0, 1.0).astype(np.float32)


def build_privileged_extra_25d(
    *,
    cube_pos: np.ndarray,
    cube_vel: np.ndarray,
    psi_cube: float,
    p_pocket: np.ndarray,
    h_bottom: float,
    margin_mm: float,
    contact_fixed_jaw: bool,
    contact_moving_jaw: bool,
    contact_cube_floor: bool,
    contact_robot_floor: bool,
    has_lifted: bool,
    resting_inside: bool,
    fully_released: bool,
    hold_steps: int,
    friction_scale: float,
    latency_ms: float,
) -> np.ndarray:
    """Simulator-only 25D privileged state for the 91D TEACHER (indices 66:91 of the teacher obs).

    Every element is clipped to ``[-1, 1]``; output shape ``(25,)``, ``float32``.
    """
    cube = np.asarray(cube_pos, dtype=np.float64).reshape(3)
    vel = np.asarray(cube_vel, dtype=np.float64).reshape(3)
    pocket = np.asarray(p_pocket, dtype=np.float64).reshape(3)
    psi = float(psi_cube)

    def _flag(x: bool) -> float:
        return 2.0 * float(bool(x)) - 1.0

    extra = np.concatenate([
        lin_norm(cube, WS_LO, WS_HI),                                   # 0:3   (66:69)
        np.clip(vel / 0.50, -1.0, 1.0),                                 # 3:6   (69:72)
        [np.cos(4.0 * psi), np.sin(4.0 * psi)],                         # 6:8   (72:74)
        np.clip((cube - pocket) / 0.15, -1.0, 1.0),                     # 8:11  (74:77)
        np.clip((np.asarray(TARGET_XY, dtype=np.float64) - cube[:2]) / 0.20, -1.0, 1.0),  # 11:13 (77:79)
        [float(lin_norm(float(h_bottom), 0.0, 0.10))],                  # 13:14 (79:80)
        [float(np.clip(float(margin_mm) / 25.0, -1.0, 1.0))],           # 14:15 (80:81)
        [                                                               # 15:19 (81:85)
            _flag(contact_fixed_jaw),
            _flag(contact_moving_jaw),
            _flag(contact_cube_floor),
            _flag(contact_robot_floor),
        ],
        [                                                               # 19:23 (85:89)
            _flag(has_lifted),
            _flag(resting_inside),
            _flag(fully_released),
            2.0 * float(np.clip(float(hold_steps) / 21.0, 0.0, 1.0)) - 1.0,
        ],
        [                                                               # 23:25 (89:91)
            float(lin_norm(float(friction_scale), 0.5, 1.5)),
            float(lin_norm(float(latency_ms), 0.0, 100.0)),
        ],
    ])
    assert extra.shape == (PRIVILEGED_EXTRA_DIM,)
    extra = np.nan_to_num(extra, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(extra, -1.0, 1.0).astype(np.float32)


def build_honest_extra_10d(
    *,
    contact_fixed_jaw: bool,
    contact_moving_jaw: bool,
    contact_cube_floor: bool,
    contact_robot_floor: bool,
    h_bottom: float,
    cube_vel: np.ndarray,
    has_lifted: bool,
    resting_inside: bool,
    fully_released: bool,
    hold_steps: int,
) -> np.ndarray:
    """Vision-Honest 10D extra state for the 76D TEACHER (indices 66:76 of the teacher obs).

    Contains ZERO ground-truth cube xy, ZERO ground-truth cube yaw and ZERO target margin:
    only contact flags, cube height / vertical velocity and judge phase flags.
    Every element is clipped to ``[-1, 1]``; output shape ``(10,)``, ``float32``.
    """
    vel = np.asarray(cube_vel, dtype=np.float64).reshape(-1)
    vz = float(vel[2]) if vel.size >= 3 else 0.0

    def _flag(x: bool) -> float:
        return 2.0 * float(bool(x)) - 1.0

    extra = np.array(
        [
            _flag(contact_fixed_jaw),                                   # 0  (66)
            _flag(contact_moving_jaw),                                  # 1  (67)
            _flag(contact_cube_floor),                                  # 2  (68)
            _flag(contact_robot_floor),                                 # 3  (69)
            float(lin_norm(float(h_bottom), 0.0, 0.10)),                # 4  (70)
            float(np.clip(vz / 0.50, -1.0, 1.0)),                       # 5  (71) vertical Z only
            _flag(has_lifted),                                          # 6  (72)
            _flag(resting_inside),                                      # 7  (73)
            _flag(fully_released),                                      # 8  (74)
            2.0 * float(np.clip(float(hold_steps) / 21.0, 0.0, 1.0)) - 1.0,  # 9 (75)
        ],
        dtype=np.float64,
    )
    assert extra.shape == (HONEST_EXTRA_DIM,)
    extra = np.nan_to_num(extra, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(extra, -1.0, 1.0).astype(np.float32)


class ObservationBuilder:
    """Week-11-style builder producing a single 1D 66D ``float32`` observation vector."""

    def __init__(self, ik: SO101AnalyticalIK, dt: float = DT) -> None:
        self.ik = ik
        self.dt = float(dt)
        self.space = spaces.Box(-1.0, 1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)

    def make_snap(self, q_meas: np.ndarray, grip_cmd: float, prev_action: np.ndarray) -> np.ndarray:
        return build_history_snap_13d(q_meas, grip_cmd, prev_action, self.ik)

    def build(
        self,
        *,
        q_meas: np.ndarray,
        q_meas_prev: Optional[np.ndarray],
        tcp_meas: np.ndarray,
        tcp_cmd: np.ndarray,
        grip_cmd: float,
        latched_xy: np.ndarray,
        latched_yaw: float,
        is_latched: bool,
        prev_action: np.ndarray,
        elapsed_time_s: float,
        hist_t1: np.ndarray,
        hist_t2: np.ndarray,
        is_first_step: bool = False,
    ) -> np.ndarray:
        frame = build_actor_frame_40d(
            q_meas=q_meas,
            q_meas_prev=q_meas_prev,
            tcp_meas=tcp_meas,
            tcp_cmd=tcp_cmd,
            grip_cmd=grip_cmd,
            latched_xy=latched_xy,
            latched_yaw=latched_yaw,
            is_latched=is_latched,
            prev_action=prev_action,
            elapsed_time_s=elapsed_time_s,
            ik=self.ik,
            dt=self.dt,
            is_first_step=is_first_step,
        )
        return assemble_actor_obs_66d(frame, hist_t1, hist_t2)
