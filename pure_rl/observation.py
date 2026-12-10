"""Build the shared actor observation and its simulator-only teacher extension."""

from __future__ import annotations

import mujoco
import numpy as np
from gymnasium import spaces

from .action import ACTION_DIM, ACTION_SCALE_XYZ_M, DRIVER_MAX_VEL_RAD_S, EEF_HIGH, EEF_LOW, JOINT_NAMES
from .kinematics import CUBE_X, CUBE_Y, SURFACE_Z, TARGET_XY
from .timing import DT, EPISODE_TIME_LIMIT_S

N_JOINTS = len(JOINT_NAMES)
# Task observation layout: cube/target vectors are planar because the camera observes xy and yaw.
ACTOR_FRAME_DIM = 2 * N_JOINTS + 3 + 2 + 2 + 3 * 2 + 1 + ACTION_DIM + 1
HISTORY_SNAP_DIM = N_JOINTS + ACTION_DIM
HISTORY_STEPS = 2  # Existing two-step observation history, retained by the redesign
ACTOR_OBS_SIZE = ACTOR_FRAME_DIM + HISTORY_STEPS * HISTORY_SNAP_DIM
PRIVILEGED_EXTRA_DIM = 3 + 3 + 2 + 3 + 2 + 1 + 4 + 1 + 2 + 4 + 3  # ... + floor/placed latches (2) + reward references (4) + cube in gripperframe at lift (3)
PRIVILEGED_OBS_SIZE = ACTOR_OBS_SIZE + PRIVILEGED_EXTRA_DIM

OBSERVATION_VERSION = "v3"
ACTOR_ENV_VERSION = f"pure_rl_6dof_20hz_{OBSERVATION_VERSION}"
# The teacher's grip vector changed with the moving_fingertip reference.
TEACHER_ENV_VERSION = "pure_rl_6dof_20hz_teacher_v8"
# hs1 (hand-set reward) stores its lift-peak latch in the d_lift slot, so its teachers
# carry their own version and never mix with v-series environments.
HS1_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs1"
# hs2 keeps the hs1 latches and slots but scores differently, so its teachers are kept apart too.
HS2_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs2"
# hs3 enters stage 2 on a straddle as well, so its teachers are kept apart from hs2 too.
HS3_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs3"
# hs4 changes the stage-2 score, so its teachers are kept apart from hs3 too.
HS4_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs4"
# hs5 moves both-jaw contact into stage 3, so its teachers are kept apart from hs4 too.
HS5_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs5"
# hs6 also lowers the gripper force limit (config_hs6.yaml), so its teachers are kept apart from hs5 too.
HS6_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs6"
HS7_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs7"  # hs7: episode-best level in the grasp-grip reference slot
HS8_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs8"  # hs8: same observation as hs7, different reward
HS9_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs9"  # hs9: same observation as hs7, different reward
HS10_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs10"  # hs10: same observation as hs7, different reward
HS11_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs11"  # hs11: hs7 slot carries min(B, 4/7) + post-lift progress
HS12_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs12"  # hs12: same observation as hs11, different reward
HS13_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs13"  # hs13: floor slot carries the contact run; short floor touches allowed
HS14_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_hs14"  # hs14: same observation as hs13, dense convex stage pay
PBT1_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt1"  # pbt1: floor slot 1 once the success bonus is lost (contacts do not end episodes)
PBT3_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt3"  # pbt3: refs = carried latch, lift peak, bonus lost; floor slot = contact run
PBT4_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt4"  # pbt4: pbt3's observation, different reward
PBT6A_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt6a"  # pbt6a: pbt5 with the floor cost 1.0 per mm of drag
PBT6B_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt6b"  # pbt6b: pbt5 with the floor cost 3.0 per mm of drag
PBT7_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt7"  # pbt7: pbt6a + 40 mm lift in place; spawn offset and lift latch in unused slots
PBT7B_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt7b"  # pbt7b: pbt7 with the floor drag cost 3.0 per mm
PBT11_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt11"  # pbt11: pbt10 with the carry range 300 mm
PBT10_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt10"  # pbt10: pbt9 with the gripperframe x bound 0.45 (action box and its normalisation)
PBT9_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt9"  # pbt9: pbt8 with stage-0 drag 0.3/mm, cube-out bootstrap, cube-out x 0.44
PBT8_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt8"  # pbt8: pbt3's observation; pbt3 potential + height credit to 40 mm, drag cost
PBT5_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt5"  # pbt5: pbt3's observation; rest ready pose, no collision query, floor cost
PBT2_TEACHER_ENV_VERSION = TEACHER_ENV_VERSION + "_pbt2"  # pbt2: pbt1's observation; action slots hold the 4D action (wrist slots 0)
_HS_TEACHER_VERSIONS = {
    "hs1": HS1_TEACHER_ENV_VERSION, "hs2": HS2_TEACHER_ENV_VERSION, "hs3": HS3_TEACHER_ENV_VERSION, "hs4": HS4_TEACHER_ENV_VERSION, "hs5": HS5_TEACHER_ENV_VERSION, "hs6": HS6_TEACHER_ENV_VERSION, "hs7": HS7_TEACHER_ENV_VERSION, "hs8": HS8_TEACHER_ENV_VERSION, "hs9": HS9_TEACHER_ENV_VERSION, "hs10": HS10_TEACHER_ENV_VERSION, "hs11": HS11_TEACHER_ENV_VERSION, "hs12": HS12_TEACHER_ENV_VERSION, "hs13": HS13_TEACHER_ENV_VERSION, "hs14": HS14_TEACHER_ENV_VERSION, "pbt1": PBT1_TEACHER_ENV_VERSION, "pbt2": PBT2_TEACHER_ENV_VERSION, "pbt3": PBT3_TEACHER_ENV_VERSION, "pbt4": PBT4_TEACHER_ENV_VERSION, "pbt5": PBT5_TEACHER_ENV_VERSION, "pbt6a": PBT6A_TEACHER_ENV_VERSION, "pbt6b": PBT6B_TEACHER_ENV_VERSION, "pbt7": PBT7_TEACHER_ENV_VERSION, "pbt7b": PBT7B_TEACHER_ENV_VERSION, "pbt8": PBT8_TEACHER_ENV_VERSION, "pbt9": PBT9_TEACHER_ENV_VERSION, "pbt10": PBT10_TEACHER_ENV_VERSION, "pbt11": PBT11_TEACHER_ENV_VERSION,
}
OBS_MODES = ("actor", "privileged")
_CUBE_XY_LOW = np.array([CUBE_X[0], CUBE_Y[0]])
_CUBE_XY_HIGH = np.array([CUBE_X[1], CUBE_Y[1]])
_CUBE_SPEED_SCALE = ACTION_SCALE_XYZ_M / DT  # Week11 displacement per control step


def expected_version_for_obs_mode(obs_mode: str, reward_version: str | None = None) -> str:
    if obs_mode not in OBS_MODES:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
    if obs_mode == "actor":
        return ACTOR_ENV_VERSION
    return _HS_TEACHER_VERSIONS.get(str(reward_version), TEACHER_ENV_VERSION)


def obs_size_for_obs_mode(obs_mode: str) -> int:
    if obs_mode not in OBS_MODES:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
    return ACTOR_OBS_SIZE if obs_mode == "actor" else PRIVILEGED_OBS_SIZE


def lin_norm(x, lo, hi):
    return np.clip(2.0 * (x - lo) / (hi - lo) - 1.0, -1.0, 1.0)


def yaw_features(yaw: float) -> tuple[float, float]:
    # The PDF's square cube has fourfold yaw symmetry.
    return np.cos(4 * yaw), np.sin(4 * yaw)


def flag(value: bool) -> float:
    return 1.0 if value else -1.0


class ObservationBuilder:
    def __init__(self, model: mujoco.MjModel, joint_ranges: np.ndarray, eef_x_max: float | None = None) -> None:
        self.joint_low, self.joint_high = joint_ranges.T
        self.eef_high = EEF_HIGH.copy()
        if eef_x_max is not None:  # pbt10: the gripperframe can pass the week11 0.40; normalise over the wider box
            self.eef_high[0] = float(eef_x_max)
        # top_view is a fixed world camera and baseframe is the world origin in this MJCF.
        self.eef_high[2] = model.camera("top_view").pos[2]
        self.workspace_span = self.eef_high - EEF_LOW
        self.space = spaces.Box(-1.0, 1.0, shape=(ACTOR_OBS_SIZE,), dtype=np.float32)

    def make_snap(self, q_meas: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        return np.concatenate([lin_norm(q_meas, self.joint_low, self.joint_high), prev_action]).astype(np.float32)

    def build(
        self,
        *,
        q_meas: np.ndarray,
        q_meas_prev: np.ndarray | None,
        tcp_meas: np.ndarray,
        cube_xy: np.ndarray,
        cube_yaw: float,
        all_visible: bool,
        prev_action: np.ndarray,
        elapsed_time_s: float,
        history: list[np.ndarray],
    ) -> np.ndarray:
        dq = np.zeros_like(q_meas) if q_meas_prev is None else (q_meas - q_meas_prev) / DT
        eef_xy = tcp_meas[:2]
        xy_span = self.workspace_span[:2]
        frame = np.concatenate([
            lin_norm(q_meas, self.joint_low, self.joint_high),
            dq / DRIVER_MAX_VEL_RAD_S,
            lin_norm(tcp_meas, EEF_LOW, self.eef_high),
            lin_norm(cube_xy, _CUBE_XY_LOW, _CUBE_XY_HIGH),
            yaw_features(cube_yaw),
            (cube_xy - eef_xy) / xy_span,
            (TARGET_XY - cube_xy) / xy_span,
            (TARGET_XY - eef_xy) / xy_span,
            [flag(all_visible)],
            prev_action,
            [lin_norm(elapsed_time_s, 0.0, EPISODE_TIME_LIMIT_S)],
        ])
        return np.clip(np.concatenate([frame, *history]), -1.0, 1.0).astype(np.float32)

    def privileged_extra(
        self,
        *,
        cube_pos: np.ndarray,
        cube_vel: np.ndarray,
        cube_yaw: float,
        moving_fingertip: np.ndarray,
        h_bottom: float,
        fixed_jaw: bool,
        moving_jaw: bool,
        lifted: bool,
        resting_inside: bool,
        released: bool,
        all_visible: bool,
        hold_fraction: float,
        floor_touched: bool | float,
        placed: bool,
        potential_refs: tuple,
        grip_range: np.ndarray,
    ) -> np.ndarray:
        # Latched reward references (start distance, lift distance, grip at grasp and at placement,
        # cube in the gripperframe at lift) and the reward latches (episode touched the floor -> no
        # success bonus; lifted cube placed -> release displacement charged) make the reward a
        # function of the observation.
        d0, d_lift, grip_at_grasp, grip_at_place, rel_at_lift = potential_refs
        span = float(np.linalg.norm(self.workspace_span))
        extra = np.concatenate([
            lin_norm(cube_pos[:2], _CUBE_XY_LOW, _CUBE_XY_HIGH),
            [lin_norm(cube_pos[2], SURFACE_Z, self.eef_high[2])],
            cube_vel / _CUBE_SPEED_SCALE,
            yaw_features(cube_yaw),
            (cube_pos - moving_fingertip) / self.workspace_span,
            [flag(fixed_jaw), flag(moving_jaw), h_bottom / self.workspace_span[2]],
            [flag(lifted), flag(resting_inside), flag(released), flag(all_visible)],
            [hold_fraction],
            # Strict rule: the episode touched the floor. hs13: the floor-contact run over its limit, in [0, 1].
            [2.0 * float(floor_touched) - 1.0, flag(placed)],
            [
                d0 / span, d_lift / span,
                lin_norm(grip_at_grasp, grip_range[0], grip_range[1]),
                lin_norm(grip_at_place, grip_range[0], grip_range[1]),
            ],
            np.asarray(rel_at_lift) / span,
        ])
        return np.clip(extra, -1.0, 1.0).astype(np.float32)
