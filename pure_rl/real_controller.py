#!/usr/bin/env python3
"""20 Hz pure-RL real-robot controller + offline EGL loopback backend (docs/archive/pure_rl_10hz_design.md §6, Gate 4).

Inference is the Week 11 standard pair only::

    model = SAC.load(path, device="cpu")                      # no custom_objects
    action, _ = model.predict(obs_66d, deterministic=True)

Loop (deadline-locked 20 Hz, max 30 s):

  [ready] -> 5-frame median init observation + adaptive area threshold
             ``effective_min_area_px = clip(0.70 * init_det.contour_area_px, 110, 200)``
    1. joint states + watchdog (0.5 s)
    2. vision: ``vision.update_latch(det, tcp_meas[:2], force=(in_ready and area_ok))``
    3. 66D observation with the *same* ``ObservationBuilder`` as ``PureRLPickPlace20HzEnv``
    4. ``model.predict(obs_66d, deterministic=True)``
    5. shared ``SafetyShield.step`` (the env's own shield instance -> identical parameters)
    6. 5-tick (100 Hz) LINEAR interpolation q_cmd_prev -> q_next (min-jerk forbidden)
    7. vision termination: released & retreated & cube in target & frame jump < 3 mm,
       ``hold_steps >= 21`` (2.00 s) with 1-frame jitter pause, or 30 s timeout

There is deliberately NO scripted empty-grip retry: recovery is the policy's own reaction to the
vision un-latching (``latch_flag = -1``) in its observation.

``PureRLLoopbackBackend`` reproduces the env physics (same scene, spawn and driver chain:
latency queue -> ``vel_scale`` rate limiter -> ctrl) driven by 50 Hz joint targets, renders the
16:9 -> 4:3 stretched top camera (lighting +-20 %, noise sigma 8) for ``HybridCubeVision`` and
scores the episode with the same zero-loophole judge as the env (§2.3).
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import math
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import mujoco
import numpy as np
import yaml

from . import PROJECT_ROOT
from .env import (
    ACTION_DIM,
    EPISODE_TIME_LIMIT_S,
    FRAME_SKIP,
    HOLD_STEPS_REQUIRED,
    LIFT_HEIGHT_M,
    LIFT_STREAK_REQUIRED,
    MAX_STEPS,
    MONITOR_CHECK_SUBSTEPS,
    PUSH_RESET_BOTTOM_M,
    READY_UNLATCH_X_MAX,
    READY_UNLATCH_Z_MIN,
    RELEASE_DIST_M,
    RELEASE_GRIP_RAD,
    RETREAT_DXY_M,
    DRConfig,
    PureRLPickPlace20HzEnv,
)
from .kinematics import SURFACE_Z, SceneMonitor, SO101AnalyticalIK
from .observation import OBSERVATION_SIZE, WS_HI, WS_LO
from .action import DRIVER_CONTROL_HZ
from .timing import CONTROL_HZ, DT
from .shield import MAX_VEL_NOMINAL, CommandState

from real_deploy.homography_calib import (  # noqa: E402
    HSV_COLOR_PRESETS,
    HomographyCalibrator,
    calibrate_from_mujoco_camera,
)
from real_deploy.hybrid_vision import (  # noqa: E402
    HybridCubeVision,
    MultiFramePoseFilter,
    MuJoCoStretchedTopCam,
    VisionDetection,
)
from real_deploy.ros2_backend import (  # noqa: E402
    DRIVER_PROFILES,
    CommunicationTimeoutError,
    SafetyViolationError,
)

DEFAULT_CONFIG_YAML = PROJECT_ROOT / "real_deploy" / "config" / "real_deploy.yaml"
DEFAULT_HOMOGRAPHY_YAML = PROJECT_ROOT / "real_deploy" / "config" / "homography.yaml"

HOLD_MAX_CENTER_JUMP_M = 0.003
ADAPTIVE_AREA_SCALE = 0.70
ADAPTIVE_AREA_CLIP_PX = (110.0, 200.0)


# =============================================================================
# Policy loading (Week 11 standard API, CPU, strict environment_version)
# =============================================================================
def load_policy_for_deploy(policy_path: str | Path, expected_version: str) -> Any:
    """``SAC.load(path, device="cpu")`` with ``custom_objects=None`` + strict version check."""
    from stable_baselines3 import SAC

    model = SAC.load(str(Path(policy_path).resolve()), device="cpu")
    saved = getattr(model, "environment_version", None)
    if saved != expected_version:
        raise ValueError(f"Policy environment_version={saved!r} != {expected_version!r}; retrain required.")
    obs_shape = tuple(model.observation_space.shape)
    if obs_shape != (OBSERVATION_SIZE,):
        raise ValueError(f"Policy observation shape {obs_shape} != ({OBSERVATION_SIZE},)")
    return model


# =============================================================================
# Config
# =============================================================================
@dataclass
class PureRLControllerConfig:
    driver_mode: str = "arm_driver"
    publish_hz: float = DRIVER_CONTROL_HZ
    policy_hz: float = CONTROL_HZ
    max_time_s: float = EPISODE_TIME_LIMIT_S
    color: Optional[str] = None
    override_max_vel_rad_s: Optional[tuple[float, ...]] = None
    multiframe_n: int = 5
    comm_timeout_s: float = 0.5
    dry_run: bool = False
    move_to_ready_first: bool = True
    move_to_ready_speed_frac: float = 0.5
    log_steps: bool = False

    def __post_init__(self) -> None:
        if self.driver_mode not in DRIVER_PROFILES:
            raise ValueError(f"Unknown driver_mode '{self.driver_mode}' (expected one of {sorted(DRIVER_PROFILES)})")
        if self.policy_hz <= 0.0 or self.publish_hz <= 0.0:
            raise ValueError("policy_hz / publish_hz must be > 0")
        if abs(1.0 / self.policy_hz - DT) > 1e-9:
            raise ValueError(f"policy_hz must be {1.0 / DT:.1f} Hz to match the trained 20 Hz MDP (dt={DT})")
        ticks = self.publish_hz / self.policy_hz
        if abs(ticks - round(ticks)) > 1e-9 or round(ticks) < 1:
            raise ValueError("publish_hz must be an integer multiple of policy_hz")
        if self.override_max_vel_rad_s is not None:
            v = tuple(float(x) for x in self.override_max_vel_rad_s)
            if len(v) != 6:
                raise ValueError("override_max_vel_rad_s must have 6 entries")
            self.override_max_vel_rad_s = v
        eff = self.effective_max_vel_rad_s
        if self.driver_mode == "arm_io" and bool(np.any(eff < MAX_VEL_NOMINAL - 1e-9)):
            raise ValueError(
                "arm_io is only allowed with max_vel_rad_s >= [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s "
                f"(got {eff.tolist()}); the 20 Hz policy was trained for the arm_driver speed profile."
            )

    @property
    def effective_max_vel_rad_s(self) -> np.ndarray:
        if self.override_max_vel_rad_s is not None:
            return np.asarray(self.override_max_vel_rad_s, dtype=np.float64)
        return np.asarray(DRIVER_PROFILES[self.driver_mode]["max_vel_rad_s"], dtype=np.float64)

    @property
    def ticks_per_step(self) -> int:
        return int(round(self.publish_hz / self.policy_hz))

    @property
    def tick_dt_s(self) -> float:
        return 1.0 / float(self.publish_hz)


# =============================================================================
# Zero-loophole judge (same rules as PureRLPickPlace20HzEnv.step, §2.3)
# =============================================================================
class ZeroLoopholeJudge:
    """Per-substep accumulation, push/drag lift reset, 2-step lift streak, 21-step hold."""

    def __init__(self, model: mujoco.MjModel, ik: SO101AnalyticalIK, mon: SceneMonitor) -> None:
        self.model = model
        self.ik = ik
        self.mon = mon
        self._qadr_grip = int(ik.qadrs[5])
        self.reset()

    def reset(self) -> None:
        self.n_steps = 0
        self.has_lifted = False
        self.ever_lifted = False
        self.lift_streak = 0
        self.lift_reset_count = 0
        self.hold_steps = 0
        self.hold_steps_rule = 0
        self.max_hold_steps = 0
        self.is_success = False
        self.is_success_rule = False
        self.success_time_s: Optional[float] = None
        self.out_of_workspace = False
        self.episode_collision = False
        self.episode_robot_floor = False
        self.episode_monitor_hit = False
        self.min_monitor_clear_mm = 999.0
        self.margin_mm = -99.0
        self._reset_step_accumulators()

    def _reset_step_accumulators(self) -> None:
        self.k = 0
        self._any_robot_cube = False
        self._any_obstacle = False
        self._any_floor = False
        self._any_monitor = False

    def substep(self, data: mujoco.MjData, elapsed_s: float) -> None:
        self.k += 1
        c = self.mon.contacts(data)
        self._any_robot_cube |= c["robot_cube"]
        self._any_obstacle |= c["robot_obstacle"]
        self._any_floor |= c["robot_floor"]
        self._any_monitor |= c["monitor_hit"]
        if self.has_lifted and c["cube_floor"]:
            if (
                self.mon.cube_bottom_above_surface(data) <= PUSH_RESET_BOTTOM_M
                and not (self.mon.target_margin_mm(data) >= 0.0)
            ):
                self.has_lifted = False
                self.lift_streak = 0
                self.lift_reset_count += 1
        if self.k in MONITOR_CHECK_SUBSTEPS:
            self.min_monitor_clear_mm = min(self.min_monitor_clear_mm, self.mon.min_monitor_clearance_mm(data))
        if self.k >= FRAME_SKIP:
            self._end_of_step(data, elapsed_s)

    def _end_of_step(self, data: mujoco.MjData, elapsed_s: float) -> None:
        self.n_steps += 1
        self.episode_collision |= self._any_obstacle
        self.episode_robot_floor |= self._any_floor
        self.episode_monitor_hit |= self._any_monitor

        c_end = self.mon.contacts(data)
        both_jaws = bool(c_end["fixed"] and c_end["moving"])
        if both_jaws and self.mon.cube_bottom_above_surface(data) >= LIFT_HEIGHT_M:
            self.lift_streak += 1
        else:
            self.lift_streak = 0
        if self.lift_streak >= LIFT_STREAK_REQUIRED:
            self.has_lifted = True
            self.ever_lifted = True

        tcp = data.site_xpos[self.ik.sid_tcp].copy()
        cube = data.xpos[self.mon.cube_bid].copy()
        self.margin_mm = float(self.mon.target_margin_mm(data))
        resting_inside = bool(self.margin_mm >= 0.0 and self.mon.resting_on_floor(data))
        fully_released = bool(
            (not self._any_robot_cube)
            and data.qpos[self._qadr_grip] >= RELEASE_GRIP_RAD
            and float(np.linalg.norm(tcp - cube)) >= RELEASE_DIST_M
        )
        retreated = bool(float(np.linalg.norm(tcp[:2] - cube[:2])) >= RETREAT_DXY_M)
        base_ok = self.has_lifted and resting_inside and fully_released
        self.hold_steps = self.hold_steps + 1 if (base_ok and retreated) else 0
        self.hold_steps_rule = self.hold_steps_rule + 1 if base_ok else 0
        self.max_hold_steps = max(self.max_hold_steps, self.hold_steps)
        within_time = float(elapsed_s) <= EPISODE_TIME_LIMIT_S + 1e-9
        if within_time and self.hold_steps >= HOLD_STEPS_REQUIRED and not self.is_success:
            self.is_success = True
            self.success_time_s = float(elapsed_s)
        if within_time and self.hold_steps_rule >= HOLD_STEPS_REQUIRED:
            self.is_success_rule = True
        if (
            not (WS_LO[0] <= cube[0] <= WS_HI[0])
            or not (WS_LO[1] <= cube[1] <= WS_HI[1])
            or cube[2] < SURFACE_Z - 0.01
        ):
            self.out_of_workspace = True
        self._reset_step_accumulators()

    @property
    def done(self) -> bool:
        return bool(self.is_success or self.out_of_workspace)


# =============================================================================
# Offline EGL loopback backend (Gate 4 ①/②)
# =============================================================================
class PureRLLoopbackBackend:
    """MuJoCo loopback emulating the real ``arm_driver`` + ``/top_cam`` chain.

    * physics/model/spawn: an internal Clean ``PureRLPickPlace20HzEnv`` (nominal scene)
    * driver chain per 2 ms substep: latency queue (``round(latency_ms / 2 ms)``) ->
      ``vel_scale * MAX_VEL_NOMINAL`` rate limiter -> ``data.ctrl``
    * camera: ``MuJoCoStretchedTopCam`` 1280x720 -> 640x480 + lighting +-20 % + noise sigma 8
    * judge: ``ZeroLoopholeJudge`` (identical rules to the env)
    * optional rigid-cube encoder stop: ``q_meas[5] = max(q_meas[5], rigid_q5_fixed_rad)``
      while both jaws touch the cube.
    """

    is_simulated = True

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        latency_ms: float = 50.0,
        vel_scale: float = 0.7,
        rigid_q5_fixed_rad: Optional[float] = None,
        brightness_range: tuple[float, float] = (0.80, 1.20),
        noise_sigma: float = 8.0,
        cube_height_offset_m: float = 0.015,
        color: str = "green",
        allow_official_seeds: bool = False,
    ) -> None:
        self.env = PureRLPickPlace20HzEnv(
            config_path=config_path,
            dr_config=DRConfig.clean(),
            eval_mode=True,
            allow_official_seeds=allow_official_seeds,
        )
        self.model = self.env.model
        self.data = self.env.data
        self.ik = self.env.ik
        self.mon = self.env.mon
        self.q_ready = self.env.q_ready.copy()
        self.timestep = float(self.model.opt.timestep)

        self.latency_ms = float(latency_ms)
        self.vel_scale = float(vel_scale)
        self.rigid_q5_fixed_rad = None if rigid_q5_fixed_rad is None else float(rigid_q5_fixed_rad)
        self._delay_steps = int(round((self.latency_ms * 1e-3) / self.timestep))
        self._max_step = self.vel_scale * self.env.shield.max_vel * self.timestep

        mujoco.mj_forward(self.model, self.data)
        self.homography: HomographyCalibrator = calibrate_from_mujoco_camera(
            self.model, self.data, cube_height_offset_m=cube_height_offset_m
        )
        self.sim_cam = MuJoCoStretchedTopCam(
            self.model,
            capture_wh=(1280, 720),
            output_wh=(640, 480),
            brightness_range=brightness_range,
            noise_sigma=noise_sigma,
        )
        color_name = color or "green"
        self.vision = HybridCubeVision(
            homography=self.homography,
            mode="sim_mock",
            color_name=color_name,
            hsv_ranges=HSV_COLOR_PRESETS[color_name],
            sim_cam=self.sim_cam,
        )
        self.judge = ZeroLoopholeJudge(self.model, self.ik, self.mon)
        self._driver_cmd = self.q_ready.copy()
        self._cmd_queue: deque[np.ndarray] = deque([self.q_ready.copy()])
        self._last_target = self.q_ready.copy()
        self._t0 = 0.0
        self._spawn = (0.30, 0.0, 0.0)
        self._settle_extra_s = 0.0
        self.last_debug_image: Optional[np.ndarray] = None
        self.torque_enabled = False

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int) -> tuple[float, float, float]:
        _obs, info = self.env.reset(seed=int(seed), options={"reset_stage": "ready"})
        self._spawn = (float(info["spawn_xy"][0]), float(info["spawn_xy"][1]), float(info["spawn_yaw_rad"]))
        self.sim_cam.set_rng(int(seed) * 31 + 7)
        self._driver_cmd = self.q_ready.copy()
        self._cmd_queue = deque([self.q_ready.copy() for _ in range(max(1, self._delay_steps))])
        self._last_target = self.q_ready.copy()
        self._t0 = float(self.data.time)
        self._settle_extra_s = 0.0
        self.judge.reset()
        self.torque_enabled = True
        return self._spawn

    def reset_clock(self) -> None:
        """Episode t = 0 (called by the controller right after the init observation)."""
        self._t0 = float(self.data.time)
        self.judge.reset()

    @property
    def spawn(self) -> tuple[float, float, float]:
        return self._spawn

    # ------------------------------------------------------------- RobotBackend
    def get_joint_positions(self) -> np.ndarray:
        q = self.data.qpos[self.ik.qadrs].astype(np.float64).copy()
        if self.rigid_q5_fixed_rad is not None:
            c = self.mon.contacts(self.data)
            if c["fixed"] and c["moving"]:
                q[5] = max(float(q[5]), self.rigid_q5_fixed_rad)
        return q

    def get_time_s(self) -> float:
        return float(self.data.time - self._t0)

    def check_watchdog(self) -> None:
        return None

    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None:
        target = np.clip(np.asarray(q6, dtype=np.float64).reshape(6), self.ik.ranges[:, 0], self.ik.ranges[:, 1])
        self._last_target = target.copy()
        n_sub = int(round(float(dt_s) / self.timestep))
        for _ in range(n_sub):
            if self._delay_steps <= 0:
                delayed = target
            else:
                self._cmd_queue.append(target.copy())
                if len(self._cmd_queue) > self._delay_steps:
                    delayed = self._cmd_queue.popleft()
                else:
                    delayed = self._cmd_queue[0]
            self._driver_cmd = self._driver_cmd + np.clip(delayed - self._driver_cmd, -self._max_step, self._max_step)
            self.data.ctrl[self.ik.act_ids] = np.clip(self._driver_cmd, self.ik.ranges[:, 0], self.ik.ranges[:, 1])
            mujoco.mj_step(self.model, self.data)
            self.judge.substep(self.data, self.get_time_s())

    def get_camera_frame(self) -> Optional[np.ndarray]:
        return self.sim_cam.render_bgr(self.data, apply_perturbation=True)

    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]:
        return False, None, 0.0

    def publish_debug_image(self, frame_bgr: np.ndarray) -> None:
        self.last_debug_image = frame_bgr

    def enable_torque(self) -> bool:
        self.torque_enabled = True
        return True

    def disable_torque(self) -> None:
        self.torque_enabled = False

    # ------------------------------------------------------------- judge access
    def settle_after_episode(self, max_extra_s: float = 1.0) -> float:
        """Hold the last target (no new commands) so the physics judge observes the hold the
        vision check already confirmed; never exceeds the 30 s limit."""
        tick = DT
        extra = 0.0
        while (
            not self.judge.done
            and extra < float(max_extra_s) - 1e-9
            and self.get_time_s() + tick <= EPISODE_TIME_LIMIT_S + 1e-9
        ):
            self.send_joint_target(self._last_target, tick)
            extra += tick
        self._settle_extra_s = extra
        return extra

    def evaluate_sim_result(self) -> dict[str, Any]:
        j = self.judge
        if j.is_success:
            reason = "success_2s_hold"
        elif j.out_of_workspace:
            reason = "out_of_workspace"
        elif not j.ever_lifted:
            reason = "never_lifted"
        elif self.get_time_s() >= EPISODE_TIME_LIMIT_S - 1e-9:
            reason = "timeout_30s"
        elif j.margin_mm < 0.0:
            reason = "outside_target_square"
        else:
            reason = "hold_incomplete"
        return {
            "is_success": bool(j.is_success),
            "is_success_rule": bool(j.is_success_rule),
            "reason": reason,
            "success_time_s": j.success_time_s,
            "margin_mm": round(float(j.margin_mm), 3),
            "max_hold_steps": int(j.max_hold_steps),
            "elapsed_time_s": round(self.get_time_s(), 3),
            "abnormal_collision": bool(j.episode_collision),
            "robot_floor": bool(j.episode_robot_floor),
            "monitor_hit": bool(j.episode_monitor_hit),
            "min_monitor_clear_mm": round(float(j.min_monitor_clear_mm), 2),
            "has_lifted": bool(j.has_lifted),
            "ever_lifted": bool(j.ever_lifted),
            "lift_reset_count": int(j.lift_reset_count),
            "settle_extra_s": round(self._settle_extra_s, 3),
            "spawn": tuple(float(v) for v in self._spawn),
            "latency_ms": self.latency_ms,
            "vel_scale": self.vel_scale,
            "rigid_q5_fixed_rad": self.rigid_q5_fixed_rad,
        }

    def close(self) -> None:
        self.sim_cam.close()
        self.env.close()


# =============================================================================
# Controller
# =============================================================================
@dataclass
class PureRLEpisodeResult:
    success: bool
    reason: str
    elapsed_time_s: float
    n_steps: int
    actions: np.ndarray
    hold_steps: int
    effective_min_area_px: float
    init_contour_area_px: float
    shield_hard_steps: int = 0
    shield_vel_scaled_steps: int = 0
    deadline_overruns: int = 0
    vision_margin_mm: float = -99.0
    sim_metrics: dict[str, Any] = field(default_factory=dict)
    step_log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def rms_da(self) -> float:
        """Per-dimension RMS(Δa) (docs/archive/pure_rl_10hz_design.md §7.2)."""
        a = np.asarray(self.actions, dtype=np.float64).reshape(-1, ACTION_DIM)
        if a.shape[0] < 2:
            return 0.0
        return float(math.sqrt(float(np.sum(np.diff(a, axis=0) ** 2)) / (ACTION_DIM * (a.shape[0] - 1))))


class PureRLRealController:
    """Deadline-locked 20 Hz standard-SAC controller (sim loopback / ROS 2 real)."""

    def __init__(
        self,
        *,
        vision: HybridCubeVision,
        policy_path: str | Path | None = None,
        policy_model: Any = None,
        config: Optional[PureRLControllerConfig] = None,
        config_path: Optional[str | Path] = None,
        logger: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or PureRLControllerConfig()
        self.vision = vision
        self.log = logger or (lambda _msg: None)

        # Reference env: borrow its shield / IK / observation builder so the controller uses the
        # exact same parameters as training (config.yaml), not a hand-copied duplicate.
        self._ref_env = PureRLPickPlace20HzEnv(config_path=config_path, eval_mode=True)
        self.environment_version = self._ref_env.environment_version
        self.ik = self._ref_env.ik
        self.shield = self._ref_env.shield
        self.obs_builder = self._ref_env._obs_builder
        self.q_ready = self._ref_env.q_ready.copy()
        self._lo = self.ik.ranges[:, 0].copy()
        self._hi = self.ik.ranges[:, 1].copy()

        if policy_model is not None:
            self.policy = policy_model
        else:
            if policy_path is None:
                raise ValueError("policy_path or policy_model is required")
            self.policy = load_policy_for_deploy(policy_path, self.environment_version)
            self.log(f"[Policy] SAC.load(device='cpu') OK | environment_version={self.environment_version}")

    def close(self) -> None:
        self._ref_env.close()

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _is_sim(backend: Any) -> bool:
        return bool(getattr(backend, "is_simulated", False))

    def _predict(self, obs66: np.ndarray) -> np.ndarray:
        action, _ = self.policy.predict(obs66, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)

    def _publish(self, backend: Any, q: np.ndarray, *, deadline: Optional[float], is_dry: bool) -> None:
        """One publish tick. Sim: advances physics by tick_dt. Real: publish now, then sleep to the
        absolute tick deadline (no cumulative drift)."""
        if self._is_sim(backend):
            if not is_dry:
                backend.send_joint_target(q, self.config.tick_dt_s)
            return
        backend.send_joint_target(q, 0.0)  # ROS 2 backend skips publishing itself in dry-run
        if deadline is not None:
            remain = deadline - time.monotonic()
            if remain > 0.0:
                time.sleep(remain)

    def _check_target(self, q: np.ndarray) -> None:
        if not np.all(np.isfinite(q)):
            raise SafetyViolationError("Non-finite joint target from shield")
        if np.any(q < self._lo - 1e-6) or np.any(q > self._hi + 1e-6):
            raise SafetyViolationError(f"Joint target out of range: {np.round(q, 4).tolist()}")

    def _move_to_ready(self, backend: Any, q_from: np.ndarray, *, is_dry: bool) -> None:
        """Setup-only linear move (half nominal speed) to the trained ready pose."""
        dq = np.abs(self.q_ready - q_from)
        vmax = self.config.move_to_ready_speed_frac * np.minimum(MAX_VEL_NOMINAL, self.config.effective_max_vel_rad_s)
        dur = max(1.0, float(np.max(dq / np.maximum(vmax, 1e-6))))
        n = max(1, int(math.ceil(dur * self.config.publish_hz)))
        t_start = time.monotonic()
        for k in range(1, n + 1):
            backend.check_watchdog()
            q = q_from + (k / n) * (self.q_ready - q_from)
            self._check_target(q)
            self._publish(backend, q, deadline=t_start + k * self.config.tick_dt_s, is_dry=is_dry)
        n_settle = int(round(0.3 * self.config.publish_hz))
        t_start = time.monotonic()
        for k in range(1, n_settle + 1):
            self._publish(backend, self.q_ready, deadline=t_start + k * self.config.tick_dt_s, is_dry=is_dry)

    def _detect(self, backend: Any, frame: Optional[np.ndarray]) -> VisionDetection:
        if frame is None:
            return VisionDetection(detected=False, mode_used="no_frame")
        ydet, bbox, yconf = backend.get_yolo_detection()
        return self.vision.detect(frame, yolo_bbox=bbox, yolo_detected=ydet, yolo_conf=yconf)

    def _init_observation(self, backend: Any, q_hold: np.ndarray, *, is_dry: bool) -> VisionDetection:
        """5-frame median at the unoccluded ready pose (holding the command between frames)."""
        n = max(1, int(self.config.multiframe_n))
        flt = MultiFramePoseFilter(window_size=n)
        t_start = time.monotonic()
        for i in range(n):
            backend.check_watchdog()
            frame = backend.get_camera_frame()
            flt.push(self._detect(backend, frame))
            if i + 1 < n:
                self._publish(backend, q_hold, deadline=t_start + (i + 1) * self.config.tick_dt_s, is_dry=is_dry)
        return flt.aggregate()

    # ------------------------------------------------------------------ episode
    def run_episode(self, backend: Any, *, dry_run: Optional[bool] = None) -> PureRLEpisodeResult:
        cfg = self.config
        is_dry = cfg.dry_run if dry_run is None else bool(dry_run)
        is_sim = self._is_sim(backend)
        actions: list[np.ndarray] = []
        step_log: list[dict[str, Any]] = []
        hold_steps = 0
        eff_area = ADAPTIVE_AREA_CLIP_PX[1]
        init_area = 0.0
        shield_hard_steps = 0
        shield_vel_steps = 0
        overruns = 0
        vision_margin = -99.0
        t = 0

        def _result(success: bool, reason: str, elapsed: float) -> PureRLEpisodeResult:
            return PureRLEpisodeResult(
                success=success,
                reason=reason,
                elapsed_time_s=float(elapsed),
                n_steps=t,
                actions=np.asarray(actions, dtype=np.float32).reshape(-1, ACTION_DIM),
                hold_steps=hold_steps,
                effective_min_area_px=float(eff_area),
                init_contour_area_px=float(init_area),
                shield_hard_steps=shield_hard_steps,
                shield_vel_scaled_steps=shield_vel_steps,
                deadline_overruns=overruns,
                vision_margin_mm=float(vision_margin),
                step_log=step_log,
            )

        try:
            backend.check_watchdog()
            q_init = np.asarray(backend.get_joint_positions(), dtype=np.float64).reshape(6)
            far_from_ready = float(np.max(np.abs(q_init - self.q_ready))) > 0.02
            if far_from_ready and cfg.move_to_ready_first and not is_dry:
                self._move_to_ready(backend, q_init, is_dry=is_dry)
                far_from_ready = False
            cmd: CommandState = (
                self.shield.make_command_state(q_init) if (far_from_ready and is_dry) else self.shield.make_ready_state()
            )

            # ---- init observation + adaptive area threshold ----
            self.vision.reset_latch()
            init_det = self._init_observation(backend, cmd.q_cmd, is_dry=is_dry)
            if not init_det.detected:
                return _result(False, "initial_cube_not_detected", backend.get_time_s())
            init_area = float(init_det.contour_area_px)
            eff_area = float(np.clip(ADAPTIVE_AREA_SCALE * init_area, *ADAPTIVE_AREA_CLIP_PX))
            self.vision.latch.min_area_px = eff_area
            q0 = np.asarray(backend.get_joint_positions(), dtype=np.float64)
            # == env.reset() forced latch: obs_0 uses exactly this (5-frame median, is_latched=False)
            init_latch = self.vision.update_latch(init_det, self.shield.fk_tcp(q0)[:2], force=True)
            self.log(
                f"[Init] cube=({init_det.x_m * 1000:.1f}, {init_det.y_m * 1000:.1f}) mm "
                f"area={init_area:.1f}px -> effective_min_area_px={eff_area:.1f}"
            )
            if hasattr(backend, "reset_clock"):
                backend.reset_clock()

            prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
            q_prev: Optional[np.ndarray] = None
            hist: list[np.ndarray] = []
            miss_streak = 0
            prev_center: Optional[np.ndarray] = None
            loop_t0 = time.monotonic()
            max_steps = min(MAX_STEPS, int(round(cfg.max_time_s / DT)))

            while t < max_steps:
                step_t0 = loop_t0 + t * DT
                backend.check_watchdog()
                q_meas = np.asarray(backend.get_joint_positions(), dtype=np.float64).reshape(6)
                tcp_meas = self.shield.fk_tcp(q_meas)
                if float(backend.get_time_s()) >= cfg.max_time_s:
                    break
                if not hist:
                    # replicate padding (identical to env.reset)
                    snap0 = self.obs_builder.make_snap(q_meas, cmd.grip_cmd, prev_action)
                    hist = [snap0, snap0.copy()]

                # ---- 2. vision latch update ----
                frame = backend.get_camera_frame()
                det = self._detect(backend, frame)
                in_ready = bool(tcp_meas[0] <= READY_UNLATCH_X_MAX and tcp_meas[2] >= READY_UNLATCH_Z_MIN)
                area_ok = bool(det.detected and det.contour_area_px >= eff_area)
                if t == 0:
                    lat_xy, lat_yaw, is_latched = init_latch
                else:
                    lat_xy, lat_yaw, is_latched = self.vision.update_latch(
                        det, tcp_meas[:2], force=(in_ready and area_ok)
                    )

                # ---- 7. termination check (vision hold with 1-frame jitter tolerance) ----
                ref_xy = np.array([det.x_m, det.y_m]) if det.detected else np.asarray(lat_xy, dtype=np.float64)
                robot_released = bool(
                    q_meas[5] >= RELEASE_GRIP_RAD
                    and float(np.linalg.norm(tcp_meas[:2] - ref_xy)) >= RETREAT_DXY_M
                )
                vision_ok = False
                center: Optional[np.ndarray] = None
                if frame is not None and robot_released:
                    # reuse this tick's detection of the same frame (no second vision.detect pass)
                    in_tgt, vision_margin, tdet = self.vision.check_cube_in_target(frame, det=det)
                    center = np.array([tdet.x_m, tdet.y_m]) if tdet.detected else None
                    stable = bool(
                        center is not None
                        and prev_center is not None
                        and float(np.linalg.norm(center - prev_center)) < HOLD_MAX_CENTER_JUMP_M
                    )
                    vision_ok = bool(in_tgt and tdet.contour_area_px >= eff_area and stable)
                elif det.detected:
                    center = np.array([det.x_m, det.y_m], dtype=np.float64)
                if robot_released and vision_ok:
                    hold_steps += 1
                    miss_streak = 0
                elif robot_released and hold_steps >= 1:
                    miss_streak += 1  # pause (no false increment) on a single bad frame
                    if miss_streak >= 2:
                        hold_steps = 0
                        miss_streak = 0
                else:
                    hold_steps = 0
                    miss_streak = 0
                if vision_ok or hold_steps == 0:
                    prev_center = center
                if not is_sim and frame is not None:
                    status = f"t={t * DT:5.2f}s hold={hold_steps:02d}/{HOLD_STEPS_REQUIRED} miss={miss_streak}"
                    backend.publish_debug_image(
                        self.vision.draw_debug_overlay(frame, det, phase=0, tcp_xy=tcp_meas[:2], status_text=status)
                    )
                if hold_steps >= HOLD_STEPS_REQUIRED:
                    break

                # ---- 3. 66D observation (same ObservationBuilder as the env) ----
                obs66 = self.obs_builder.build(
                    q_meas=q_meas,
                    q_meas_prev=q_prev,
                    tcp_meas=tcp_meas,
                    tcp_cmd=cmd.tcp_cmd,
                    grip_cmd=cmd.grip_cmd,
                    latched_xy=np.asarray(lat_xy, dtype=np.float64),
                    latched_yaw=float(lat_yaw),
                    is_latched=bool(is_latched),
                    prev_action=prev_action,
                    elapsed_time_s=t * DT,
                    hist_t1=hist[0],
                    hist_t2=hist[1],
                    is_first_step=(t == 0),
                )

                # ---- 4. standard SB3 predict ----
                a = self._predict(obs66)

                # history push: snap(t) with a_{t-1} (env.step order)
                snap_t = self.obs_builder.make_snap(q_meas, cmd.grip_cmd, prev_action)
                hist = [snap_t, hist[0]]

                # ---- 5. shared safety shield ----
                res = self.shield.step(cmd, a, q_meas)
                q_from = cmd.q_cmd.copy()
                q_to = res.q_next.copy()
                self._check_target(q_to)
                cmd = res.state
                shield_hard_steps += int(res.shield_hard)
                shield_vel_steps += int(res.shield_vel_scale < 1.0)

                # ---- 6. 5-tick 100 Hz linear interpolation ----
                n_ticks = cfg.ticks_per_step
                for k in range(1, n_ticks + 1):
                    q_k = q_from + (k / n_ticks) * (q_to - q_from)
                    self._publish(backend, q_k, deadline=step_t0 + k * cfg.tick_dt_s, is_dry=is_dry)
                if not is_sim and time.monotonic() > step_t0 + DT + 0.010:
                    overruns += 1
                    loop_t0 = time.monotonic() - (t + 1) * DT  # re-anchor after an overrun

                actions.append(a.astype(np.float32))
                if cfg.log_steps:
                    step_log.append({
                        "t": t,
                        "a": [round(float(x), 4) for x in a],
                        "latched": bool(is_latched),
                        "det_area_px": round(float(det.contour_area_px), 1),
                        "shield_hard": bool(res.shield_hard),
                        "s_vel": round(float(res.shield_vel_scale), 4),
                        "hold": hold_steps,
                    })
                prev_action = a
                q_prev = q_meas
                t += 1

            elapsed = float(backend.get_time_s())
            if hold_steps >= HOLD_STEPS_REQUIRED:
                success, reason = True, "vision_hold_2s"
            elif t >= max_steps or elapsed >= cfg.max_time_s:
                success, reason = False, "timeout_30s"
            else:
                success, reason = False, "stopped"
            out = _result(success, reason, elapsed)

            if hasattr(backend, "evaluate_sim_result"):
                if hasattr(backend, "settle_after_episode") and not is_dry:
                    backend.settle_after_episode()
                out.sim_metrics = backend.evaluate_sim_result()
                out.success = bool(out.sim_metrics["is_success"])
                out.reason = f"{reason}|sim:{out.sim_metrics['reason']}"
            return out

        except (SafetyViolationError, CommunicationTimeoutError) as exc:
            self.log(f"[ABORT] {type(exc).__name__}: {exc}")
            if not is_dry:
                backend.disable_torque()
            return _result(False, f"aborted:{type(exc).__name__}:{exc}", backend.get_time_s())


# =============================================================================
# CLI
# =============================================================================
def _load_hsv(cfg_raw: dict[str, Any], color: Optional[str]) -> tuple[str, list[dict[str, list[int]]]]:
    vcfg = cfg_raw.get("vision", {}) or {}
    name = color or str(vcfg.get("color", "green"))
    presets = vcfg.get("hsv_presets") or HSV_COLOR_PRESETS
    if name in presets:
        return name, list(presets[name])
    if name not in HSV_COLOR_PRESETS:
        raise ValueError(f"Unknown cube color '{name}'")
    return name, list(HSV_COLOR_PRESETS[name])


def _resolve_policy(args: argparse.Namespace) -> Path:
    from .evaluate import resolve_policy_path

    return resolve_policy_path(args.run, args.policy, args.model)


def run_sim_loopback(args: argparse.Namespace) -> int:
    seeds = [int(args.seed) + i for i in range(int(args.n_episodes))]
    if any(s < 100 for s in seeds):
        raise SystemExit("Sim loopback CLI only accepts dev seeds >= 100 (Seed 0..9 is sealed for Gate 5).")
    cfg = PureRLControllerConfig(
        driver_mode=args.driver,
        color=args.color or None,
        override_max_vel_rad_s=tuple(args.max_vel) if args.max_vel else None,
    )
    backend = PureRLLoopbackBackend(
        latency_ms=float(args.latency_ms),
        vel_scale=float(args.vel_scale),
        rigid_q5_fixed_rad=args.rigid_q5,
        color=args.color or "green",
    )
    policy_path = _resolve_policy(args)
    ctrl = PureRLRealController(
        vision=backend.vision,
        policy_path=policy_path,
        config=cfg,
        logger=lambda m: print(m, flush=True),
    )
    n_ok = 0
    try:
        for s in seeds:
            spawn = backend.reset(s)
            res = ctrl.run_episode(backend)
            n_ok += int(res.success)
            print(
                f"[SimLoopback] seed={s} spawn=({spawn[0] * 1000:.1f},{spawn[1] * 1000:.1f})mm "
                f"success={res.success} reason={res.reason} steps={res.n_steps} rms_da={res.rms_da:.3f} "
                f"eff_area={res.effective_min_area_px:.1f}px",
                flush=True,
            )
    finally:
        ctrl.close()
        backend.close()
    print(f"[SimLoopback] {n_ok}/{len(seeds)} success (latency={args.latency_ms}ms vel_scale={args.vel_scale})", flush=True)
    return 0 if n_ok == len(seeds) else 1


def run_real(args: argparse.Namespace) -> int:
    from real_deploy.ros2_backend import ROS2RobotBackend  # rclpy imported lazily inside

    cfg_path = Path(args.config)
    cfg_raw = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}) or {}
    override = tuple(float(v) for v in args.max_vel) if args.max_vel else None
    if override is None:
        prof = ((cfg_raw.get("driver") or {}).get("profiles") or {}).get(args.driver) or {}
        if "max_vel_rad_s" in prof:
            override = tuple(float(v) for v in prof["max_vel_rad_s"])
    try:
        cfg = PureRLControllerConfig(
            driver_mode=args.driver,
            color=args.color or None,
            override_max_vel_rad_s=override,
            comm_timeout_s=float((cfg_raw.get("safety") or {}).get("comm_timeout_s", 0.5)),
            dry_run=bool(args.dry_run),
        )
    except ValueError as exc:
        print(f"[REFUSED] {exc}", flush=True)
        return 2
    vcfg = cfg_raw.get("vision", {}) or {}
    color, hsv = _load_hsv(cfg_raw, args.color or None)
    homography = HomographyCalibrator.load_yaml(args.homography)
    vision = HybridCubeVision(
        homography=homography,
        mode=str(args.vision_mode or vcfg.get("mode", "hybrid")),
        color_name=color,
        hsv_ranges=hsv,
        roi_pad_px=int(vcfg.get("roi_pad_px", 14)),
        min_contour_area_px=float(vcfg.get("min_contour_area_px", 80.0)),
        latch_min_dxy_m=float(vcfg.get("latch_min_dxy_m", 0.090)),
        latch_min_area_px=float(vcfg.get("latch_min_area_px", 200.0)),
        multiframe_n=int(vcfg.get("multiframe_n", 5)),
        fallback_to_hsv=bool(vcfg.get("fallback_to_hsv", True)),
    )
    ctrl = PureRLRealController(
        vision=vision,
        policy_path=_resolve_policy(args),
        config=cfg,
        logger=lambda m: print(m, flush=True),
    )
    backend = ROS2RobotBackend(
        driver=cfg.driver_mode,
        cube_class=str(vcfg.get("yolo_class_name", "cube1")),
        top_cam_topic=str(vcfg.get("top_cam_topic", "/top_cam")),
        comm_timeout_s=cfg.comm_timeout_s,
        dry_run=cfg.dry_run,
    )

    def _sigint(_signum: int, _frame: Any) -> None:
        print("\n[Signal] Interrupt -- disabling torque.", flush=True)
        backend.disable_torque()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sigint)
    try:
        backend.wait_for_ready(timeout_s=8.0, require_camera=True)
        if not cfg.dry_run:
            backend.enable_torque()
        backend.reset_clock()
        res = ctrl.run_episode(backend, dry_run=cfg.dry_run)
        print(
            f"[Real] success={res.success} reason={res.reason} elapsed={res.elapsed_time_s:.2f}s "
            f"steps={res.n_steps} hold={res.hold_steps} eff_area={res.effective_min_area_px:.1f}px "
            f"shield_hard={res.shield_hard_steps} vel_scaled={res.shield_vel_scaled_steps} "
            f"overruns={res.deadline_overruns} margin={res.vision_margin_mm:+.1f}mm rms_da={res.rms_da:.3f}",
            flush=True,
        )
        return 0 if res.success else 1
    except KeyboardInterrupt:
        return 130
    finally:
        ctrl.close()
        backend.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SO-101 20 Hz pure-RL controller (sim loopback / ROS 2 real)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sim-loopback", action="store_true", help="offline MuJoCo EGL loopback (default)")
    mode.add_argument("--real", action="store_true", help="live ROS 2 execution on the SO-101")
    mode.add_argument("--dry-run", action="store_true", help="live ROS 2 sensors, no torque / no targets")
    p.add_argument("--run", default="latest", help="outputs/<run> (latest = outputs/latest_run.txt)")
    p.add_argument("--model", choices=("best", "final", "converged"), default="best")
    p.add_argument("--policy", default=None, help="explicit policy .zip (overrides --run/--model)")
    p.add_argument("--driver", choices=tuple(DRIVER_PROFILES), default="arm_driver")
    p.add_argument("--color", type=str, default="", help="cube color preset override")
    p.add_argument("--latency-ms", type=float, default=50.0, help="loopback command latency (ms)")
    p.add_argument("--vel-scale", type=float, default=0.7, help="loopback driver speed scale")
    p.add_argument("--rigid-q5", type=float, default=None, help="loopback rigid-cube q5 encoder stop (rad)")
    p.add_argument("--seed", type=int, default=100, help="loopback dev seed (>= 100)")
    p.add_argument("--n-episodes", type=int, default=1)
    p.add_argument("--max-vel", type=float, nargs=6, default=None, help="override driver max_vel_rad_s (6 values)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML))
    p.add_argument("--homography", type=str, default=str(DEFAULT_HOMOGRAPHY_YAML))
    p.add_argument("--vision-mode", choices=("", "hybrid", "hsv_only"), default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch

    torch.set_num_threads(1)
    args = build_arg_parser().parse_args(argv)
    if args.real or args.dry_run:
        return run_real(args)
    return run_sim_loopback(args)


if __name__ == "__main__":
    sys.exit(main())
