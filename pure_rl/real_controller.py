#!/usr/bin/env python3
"""20 Hz real-robot policy runner and MuJoCo loopback."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import mujoco
import numpy as np
import yaml

from . import PROJECT_ROOT
from .env import (
    ACTION_DIM,
    FRAME_SKIP,
    DRConfig,
    PureRLPickPlace20HzEnv,
)
from .judge import PickPlaceJudge, SimStepContacts, StepFacts, cube_xy_in_workspace, within_time
from .kinematics import CUBE_HALF
from .latency import JOINT_STATE_PERIOD_S
from .observation import ACTOR_OBS_SIZE
from .action import DRIVER_CONTROL_HZ, DRIVER_MAX_VEL_RAD_S, ActionInterface, driver_rate_limit
from .vision import cube_top_visible
from .timing import CONTROL_HZ, DT, EPISODE_TIME_LIMIT_S, MAX_STEPS

from real_deploy.homography_calib import (  # noqa: E402
    HSV_COLOR_PRESETS,
    HomographyCalibrator,
    calibrate_from_mujoco_camera,
)
from real_deploy.hybrid_vision import (  # noqa: E402
    HybridCubeVision,
    MuJoCoStretchedTopCam,
    VisionDetection,
)
from real_deploy.ros2_backend import (  # noqa: E402
    DRIVER_PROFILES,
    CommunicationTimeoutError,
    SafetyViolationError,
)

DEFAULT_CONFIG_YAML = PROJECT_ROOT / "real_deploy" / "config" / "real_deploy.yaml"
DEFAULT_REAL_HOMOGRAPHY_YAML = PROJECT_ROOT / "real_deploy" / "config" / "homography_real.yaml"
ENCODER_STEP_RAD = math.tau / 4096  # week6 joints.yaml feetech.ticks_per_rev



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
    if obs_shape != (ACTOR_OBS_SIZE,):
        raise ValueError(f"Policy observation shape {obs_shape} != ({ACTOR_OBS_SIZE},)")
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
    comm_timeout_s: float = 0.5
    dry_run: bool = False
    move_to_ready_first: bool = True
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
        if not np.all(np.isfinite(eff) & (eff > 0)):
            raise ValueError("Driver velocity limits must be finite and positive")
        if self.driver_mode == "arm_io" and bool(np.any(eff < DRIVER_MAX_VEL_RAD_S - 1e-9)):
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
class PureRLLoopbackBackend:
    """Simulate the week6 driver and week7 camera and state sample ages."""

    is_simulated = True

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        dr_config: Optional[DRConfig] = None,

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
        self.ik = self.env.action_interface
        self.mon = self.env.mon
        self.q_ready = self.env.q_ready.copy()
        self.timestep = float(self.model.opt.timestep)

        self.dr_config = dr_config if dr_config is not None else DRConfig.latency()
        self._driver_phase = 0

        mujoco.mj_forward(self.model, self.data)
        self.homography: HomographyCalibrator = calibrate_from_mujoco_camera(
            self.model, self.data, cube_height_offset_m=2 * CUBE_HALF  # PDF cube top above board
        )
        self.sim_cam = MuJoCoStretchedTopCam(
            self.model,
            capture_wh=(1280, 720),
            output_wh=(640, 480),
        )
        color_name = color or "green"
        self.vision = HybridCubeVision(
            homography=self.homography,
            mode="sim_mock",
            color_name=color_name,
            hsv_ranges=HSV_COLOR_PRESETS[color_name],
            sim_cam=self.sim_cam,
        )
        self._step_contacts = SimStepContacts(self.mon)
        self._vision_data = mujoco.MjData(self.model)
        self._vision_read_substep = self._joint_read_substep = FRAME_SKIP
        self._start_episode_judgement()
        self._t0 = 0.0
        self._spawn = (0.30, 0.0, 0.0)
        self.last_debug_image: Optional[np.ndarray] = None
        self.torque_enabled = False

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int) -> tuple[float, float, float]:
        _obs, info = self.env.reset(seed=int(seed), options={"reset_stage": "ready"})
        self._spawn = (float(info["spawn_xy"][0]), float(info["spawn_xy"][1]), float(info["spawn_yaw_rad"]))
        rng = np.random.default_rng([seed, 101])
        self._vision_read_substep, self._joint_read_substep = self.dr_config.sample_read_substeps(rng, self.timestep)
        self._t0 = float(self.data.time)
        self._driver_phase = 0
        self._start_episode_judgement()
        self.torque_enabled = True
        return self._spawn

    def reset_clock(self) -> None:
        """Episode t = 0 (called by the controller right after the init observation)."""
        self._t0 = float(self.data.time)
        self._start_episode_judgement()
        self._judge_active = True

    def _start_episode_judgement(self) -> None:
        self.judge = PickPlaceJudge()
        self._step_contacts.clear()
        self._substeps = 0
        self._judge_active = False
        self._margin_mm = self.mon.target_margin_mm(self.data)
        self._min_monitor_clear_mm = self.mon.min_monitor_clearance_mm(self.data)
        self._robot_floor = False
        self._monitor_hit = False
        self._joint_sample = self.get_joint_positions()
        self._capture_camera_state()

    @property
    def spawn(self) -> tuple[float, float, float]:
        return self._spawn

    # ------------------------------------------------------------- RobotBackend
    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.ik.qadr]

    def get_joint_observation(self) -> np.ndarray:
        return self._joint_sample.copy()

    def _capture_camera_state(self) -> None:
        self._vision_data.qpos[:] = self.data.qpos
        mujoco.mj_forward(self.model, self._vision_data)

    def _capture_observation(self, substep: int) -> None:
        if substep == self._joint_read_substep:
            self._joint_sample = self.get_joint_positions()
        if substep == self._vision_read_substep:
            self._capture_camera_state()

    def get_time_s(self) -> float:
        return float(self.data.time - self._t0)

    def check_watchdog(self) -> None:
        return None

    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None:
        target = np.clip(np.asarray(q6, dtype=np.float64).reshape(6), self.ik.ranges[:, 0], self.ik.ranges[:, 1])
        n_sub = int(round(float(dt_s) / self.timestep))
        for _ in range(n_sub):
            if self._judge_active and self.judge.done:
                break
            if self._judge_active and self._substeps == 0:
                self._capture_observation(0)
            if self._driver_phase == 0:
                self.data.ctrl[self.env.act_ids] = driver_rate_limit(
                    self.data.ctrl[self.env.act_ids], target, self.env._driver_dt
                )
            self._driver_phase = (self._driver_phase + 1) % self.env._driver_substeps
            mujoco.mj_step(self.model, self.data)

            if not self._judge_active:
                continue
            self._step_contacts.observe_substep(self.data)
            self._substeps += 1
            self._capture_observation(self._substeps)
            if self._substeps == FRAME_SKIP:
                mujoco.mj_kinematics(self.model, self.data)
                visible, _ = cube_top_visible(self.model, self.data)
                facts = self._step_contacts.finish(self.data, visible)
                self.judge.advance(facts)
                self._substeps = 0
                self._margin_mm = facts.margin_mm
                self._min_monitor_clear_mm = min(
                    self._min_monitor_clear_mm, self.mon.min_monitor_clearance_mm(self.data)
                )
                self._robot_floor |= facts.robot_floor
                self._monitor_hit |= facts.robot_monitor

    def get_camera_frame(self) -> Optional[np.ndarray]:
        return self.sim_cam.render_bgr(self._vision_data)

    def cube_visibility(self) -> bool:
        return cube_top_visible(self.model, self._vision_data)[0]

    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]:
        return self.cube_visibility(), None, 0.0

    def publish_debug_image(self, frame_bgr: np.ndarray) -> None:
        self.last_debug_image = frame_bgr

    def enable_torque(self) -> bool:
        self.torque_enabled = True
        return True

    def disable_torque(self) -> None:
        self.torque_enabled = False

    # ------------------------------------------------------------- judge access
    def evaluate_sim_result(self) -> dict[str, Any]:
        j = self.judge
        if j.success:
            reason = "success_2s_hold"
        elif j.failure_reason:
            reason = j.failure_reason
        elif not j.ever_lifted:
            reason = "never_lifted"
        elif self.get_time_s() >= EPISODE_TIME_LIMIT_S - 1e-9:
            reason = "timeout_30s"
        elif self._margin_mm < 0.0:
            reason = "outside_target_square"
        else:
            reason = "hold_incomplete"
        return {
            "is_success": bool(j.success),
            "is_success_rule": bool(j.success),
            "reason": reason,
            "success_time_s": (j.n_steps * DT if j.success else None),
            "margin_mm": round(float(self._margin_mm), 3),
            "max_hold_steps": int(j.max_hold_steps),
            "elapsed_time_s": round(self.get_time_s(), 3),
            "abnormal_collision": bool(j.collision),
            "robot_floor": bool(self._robot_floor),
            "monitor_hit": bool(self._monitor_hit),
            "min_monitor_clear_mm": round(float(self._min_monitor_clear_mm), 2),
            "has_lifted": bool(j.lifted),
            "ever_lifted": bool(j.ever_lifted),
            "lift_reset_count": int(j.lift_reset_count),
            "spawn": self._spawn,
            "vision_latency_s": (FRAME_SKIP - self._vision_read_substep) * self.timestep,
            "joint_latency_s": (FRAME_SKIP - self._joint_read_substep) * self.timestep,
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
    init_contour_area_px: float
    collision_rejected_steps: int = 0
    ik_rejected_steps: int = 0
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

        # Share the model, action interface and observation builder with the environment.
        self._ref_env = PureRLPickPlace20HzEnv(config_path=config_path, eval_mode=True)
        self.environment_version = self._ref_env.environment_version
        self.ik = self._ref_env.action_interface
        self._model_qpos = self._ref_env.model.qpos0.copy()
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

    def _predict(self, actor_obs: np.ndarray) -> np.ndarray:
        action, _ = self.policy.predict(actor_obs, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)

    def _publish(self, backend: Any, q: np.ndarray, *, deadline: Optional[float], is_dry: bool) -> None:
        """One publish tick. Sim: advances physics by tick_dt. Real: publish now, then sleep to the
        absolute tick deadline (no cumulative drift)."""
        if self._is_sim(backend):
            if not is_dry:
                backend.send_joint_target(q, self.config.tick_dt_s)
            return
        if not is_dry:
            backend.send_joint_target(q, 0.0)
        if deadline is not None:
            remain = deadline - time.monotonic()
            if remain > 0.0:
                time.sleep(remain)

    def _check_target(self, q: np.ndarray) -> None:
        if not np.all(np.isfinite(q)):
            raise SafetyViolationError("Non-finite joint target")
        if np.any(q < self._lo - 1e-6) or np.any(q > self._hi + 1e-6):
            raise SafetyViolationError(f"Joint target out of range: {np.round(q, 4).tolist()}")

    def _move_to_ready(self, backend: Any, q_from: np.ndarray) -> None:
        """Send the course ready setpoint and wait for encoder feedback before the episode."""
        travel_s = float(np.max(np.abs(self.q_ready - q_from) / self.config.effective_max_vel_rad_s))
        timeout_s = travel_s + self.config.comm_timeout_s + JOINT_STATE_PERIOD_S
        deadline = time.monotonic() + timeout_s
        self._check_target(self.q_ready)
        while time.monotonic() < deadline:
            backend.check_watchdog()
            next_tick = time.monotonic() + self.config.tick_dt_s
            self._publish(backend, self.q_ready, deadline=next_tick, is_dry=False)
            if np.all(np.abs(backend.get_joint_positions() - self.q_ready) <= ENCODER_STEP_RAD):
                return
        raise SafetyViolationError("Ready pose was not reached")

    def move_to_ready(self, backend: Any) -> None:
        """Real robot, torque on: drive to the ready pose (config task.ready_qpos, e.g. ready pose A) unless the
        encoders are already there."""
        q = np.asarray(backend.get_joint_positions(), dtype=np.float64).reshape(6)
        if np.any(np.abs(q - self.q_ready) > ENCODER_STEP_RAD):
            self._move_to_ready(backend, q)

    def hold_ready(self, backend: Any, stop: threading.Event) -> None:
        """Keep publishing the ready setpoint until ``stop`` is set (arm_driver drops a target older than
        300 ms, so the pose is held by a steady command stream while the operator places the cube)."""
        self._check_target(self.q_ready)
        while not stop.is_set():
            backend.check_watchdog()
            self._publish(backend, self.q_ready, deadline=time.monotonic() + self.config.tick_dt_s, is_dry=False)

    def _detect(self, backend: Any, frame: Optional[np.ndarray]) -> VisionDetection:
        if frame is None:
            return VisionDetection(detected=False, mode_used="no_frame")
        ydet, bbox, yconf = backend.get_yolo_detection()
        if not ydet:
            return VisionDetection(detected=False, mode_used="yolo_not_detected")
        return self.vision.detect(frame, yolo_bbox=bbox, yolo_detected=ydet, yolo_conf=yconf)

    # ------------------------------------------------------------------ episode
    def run_episode(self, backend: Any, *, dry_run: Optional[bool] = None) -> PureRLEpisodeResult:
        cfg = self.config
        is_dry = cfg.dry_run if dry_run is None else bool(dry_run)
        is_sim = self._is_sim(backend)
        actions: list[np.ndarray] = []
        step_log: list[dict[str, Any]] = []
        judge = getattr(backend, "judge", PickPlaceJudge())
        init_area = 0.0
        collision_rejected_steps = 0
        ik_rejected_steps = 0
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
                hold_steps=judge.hold_steps,
                init_contour_area_px=float(init_area),
                collision_rejected_steps=collision_rejected_steps,
                ik_rejected_steps=ik_rejected_steps,
                deadline_overruns=overruns,
                vision_margin_mm=float(vision_margin),
                step_log=step_log,
            )

        try:
            backend.check_watchdog()
            q_init = np.asarray(backend.get_joint_positions(), dtype=np.float64).reshape(6)
            far_from_ready = bool(np.any(np.abs(q_init - self.q_ready) > ENCODER_STEP_RAD))
            if far_from_ready and not is_dry:
                if not cfg.move_to_ready_first or is_sim:
                    raise SafetyViolationError("Start the episode from the ready pose")
                self._move_to_ready(backend, q_init)
                far_from_ready = False
            q_target = q_init.copy() if far_from_ready and is_dry else self.q_ready.copy()

            self.vision.reset_observation()
            if hasattr(backend, "reset_clock"):
                backend.reset_clock()
                judge = getattr(backend, "judge", judge)

            prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
            q_prev: Optional[np.ndarray] = None
            hist: list[np.ndarray] = []
            loop_t0 = time.monotonic()
            time_limit = min(cfg.max_time_s, EPISODE_TIME_LIMIT_S)
            max_steps = min(MAX_STEPS, int(time_limit / DT + 1e-9))  # Clock and division roundoff

            while t < max_steps and not judge.done:
                step_t0 = loop_t0 + t * DT
                backend.check_watchdog()
                q_meas = np.asarray(backend.get_joint_positions(), dtype=np.float64).reshape(6)
                tcp_meas = self.ik.eef_for_joints(q_meas)
                q_obs = backend.get_joint_observation() if hasattr(backend, "get_joint_observation") else q_meas
                tcp_obs = self.ik.eef_for_joints(q_obs)
                if backend.get_time_s() >= time_limit:
                    break
                if not hist:
                    # replicate padding (identical to env.reset)
                    snap0 = self.obs_builder.make_snap(q_obs, prev_action)
                    hist = [snap0, snap0.copy()]

                frame = backend.get_camera_frame()
                det = self._detect(backend, frame)
                if t == 0:
                    init_area = det.contour_area_px
                lat_xy, lat_yaw, all_visible = self.vision.update_observation(det)

                if not is_sim and frame is not None:
                    if all_visible:
                        _, vision_margin, _ = self.vision.check_cube_in_target(frame, det=det)
                    status = f"t={t * DT:5.2f}s hold={judge.hold_steps}"
                    backend.publish_debug_image(
                        self.vision.draw_debug_overlay(frame, det, phase=0, tcp_xy=tcp_meas[:2], status_text=status)
                    )

                # ---- 3. 57D observation (same ObservationBuilder as the env) ----
                actor_obs = self.obs_builder.build(
                    q_meas=q_obs,
                    q_meas_prev=q_prev,
                    tcp_meas=tcp_obs,
                    cube_xy=np.asarray(lat_xy, dtype=np.float64),
                    cube_yaw=float(lat_yaw),
                    all_visible=all_visible,
                    prev_action=prev_action,
                    elapsed_time_s=t * DT,
                    history=hist,
                )

                # ---- 4. standard SB3 predict ----
                a = self._predict(actor_obs)

                # history push: snap(t) with a_{t-1} (env.step order)
                snap_t = self.obs_builder.make_snap(q_obs, prev_action)
                hist = [snap_t, hist[0]]

                # Rebuild robot geometry from measured joints for IK and obstacle queries.
                self._model_qpos[self.ik.qadr] = q_meas
                res = self.ik.compute_target(self._model_qpos, a, q_meas, tcp_meas, q_target)
                q_target = res.q_target
                self._check_target(q_target)
                collision_rejected_steps += int(res.collision_rejected)
                ik_rejected_steps += int(res.ik_rejected)

                if not is_sim and backend.get_time_s() + DT > time_limit:
                    break
                for k in range(1, cfg.ticks_per_step + 1):
                    self._publish(backend, q_target, deadline=step_t0 + k * cfg.tick_dt_s, is_dry=is_dry)
                if not is_sim:
                    if hasattr(backend, "get_step_facts"):
                        facts = backend.get_step_facts()
                    else:
                        # TODO(source): ROS joint states and top-camera detections do not measure
                        # jaw, floor or obstacle contacts. Obtain qualified hardware contact facts.
                        facts = StepFacts()
                    if all_visible:
                        facts.out_of_workspace |= not cube_xy_in_workspace(lat_xy)
                    facts.all_visible = bool(backend.get_yolo_detection()[0])
                    judge.advance(facts)
                if not is_sim and time.monotonic() > step_t0 + DT + cfg.tick_dt_s:
                    overruns += 1
                    loop_t0 = time.monotonic() - (t + 1) * DT  # re-anchor after an overrun

                actions.append(a.astype(np.float32))
                if cfg.log_steps:
                    step_log.append({
                        "t": t,
                        "a": [round(float(x), 4) for x in a],
                        "all_visible": all_visible,
                        "det_area_px": round(float(det.contour_area_px), 1),
                        "collision_rejected": res.collision_rejected,
                        "ik_rejected": res.ik_rejected,
                        "hold": judge.hold_steps,
                    })
                prev_action = a
                q_prev = q_obs
                t += 1

            elapsed = float(backend.get_time_s())
            if judge.success and within_time(elapsed):
                success, reason = True, "success_2s_hold"
            elif judge.failure_reason:
                success, reason = False, judge.failure_reason
            elif not is_sim and not hasattr(backend, "get_step_facts"):
                success, reason = False, "contact_telemetry_unavailable"
            else:
                success, reason = False, "timeout_30s"
            out = _result(success, reason, elapsed)
            if hasattr(backend, "evaluate_sim_result"):
                out.sim_metrics = backend.evaluate_sim_result()
                out.success = bool(out.sim_metrics["is_success"])
                out.reason = str(out.sim_metrics["reason"])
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
        config_path=args.env_config,
        dr_config=DRConfig.clean() if args.clean_sensors else DRConfig.latency(),
        color=args.color or "green",
    )
    policy_path = _resolve_policy(args)
    ctrl = PureRLRealController(
        vision=backend.vision,
        policy_path=policy_path,
        config=cfg,
        config_path=args.env_config,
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
                f"success={res.success} reason={res.reason} steps={res.n_steps} rms_da={res.rms_da:.3f}",
                flush=True,
            )
    finally:
        ctrl.close()
        backend.close()
    print(f"[SimLoopback] {n_ok}/{len(seeds)} success", flush=True)
    return 0 if n_ok == len(seeds) else 1


def _print_real_result(res: PureRLEpisodeResult, trial: Optional[int] = None) -> None:
    tag = "[Real]" if trial is None else f"[Real trial {trial}]"
    print(
        f"{tag} success={res.success} reason={res.reason} elapsed={res.elapsed_time_s:.2f}s "
        f"collision_rejected={res.collision_rejected_steps} ik_rejected={res.ik_rejected_steps} "
        f"overruns={res.deadline_overruns} margin={res.vision_margin_mm:+.1f}mm rms_da={res.rms_da:.3f}",
        flush=True,
    )


def run_real(args: argparse.Namespace) -> int:
    from real_deploy.ros2_backend import ROS2RobotBackend  # rclpy imported lazily inside

    cfg_path = Path(args.config)
    cfg_raw = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}) or {}
    control = cfg_raw.get("control") or {}
    override = tuple(float(v) for v in args.max_vel) if args.max_vel else None
    if override is None:
        prof = ((cfg_raw.get("driver") or {}).get("profiles") or {}).get(args.driver) or {}
        if "max_vel_rad_s" in prof:
            override = tuple(float(v) for v in prof["max_vel_rad_s"])
    try:
        cfg = PureRLControllerConfig(
            driver_mode=args.driver,
            policy_hz=float(control.get("policy_hz", CONTROL_HZ)),
            publish_hz=float(control.get("publish_hz", DRIVER_CONTROL_HZ)),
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
    homography_path = PROJECT_ROOT / (args.homography or vcfg.get("homography_path") or DEFAULT_REAL_HOMOGRAPHY_YAML)
    try:
        homography = HomographyCalibrator.load_yaml(homography_path)
        if homography.metadata.get("source") not in {"interactive_click", "points_json"}:
            raise ValueError("a calibration from real checkerboard observations is required")
        if homography.metrics is None or not homography.metrics.passed or not np.all(np.isfinite(homography.H_px_to_m)):
            raise ValueError("the checkerboard calibration must pass reprojection validation")
        height = homography.default_cube_height_offset_m
        camera = homography.camera_pos_world
        if not np.isfinite(height) or height < 0:
            raise ValueError("parallax height must be finite and non-negative")
        if height and (
            homography.metadata.get("camera_position_measured") is not True
            or camera is None or not np.all(np.isfinite(camera))
            or camera[2] <= homography.surface_z_m + height
        ):
            raise ValueError("parallax correction requires a measured camera position above the projection plane")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, np.linalg.LinAlgError) as exc:
        print(f"[REFUSED] Camera calibration {homography_path}: {exc}. Run python -m real_deploy.homography_calib --ros-snapshot", flush=True)
        return 2
    vision = HybridCubeVision(
        homography=homography,
        mode=str(args.vision_mode or vcfg.get("mode", "hybrid")),
        color_name=color,
        hsv_ranges=hsv,
        fallback_to_hsv=bool(vcfg.get("fallback_to_hsv", True)),
    )
    ctrl = PureRLRealController(
        vision=vision,
        policy_path=_resolve_policy(args),
        config=cfg,
        config_path=args.env_config,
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
        if cfg.dry_run or args.no_wait:
            backend.reset_clock()
            res = ctrl.run_episode(backend, dry_run=cfg.dry_run)
            _print_real_result(res)
            return 0 if res.success else 1
        # Trials: drive to the ready pose, hold it until Enter, then run the policy at once (episode clock
        # starts at Enter). After each trial the arm returns to the ready pose for the next one.
        n_ok = trial = 0
        while args.trials <= 0 or trial < args.trials:
            ctrl.move_to_ready(backend)
            stop = threading.Event()
            holder = threading.Thread(target=ctrl.hold_ready, args=(backend, stop), daemon=True)
            holder.start()
            try:
                answer = input(f"[Ready] Ready pose reached. Place the cube, then Enter = trial {trial + 1}, q = quit: ")
            except EOFError:
                answer = "q"
            finally:
                stop.set()
                holder.join()
            if answer.strip().lower() in ("q", "quit", "exit"):
                break
            trial += 1
            backend.reset_clock()
            res = ctrl.run_episode(backend, dry_run=False)
            n_ok += int(res.success)
            _print_real_result(res, trial)
            if res.reason.startswith("aborted:"):
                break  # torque was disabled by the abort
        print(f"[Real] {n_ok}/{trial} success", flush=True)
        return 0 if trial and n_ok == trial else 1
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
    p.add_argument("--clean-sensors", action="store_true", help="loopback with zero observation latency")
    p.add_argument("--seed", type=int, default=100, help="loopback dev seed (>= 100)")
    p.add_argument("--n-episodes", type=int, default=1)
    p.add_argument("--max-vel", type=float, nargs=6, default=None, help="override driver max_vel_rad_s (6 values)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML))
    p.add_argument("--homography", type=Path, default=None, help="Override the configured camera homography")
    p.add_argument("--vision-mode", choices=("", "hybrid", "hsv_only"), default="")
    p.add_argument("--env-config", type=str, default=None,
                   help="training config of the policy (ready pose task.ready_qpos, action mode); default pure_rl/config.yaml")
    p.add_argument("--trials", type=int, default=0, help="--real: number of Enter-started trials (0 = until q)")
    p.add_argument("--no-wait", action="store_true", help="--real: start one episode at once, without the Enter prompt")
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
