"""PureRLPickPlace10HzEnv: Week-11-aligned 10 Hz 6-DOF Pick-and-Place environment.

- Single 1D observation space: ``Box(-1.0, 1.0, (66,), float32)`` (100% real-sensor only).
- Action space: ``Box(-1.0, 1.0, (6,), float32)`` -> 6D delta-pose + gripper through
  ``SafetyShield`` -> 50-substep linear interpolation in MuJoCo.
- Zero-loophole success judge (§2.3) + Monotone potential reward (§3.4).
- Environment-internal Mixed-Stage Reverse Reset curriculum + gradual DR ramp-up (§4.2) so
  standard SB3 ``SAC("MlpPolicy", ...)`` trains end-to-end without demos or custom algorithms.
  Phase 2C adds two training-only bridge stages between ``pre_grasp`` and ``grasped_lifted``:
  ``grasp_pocket`` (open jaws around the floor cube) and ``grasp_closed`` (jaws closed, not lifted);
  both leave the lift milestone unpaid so it must be earned by actually lifting.
  Evaluation mode (``eval_mode=True``) ALWAYS resets to 100% normal ``ready`` pose.
- ``obs_mode="privileged", honest_privileged_xy=True`` (Vision-Honest 91D masking, teacher only): same
  91D layout / ``TEACHER_ENV_VERSION``, but the cube XY / XY velocity / yaw / target margin in
  ``obs[66:91]`` come from the vision latch (or the jaw pocket while both jaws hold the cube).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from . import DEFAULT_CONFIG_PATH, PROJECT_ROOT
from .kinematics import (
    CUBE_CENTER_Z,
    CUBE_HALF,
    SPAWN_X,
    SPAWN_Y,
    SURFACE_Z,
    TARGET_HALF,
    TARGET_XY,
    SceneMonitor,
    SO101AnalyticalIK,
    yaw_mod_90,
)
from .observation import (
    HONEST_OBS_SIZE,
    HONEST_TEACHER_ENV_VERSION,
    OBS_MODES,
    OBSERVATION_SIZE,
    PRIVILEGED_OBS_SIZE,
    TEACHER_ENV_VERSION,
    WS_HI,
    WS_LO,
    ObservationBuilder,
    build_honest_extra_10d,
    build_privileged_extra_25d,
)
from .reward import (
    PotentialInput,
    RewardStepInput,
    RewardWeights,
    compute_potential,
    compute_step_reward,
)
from .shield import (
    ACTION_SCALE,
    DT,
    GRIP_BOUNDS_RAD,
    MAX_TCP_LEAD_M,
    MAX_VEL_NOMINAL,
    MIN_MONITOR_CLEARANCE_MM,
    PITCH_BOUNDS_RAD,
    Q4_BOUNDS_RAD,
    READY_GRIP_RAD,
    READY_PITCH_RAD,
    READY_Q4_RAD,
    READY_TCP,
    TCP_BOUNDS_HI,
    TCP_BOUNDS_LO,
    CommandState,
    SafetyShield,
    solve_nearest,
)

ACTION_DIM = 6
FRAME_SKIP = 50
MAX_STEPS = 300
EPISODE_TIME_LIMIT_S = 30.0
OFFICIAL_SEED_RANGE = (0, 10)

# Judge thresholds (§2.3)
LIFT_HEIGHT_M = 0.025
LIFT_STREAK_REQUIRED = 2
PUSH_RESET_BOTTOM_M = 0.002
RELEASE_GRIP_RAD = 0.25
RELEASE_DIST_M = 0.035
RETREAT_DXY_M = 0.090
HOLD_STEPS_REQUIRED = 21
MONITOR_CHECK_SUBSTEPS = (25, 50)

# Vision latching (§3.3 ③)
UNLATCH_DXY_M = 0.090
READY_UNLATCH_X_MAX = 0.235
READY_UNLATCH_Z_MIN = 0.120

# Empty-grip perturbation (Phase C DR / Gate 3)
EMPTY_GRIP_Z_MAX = SURFACE_Z + 0.055
EMPTY_GRIP_GRIP_MIN = 0.30
EMPTY_GRIP_DISP_RANGE_M = (0.012, 0.018)
EMPTY_GRIP_BOX_LO = np.array([0.255, -0.080], dtype=np.float64)
EMPTY_GRIP_BOX_HI = np.array([0.345, 0.080], dtype=np.float64)
EMPTY_GRIP_MIN_TCP_DIST_M = 0.025
RIGID_Q5_STOP_RANGE = (0.05, 0.15)

RESET_STAGES = (
    "ready",
    "pre_grasp",
    "grasp_pocket",
    "grasp_closed",
    "grasped_lifted",
    "above_target",
    "soft_drop_release",
)

# Training-only per-reset-stage horizons (eval_mode ALWAYS uses MAX_STEPS = 300 / 30.0 s).
# ``t_norm`` in the 66D observation stays normalized by EPISODE_TIME_LIMIT_S = 30.0 s.
TRAIN_STAGE_MAX_STEPS_DEFAULT: dict[str, int] = {
    "ready": 150,
    "pre_grasp": 90,
    "grasp_pocket": 90,
    "grasp_closed": 90,
    "grasped_lifted": 90,
    "above_target": 70,
    "soft_drop_release": 50,
}
READY_PHASE_C_MAX_STEPS_DEFAULT = 180  # full budget for empty-grip recovery (Phase C)

# ``above_target`` reverse reset (Phase 2 reliability fix)
ABOVE_TARGET_H_BOTTOM_RANGE = (0.032, 0.058)
ABOVE_TARGET_MIN_H_AFTER = 0.015
ABOVE_TARGET_RESET_ATTEMPTS = 3

# Grasp pocket point (reward-only geometry): p_pocket = tcp + POCKET_C * c_axis + POCKET_A * a_axis
POCKET_C_OFFSET_M = 0.010
POCKET_A_OFFSET_M = 0.0055

# Phase 2C training-only bridge resets (cube resting on the floor at the spawn pose; jaws around it).
# The TCP is placed so the reward-only pocket point coincides with the cube center:
#   tcp = cube_c - POCKET_C_OFFSET_M * c_axis - POCKET_A_OFFSET_M * a_axis
BRIDGE_PITCH_DEG_RANGE = (72.0, 78.0)
BRIDGE_MIN_TCP_Z = SURFACE_Z + 0.011
BRIDGE_RESET_ATTEMPTS = 4
GRASP_POCKET_BACKOFF_RANGE_M = (0.0, 0.008)  # extra pull-back along -a_axis
GRASP_POCKET_JITTER_M = 0.003  # 3D uniform jitter (+-)
GRASP_POCKET_Q4_JITTER_DEG = 4.0
GRASP_POCKET_GRIP_RANGE = (0.28, 0.45)
GRASP_POCKET_GRIP_BUMP = 0.03  # open (within the range) if the moving jaw starts inside the cube
GRASP_POCKET_SETTLE_SUBSTEPS = 15
GRASP_POCKET_MAX_CUBE_DISP_M = 0.006
GRASP_CLOSED_GRIP_OPEN = 0.45
GRASP_CLOSED_GRIP_CLOSE = 0.05
GRASP_CLOSED_CLOSE_SUBSTEPS = 50
GRASP_CLOSED_SETTLE_SUBSTEPS = 15
GRASP_CLOSED_EXTRA_SETTLE_MAX = 30  # only used while both jaw contacts are not yet established
GRASP_CLOSED_MAX_D_POCKET_M = 0.015
BRIDGE_MAX_H_BOTTOM_M = 0.004  # cube must stay on the floor (no tilt / pre-lift at reset)
PRE_GRASP_BACKOFF_RANGE_M = (0.018, 0.034)
PRE_GRASP_GRIP_RANGE = (0.40, 0.52)
# ``pre_grasp`` 3-band continuous overlap bridge (training-only). The pose is interpolated from the
# tight pre_grasp pose (alpha = 0) toward the nominal ready pose (alpha = 1); one draw
# ``u ~ U(0, 1)`` from ``self._rng`` selects the band:
#   u <  0.30 : tight pre_grasp     alpha = 0,                alpha_ori = 0          (d ~ 20-40 mm)
#   u <  0.70 : near-mid overlap    alpha ~ U(0.05, 0.35),    alpha_ori = 0.3*alpha  (d ~ 35-75 mm)
#   u >= 0.70 : far-mid bridge      alpha ~ U(0.35, 0.90),    alpha_ori = alpha      (d ~ 75-140 mm)
# ``alpha`` moves the TCP; ``alpha_ori`` moves (pitch, q4, grip). The near-mid band keeps the
# orientation / jaw opening ~70% grasp-aligned, closing the 43-82 mm gap between the tight and the
# far bridge poses. Any IK / clearance / contact / cube-disturbance failure falls back to tight.
PRE_GRASP_BAND_CUTS = (0.30, 0.70)  # cumulative u thresholds: tight | near_mid | far_mid
PRE_GRASP_NEAR_MID_ALPHA_RANGE = (0.05, 0.35)
PRE_GRASP_NEAR_MID_ORI_SCALE = 0.3  # alpha_ori = 0.3 * alpha (pitch / q4 / grip 70% grasp-aligned)
PRE_GRASP_FAR_MID_ALPHA_RANGE = (0.35, 0.90)
PRE_GRASP_BRIDGE_BANDS = ("tight", "near_mid", "far_mid")
# Backward-compatible aggregates (total bridge probability / union of both bridge alpha ranges).
PRE_GRASP_BRIDGE_PROB = 1.0 - PRE_GRASP_BAND_CUTS[0]
PRE_GRASP_BRIDGE_ALPHA_RANGE = (PRE_GRASP_NEAR_MID_ALPHA_RANGE[0], PRE_GRASP_FAR_MID_ALPHA_RANGE[1])
PRE_GRASP_SETTLE_SUBSTEPS = 25
PRE_GRASP_BRIDGE_MAX_CUBE_DISP_M = 0.002  # cube must stay untouched on the floor

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480


def load_config(config_path: Optional[str | Path] = None) -> dict[str, Any]:
    path = Path(config_path or DEFAULT_CONFIG_PATH).resolve()
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def target_margin_mm_from_pose(x: float, y: float, yaw: float) -> float:
    """4-corner target margin (mm) of a FLAT cube centred at ``(x, y)`` with yaw ``yaw``.

    Same formula as ``SceneMonitor.target_margin_mm`` (bottom corners = center +
    ``R_z(yaw) @ (+-CUBE_HALF, +-CUBE_HALF)``; margin = ``min(TARGET_HALF - |corner - TARGET_XY|)``)
    but evaluated on an arbitrary (e.g. vision-estimated) pose instead of the simulator state.
    Used by the Vision-Honest XY masking of the 91D teacher (``honest_privileged_xy=True``).
    """
    c, s = float(np.cos(float(yaw))), float(np.sin(float(yaw)))
    signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64) * CUBE_HALF
    bx = float(x) + signs[:, 0] * c - signs[:, 1] * s
    by = float(y) + signs[:, 0] * s + signs[:, 1] * c
    mx = TARGET_HALF - np.abs(bx - TARGET_XY[0])
    my = TARGET_HALF - np.abs(by - TARGET_XY[1])
    return float(min(np.min(mx), np.min(my)) * 1000.0)


def _closing_q4(
    ik: SO101AnalyticalIK, q0: float, pitch_rad: float, yaw_base: float, q4_ref: float = 0.0
) -> float:
    """Wrist roll aligning closing axis with ``yaw_base + k*90deg`` nearest ``q4_ref``."""
    best: Optional[float] = None
    best_d = np.inf
    for k in range(-2, 3):
        q4 = float(ik.roll_for_closing_yaw(q0, pitch_rad, yaw_base + k * 0.5 * np.pi))
        if abs(q4) > 1.75:
            continue
        d = abs(q4 - q4_ref)
        if d < best_d:
            best, best_d = q4, d
    if best is None:
        best = float(np.clip(ik.roll_for_closing_yaw(q0, pitch_rad, yaw_base), -1.75, 1.75))
    return best


def _as_range2(value: Any, name: str = "range") -> tuple[float, float]:
    """Convert any 2-element sequence (tuple / YAML list) into a clean ``(float, float)`` tuple."""
    try:
        lo, hi = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 2-element [lo, hi] sequence, got {value!r}") from exc
    out = (float(lo), float(hi))
    if not (np.isfinite(out[0]) and np.isfinite(out[1])) or out[0] > out[1]:
        raise ValueError(f"{name} must be finite with lo <= hi, got {out}")
    return out


@dataclass
class DRConfig:
    """Domain randomization configuration. ``enabled=False`` disables all perturbations."""

    enabled: bool = False
    xy_bias_max_m: float = 0.0
    xy_jitter_std_m: float = 0.0
    yaw_bias_max_deg: float = 0.0
    friction_scale_range: tuple[float, float] = (1.0, 1.0)
    mass_scale_range: tuple[float, float] = (1.0, 1.0)
    latency_ms_range: tuple[float, float] = (0.0, 0.0)
    vel_scale_range: tuple[float, float] = (1.0, 1.0)
    joint_zero_bias_deg: float = 0.0
    empty_grip_prob: float = 0.0
    rigid_q5_aug_prob: float = 0.0
    rigid_q5_fixed_rad: Optional[float] = None

    @staticmethod
    def clean() -> "DRConfig":
        return DRConfig(enabled=False)

    @staticmethod
    def scaled_train(scale: float) -> "DRConfig":
        """Interpolate linearly from Clean (scale=0) to Phase B Train DR (scale=1)."""
        s = float(np.clip(scale, 0.0, 1.0))
        if s <= 1e-9:
            return DRConfig.clean()
        return DRConfig(
            enabled=True,
            xy_bias_max_m=0.005 * s,
            xy_jitter_std_m=0.0010 * s,
            yaw_bias_max_deg=10.0 * s,
            friction_scale_range=(1.0 - 0.30 * s, 1.0 + 0.30 * s),
            mass_scale_range=(1.0 - 0.15 * s, 1.0 + 0.15 * s),
            latency_ms_range=(0.0, 80.0 * s),
            vel_scale_range=(1.0 - 0.30 * s, 1.0),
        )

    @staticmethod
    def phase_b_std() -> "DRConfig":
        """Full Phase B Train DR (== ``scaled_train(1.0)``)."""
        return DRConfig.scaled_train(1.0)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (lists/floats only) for clean ``SubprocVecEnv.env_method`` pickling."""
        out: dict[str, Any] = {}
        for k, v in asdict(self).items():
            out[k] = list(v) if isinstance(v, tuple) else v
        return out

    @staticmethod
    def from_any(value: Union["DRConfig", Mapping[str, Any], None]) -> "DRConfig":
        """Accept a ``DRConfig``, a ``to_dict()`` mapping, or ``None`` (-> clean)."""
        if value is None:
            return DRConfig.clean()
        if isinstance(value, DRConfig):
            return value
        known = {f.name for f in fields(DRConfig)}
        unknown = [k for k in value if k not in known]
        if unknown:
            raise KeyError(f"Unknown DRConfig keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for k, v in value.items():
            if k.endswith("_range"):
                lo, hi = v
                kwargs[k] = (float(lo), float(hi))
            elif k == "enabled":
                kwargs[k] = bool(v)
            elif k == "rigid_q5_fixed_rad":
                kwargs[k] = None if v is None else float(v)
            else:
                kwargs[k] = float(v)
        return DRConfig(**kwargs)

    @staticmethod
    def phase_c_ext(
        zero_bias_deg: float = 0.75,
        empty_grip_prob: float = 0.15,
        rigid_q5_aug_prob: float = 0.50,
        xy_bias_max_m: float = 0.006,
        xy_jitter_std_m: float = 0.0015,
        yaw_bias_max_deg: float = 12.0,
        friction_scale_range: tuple[float, float] = (0.65, 1.35),
        mass_scale_range: tuple[float, float] = (0.85, 1.15),
        latency_ms_range: tuple[float, float] = (0.0, 100.0),
        vel_scale_range: tuple[float, float] = (0.70, 1.00),
    ) -> "DRConfig":
        """Phase C extended Train DR. All defaults == the original hard-coded Phase C values."""
        return DRConfig(
            enabled=True,
            xy_bias_max_m=float(xy_bias_max_m),
            xy_jitter_std_m=float(xy_jitter_std_m),
            yaw_bias_max_deg=float(yaw_bias_max_deg),
            friction_scale_range=_as_range2(friction_scale_range, "friction_scale_range"),
            mass_scale_range=_as_range2(mass_scale_range, "mass_scale_range"),
            latency_ms_range=_as_range2(latency_ms_range, "latency_ms_range"),
            vel_scale_range=_as_range2(vel_scale_range, "vel_scale_range"),
            joint_zero_bias_deg=float(zero_bias_deg),
            empty_grip_prob=float(empty_grip_prob),
            rigid_q5_aug_prob=float(rigid_q5_aug_prob),
        )

    @staticmethod
    def eval_standard_stress() -> "DRConfig":
        return DRConfig(
            enabled=True,
            xy_bias_max_m=0.005,
            xy_jitter_std_m=0.0010,
            yaw_bias_max_deg=10.0,
            friction_scale_range=(0.70, 1.30),
            mass_scale_range=(0.90, 1.10),
            latency_ms_range=(50.0, 50.0),
            vel_scale_range=(1.00, 1.00),
        )

    @staticmethod
    def eval_hard_stress() -> "DRConfig":
        return DRConfig(
            enabled=True,
            xy_bias_max_m=0.007,
            xy_jitter_std_m=0.0015,
            yaw_bias_max_deg=15.0,
            friction_scale_range=(0.60, 1.40),
            mass_scale_range=(0.85, 1.15),
            latency_ms_range=(80.0, 80.0),
            vel_scale_range=(0.70, 0.70),
            joint_zero_bias_deg=1.0,
        )


# Optional ``curriculum.phase_c_*`` config keys -> ``DRConfig.phase_c_ext`` keyword arguments.
# Omitted keys fall back to the ``phase_c_ext`` defaults (== the original Phase C values).
PHASE_C_CONFIG_KEYS: dict[str, str] = {
    "phase_c_zero_bias_deg": "zero_bias_deg",
    "phase_c_empty_grip_prob": "empty_grip_prob",
    "phase_c_rigid_q5_aug_prob": "rigid_q5_aug_prob",
    "phase_c_xy_bias_max_m": "xy_bias_max_m",
    "phase_c_xy_jitter_std_m": "xy_jitter_std_m",
    "phase_c_yaw_bias_max_deg": "yaw_bias_max_deg",
    "phase_c_friction_scale_range": "friction_scale_range",
    "phase_c_mass_scale_range": "mass_scale_range",
    "phase_c_latency_ms_range": "latency_ms_range",
    "phase_c_vel_scale_range": "vel_scale_range",
}


def phase_c_ext_kwargs_from_config(curriculum_cfg: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Plain ``DRConfig.phase_c_ext(**kwargs)`` arguments for the ``curriculum.phase_c_*`` keys present."""
    cur = dict(curriculum_cfg or {})
    kwargs: dict[str, Any] = {}
    for cfg_key, arg in PHASE_C_CONFIG_KEYS.items():
        if cfg_key not in cur or cur[cfg_key] is None:
            continue
        if arg.endswith("_range"):
            kwargs[arg] = _as_range2(cur[cfg_key], cfg_key)
        else:
            kwargs[arg] = float(cur[cfg_key])
    return kwargs


def phase_c_dr_from_config(curriculum_cfg: Optional[Mapping[str, Any]]) -> DRConfig:
    """Phase C extended DR built from optional ``curriculum.phase_c_*`` keys (defaults if omitted)."""
    return DRConfig.phase_c_ext(**phase_c_ext_kwargs_from_config(curriculum_cfg))


def compute_curriculum_schedule(
    progress: float, curriculum_cfg: dict[str, Any]
) -> tuple[str, dict[str, float], DRConfig, float]:
    """Map global training progress ``p in [0, 1]`` -> ``(phase_name, stage_probs, dr_cfg, dr_scale)``."""
    p = float(np.clip(progress, 0.0, 1.0))
    p_a = float(curriculum_cfg.get("phase_a_end", 0.25))
    p_b = float(curriculum_cfg.get("phase_b_end", 0.60))
    base_probs_raw = curriculum_cfg.get(
        "phase_a_probs",
        {
            "ready": 0.30,
            "pre_grasp": 0.20,
            "grasped_lifted": 0.20,
            "above_target": 0.15,
            "soft_drop_release": 0.15,
        },
    )
    # Unspecified stages (e.g. the Phase 2C bridge stages in a legacy config) default to 0.0.
    base_probs = {k: float(base_probs_raw.get(k, 0.0)) for k in RESET_STAGES}
    total = sum(base_probs.values())
    if total <= 0.0:
        base_probs = {k: (1.0 if k == "ready" else 0.0) for k in RESET_STAGES}
    else:
        base_probs = {k: v / total for k, v in base_probs.items()}

    if p < p_a:
        return "PhaseA", base_probs, DRConfig.clean(), 0.0
    elif p < p_b:
        u = float(np.clip((p - p_a) / max(1e-9, p_b - p_a), 0.0, 1.0))
        ready_p = base_probs["ready"] + (1.0 - base_probs["ready"]) * u
        rem_scale = 1.0 - u
        probs = {k: (ready_p if k == "ready" else base_probs[k] * rem_scale) for k in RESET_STAGES}
        s = sum(probs.values())
        probs = {k: v / s for k, v in probs.items()}
        return "PhaseB", probs, DRConfig.scaled_train(u), u
    else:
        probs = {k: (1.0 if k == "ready" else 0.0) for k in RESET_STAGES}
        dr = phase_c_dr_from_config(curriculum_cfg)
        return "PhaseC", probs, dr, 1.0


class PureRLPickPlace10HzEnv(gym.Env):
    """10 Hz 6-DOF Pick-and-Place Gymnasium environment (Week 11 standard SB3 SAC compatible)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        model_xml_path: Optional[str | Path] = None,
        dr_config: Optional[DRConfig] = None,
        eval_mode: bool = True,
        curriculum_enabled: Optional[bool] = None,
        seed_offset: int = 0,
        allow_official_seeds: bool = False,
        render_mode: Optional[str] = None,
        fixed_latency_ms: Optional[float] = None,
        fixed_vel_scale: Optional[float] = None,
        obs_mode: str = "actor_66d",
        override_max_steps: Optional[int] = None,
        honest_privileged_xy: bool = False,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        if override_max_steps is not None and int(override_max_steps) <= 0:
            raise ValueError("override_max_steps must be positive")
        if bool(honest_privileged_xy) and obs_mode != "privileged":
            raise ValueError("honest_privileged_xy=True requires obs_mode='privileged'")
        self.obs_mode = str(obs_mode)
        # Vision-Honest 91D masking: the 91D teacher keeps its layout / version, but its cube XY,
        # XY velocity, yaw and target margin come from the vision latch (or the jaw pocket while
        # holding) instead of the simulator ground truth.
        self.honest_privileged_xy = bool(honest_privileged_xy)
        self.override_max_steps = None if override_max_steps is None else int(override_max_steps)
        self.render_mode = render_mode
        self.config_path = None if config_path is None else str(Path(config_path).resolve())
        self.full_config = load_config(config_path)
        self.config = self.full_config["task"]
        self.reward_config = self.full_config["reward"]
        self.reward_weights = RewardWeights.from_config(self.reward_config)
        self.curriculum_config = self.full_config.get("curriculum", {})
        if self.obs_mode == "privileged":
            # Strict version isolation: a 91D teacher can never be loaded as the 66D deploy policy.
            self.environment_version = TEACHER_ENV_VERSION
        elif self.obs_mode == "privileged_honest":
            # Vision-Honest 76D teacher: equally isolated from the 66D deploy version.
            self.environment_version = HONEST_TEACHER_ENV_VERSION
        else:
            self.environment_version = str(
                self.full_config.get("environment_version", "pure_rl_6dof_10hz_obs66_v1")
            )

        xml_rel = self.config.get("model_xml", "models_pick_place/pick_place_scene.xml")
        xml_path = Path(model_xml_path) if model_xml_path is not None else (PROJECT_ROOT / xml_rel)
        self.model_xml_path = xml_path.resolve()
        if not self.model_xml_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.model_xml_path}")

        self.eval_mode = bool(eval_mode)
        if curriculum_enabled is None:
            self.curriculum_enabled = (not self.eval_mode) and bool(
                self.curriculum_config.get("enabled", True)
            )
        else:
            self.curriculum_enabled = (not self.eval_mode) and bool(curriculum_enabled)

        self.dr_config = dr_config if dr_config is not None else DRConfig.clean()
        self._explicit_dr = dr_config is not None
        self.seed_offset = int(seed_offset)
        self.allow_official_seeds = bool(allow_official_seeds)
        self.fixed_latency_ms = None if fixed_latency_ms is None else float(fixed_latency_ms)
        self.fixed_vel_scale = None if fixed_vel_scale is None else float(fixed_vel_scale)

        ctrl = self.config["control"]
        ep = self.config["episode"]
        ready = self.config["ready_pose"]

        self.max_steps = int(ep.get("max_steps", MAX_STEPS))
        tsm_raw = dict(ep.get("train_stage_max_steps") or {})
        self.ready_phase_c_max_steps = int(
            tsm_raw.pop("ready_phase_c", READY_PHASE_C_MAX_STEPS_DEFAULT)
        )
        unknown_stages = [k for k in tsm_raw if k not in RESET_STAGES]
        if unknown_stages:
            raise KeyError(f"Unknown train_stage_max_steps keys: {unknown_stages}")
        self.train_stage_max_steps: dict[str, int] = {
            st: int(tsm_raw.get(st, TRAIN_STAGE_MAX_STEPS_DEFAULT[st])) for st in RESET_STAGES
        }
        self._frame_skip = int(ctrl.get("frame_skip", FRAME_SKIP))
        self._dt = float(ctrl.get("dt_s", DT))

        self.model = mujoco.MjModel.from_xml_path(str(self.model_xml_path))
        self.data = mujoco.MjData(self.model)
        self.ik = SO101AnalyticalIK(self.model)
        self.mon = SceneMonitor(self.model)
        self.shield = SafetyShield(
            self.model,
            ik=self.ik,
            mon=self.mon,
            dt=self._dt,
            action_scale=np.asarray(ctrl.get("action_scale", ACTION_SCALE), dtype=np.float64),
            max_vel=np.asarray(ctrl.get("max_vel_nominal_rad_s", MAX_VEL_NOMINAL), dtype=np.float64),
            tcp_bounds_lo=np.asarray(ctrl.get("tcp_bounds_lo", TCP_BOUNDS_LO), dtype=np.float64),
            tcp_bounds_hi=np.asarray(ctrl.get("tcp_bounds_hi", TCP_BOUNDS_HI), dtype=np.float64),
            pitch_bounds_rad=(
                float(np.radians(ctrl.get("pitch_bounds_deg", [30.0, 82.0])[0])),
                float(np.radians(ctrl.get("pitch_bounds_deg", [30.0, 82.0])[1])),
            ),
            q4_bounds_rad=tuple(float(v) for v in ctrl.get("q4_bounds_rad", Q4_BOUNDS_RAD)),
            grip_bounds_rad=tuple(float(v) for v in ctrl.get("grip_bounds_rad", GRIP_BOUNDS_RAD)),
            max_tcp_lead_m=float(ctrl.get("max_tcp_lead_m", MAX_TCP_LEAD_M)),
            min_monitor_clearance_mm=float(ctrl.get("min_monitor_clearance_mm", MIN_MONITOR_CLEARANCE_MM)),
            ready_tcp=np.asarray(ready.get("tcp_m", READY_TCP), dtype=np.float64),
            ready_pitch_rad=float(np.radians(ready.get("pitch_deg", np.degrees(READY_PITCH_RAD)))),
            ready_q4_rad=float(ready.get("q4_rad", READY_Q4_RAD)),
            ready_grip_rad=float(ready.get("grip_rad", READY_GRIP_RAD)),
        )
        self.q_ready = self.shield.q_ready.copy()
        self._qadr_grip = int(self.ik.qadrs[5])
        self._q_lo = self.ik.ranges[:, 0].copy()
        self._q_hi = self.ik.ranges[:, 1].copy()
        self._timestep = float(self.model.opt.timestep)
        assert abs(self._timestep * self._frame_skip - self._dt) < 1e-12

        self._default_cube_friction = self.model.geom_friction[self.mon.cube_gid].copy()
        self._default_cube_mass = float(self.model.body_mass[self.mon.cube_bid])
        self._default_cube_inertia = self.model.body_inertia[self.mon.cube_bid].copy()

        self._obs_builder = ObservationBuilder(self.ik, dt=self._dt)
        if self.obs_mode == "privileged":
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(PRIVILEGED_OBS_SIZE,), dtype=np.float32)
        elif self.obs_mode == "privileged_honest":
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(HONEST_OBS_SIZE,), dtype=np.float32
            )
        else:
            self.observation_space = self._obs_builder.space
        self._last_actor_obs_66d = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        # Inputs of the last ``_compose_obs`` call (reset / step), reused by ``_get_obs``.
        self._last_obs_contacts: dict[str, bool] = {}
        self._last_obs_resting_inside = False
        self._last_obs_fully_released = False
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng([self.seed_offset, 0x5EED])
        self._dr_rng = np.random.default_rng([self.seed_offset, 0xD12])
        self._curr_rng = np.random.default_rng([self.seed_offset, 0xC012])

        self._curriculum_progress = 0.0
        self._curriculum_phase = "Eval" if self.eval_mode else "PhaseA"
        self._curriculum_dr_scale = 0.0
        self._curriculum_level_id = -1  # gated curriculum (level, sub-step) id; -1 = legacy/none
        self._stage_probs: dict[str, float] = {k: (1.0 if k == "ready" else 0.0) for k in RESET_STAGES}
        if self.curriculum_enabled:
            self.set_curriculum_state(0.0)

        self._renderer: Optional[mujoco.Renderer] = None
        self.cmd_state: CommandState = self.shield.make_ready_state()
        self._init_episode_state()

    # ------------------------------------------------------------ curriculum & DR API
    def set_dr_config(self, dr_config: DRConfig) -> None:
        self.dr_config = dr_config
        self._explicit_dr = True

    def set_curriculum_state(self, progress: float) -> dict[str, Any]:
        """Update Mixed-Stage reset probabilities and DR ramp from global training progress ``[0, 1]``."""
        self._curriculum_progress = float(np.clip(progress, 0.0, 1.0))
        if self.eval_mode or not self.curriculum_enabled:
            self._curriculum_phase = "Eval" if self.eval_mode else "Fixed"
            self._stage_probs = {k: (1.0 if k == "ready" else 0.0) for k in RESET_STAGES}
            return self.get_curriculum_state()
        phase, probs, dr, dr_scale = compute_curriculum_schedule(
            self._curriculum_progress, self.curriculum_config
        )
        self._curriculum_phase = phase
        self._stage_probs = probs
        self._curriculum_dr_scale = dr_scale
        if not self._explicit_dr:
            self.dr_config = dr
        return self.get_curriculum_state()

    def set_curriculum_override(
        self,
        phase: str,
        stage_probs: Mapping[str, float],
        dr_cfg: Union[DRConfig, Mapping[str, Any], None] = None,
        dr_scale: float = 0.0,
        level_id: int = -1,
    ) -> dict[str, Any]:
        """Directly set reset-stage probabilities + DR (performance-gated curriculum).

        All arguments are plain picklable values (``dr_cfg`` may be ``DRConfig.to_dict()``) so
        ``SubprocVecEnv.env_method("set_curriculum_override", ...)`` works without custom classes.
        Evaluation envs (and curriculum-disabled envs) stay at 100% ``ready`` and ignore it.
        """
        if self.eval_mode or not self.curriculum_enabled:
            self._curriculum_phase = "Eval" if self.eval_mode else "Fixed"
            self._stage_probs = {k: (1.0 if k == "ready" else 0.0) for k in RESET_STAGES}
            return self.get_curriculum_state()
        unknown = [k for k in stage_probs if k not in RESET_STAGES]
        if unknown:
            raise ValueError(f"Unknown reset stages in stage_probs: {unknown}")
        raw = {k: float(stage_probs.get(k, 0.0)) for k in RESET_STAGES}
        if any((not np.isfinite(v)) or v < 0.0 for v in raw.values()):
            raise ValueError(f"stage_probs must be finite and >= 0: {raw}")
        total = float(sum(raw.values()))
        if total <= 0.0:
            raise ValueError("stage_probs must have positive total mass")
        self._stage_probs = {k: v / total for k, v in raw.items()}
        self._curriculum_phase = str(phase)
        self._curriculum_dr_scale = float(np.clip(dr_scale, 0.0, 1.0))
        self._curriculum_level_id = int(level_id)
        if not self._explicit_dr:
            self.dr_config = DRConfig.from_any(dr_cfg)
        return self.get_curriculum_state()

    def get_curriculum_state(self) -> dict[str, Any]:
        return {
            "progress": float(self._curriculum_progress),
            "phase": str(self._curriculum_phase),
            "ready_prob": float(self._stage_probs["ready"]),
            "dr_scale": float(self._curriculum_dr_scale),
            "stage_probs": dict(self._stage_probs),
            "level_id": int(self._curriculum_level_id),
        }

    def _is_phase_c(self) -> bool:
        phase = str(self._curriculum_phase).lower().replace("_", "")
        return phase == "phasec" or float(self.dr_config.empty_grip_prob) > 0.0

    def compute_episode_max_steps(self, reset_stage: str) -> int:
        """Eval: ALWAYS ``max_steps`` (300 = 30.0 s). Train: per-reset-stage horizon (<= max_steps).

        An explicit ``override_max_steps`` (e.g. DAgger full-horizon ``ready`` rollouts in
        ``eval_mode=False``) takes precedence in both modes and is capped at ``max_steps``.
        """
        if self.override_max_steps is not None:
            return int(max(1, min(int(self.override_max_steps), int(self.max_steps))))
        if self.eval_mode:
            return int(self.max_steps)
        steps = int(self.train_stage_max_steps.get(reset_stage, self.max_steps))
        if reset_stage == "ready" and self._is_phase_c():
            steps = max(steps, int(self.ready_phase_c_max_steps))
        return int(max(1, min(steps, self.max_steps)))

    # ------------------------------------------------------------------ state init
    def _init_episode_state(self) -> None:
        self._step_count = 0
        self._episode_max_steps = int(self.max_steps)  # finalized in reset() per reset stage
        self._episode_level_id = int(self._curriculum_level_id)
        self._spawn = (0.30, 0.0, 0.0)
        self._reset_stage = "ready"
        self._pre_grasp_bridge_alpha = 0.0  # diagnostics: 0.0 = tight pre_grasp (or other stage)
        self._pre_grasp_bridge_alpha_ori = 0.0  # diagnostics: orientation / grip interpolation
        self._pre_grasp_bridge_band = "tight"  # diagnostics: one of PRE_GRASP_BRIDGE_BANDS
        self._xy_bias = np.zeros(2, dtype=np.float64)
        self._yaw_bias = 0.0
        self._friction_scale = 1.0
        self._mass_scale = 1.0
        self._latency_ms = 0.0
        self._delay_steps = 0
        self._vel_scale = 1.0
        self._joint_zero_bias = np.zeros(6, dtype=np.float64)
        self._empty_grip_armed = False
        self._empty_grip_triggered = False
        self._rigid_q5_active = False
        self._rigid_q5_stop = 0.0
        self._driver_cmd = self.q_ready.copy()
        self._cmd_queue: deque[np.ndarray] = deque([self.q_ready.copy()])
        # Judge
        self._has_lifted = False
        self._released_once = False
        self._lift_streak = 0
        self._lift_reset_count = 0
        self._lift_milestone_paid = False
        self._hold_steps = 0
        self._hold_steps_rule = 0
        self._episode_collision = False
        self._episode_robot_floor = False
        self._episode_monitor_hit = False
        self._min_monitor_clear_mm = 999.0
        # Stage tracking (for TensorBoard)
        self._max_stage_reached = 0
        self._reached_grasp = False
        self._reached_lift = False
        self._reached_place = False
        self._reached_release = False
        # Vision latch
        self._latched_xy = np.array([0.30, 0.0], dtype=np.float64)
        self._latched_yaw = 0.0
        self._is_latched = False
        # Observation history
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._q_obs_last = self.q_ready.copy()
        self._history: list[np.ndarray] = []
        self._phi_prev = 0.0
        self._stage_idx = 0

    # --------------------------------------------------------------- sensors
    def get_q_meas(self) -> np.ndarray:
        return (self.data.qpos[self.ik.qadrs] - self._joint_zero_bias).astype(np.float64)

    def _observed_q(self, q_meas: np.ndarray, both_jaws: bool) -> np.ndarray:
        q_obs = q_meas.copy()
        if self._rigid_q5_active and both_jaws:
            q_obs[5] = max(q_obs[5], self._rigid_q5_stop)
        return q_obs

    def _tcp_gt(self) -> np.ndarray:
        return self.data.site_xpos[self.ik.sid_tcp].copy()

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.mon.cube_bid].copy()

    def _update_vision(self, *, force: bool = False) -> None:
        tcp_meas = self.shield.fk_tcp(self.get_q_meas())
        gt_xy = self.data.xpos[self.mon.cube_bid][:2].copy()
        d_xy = float(np.linalg.norm(tcp_meas[:2] - gt_xy))
        in_ready = bool(tcp_meas[0] <= READY_UNLATCH_X_MAX and tcp_meas[2] >= READY_UNLATCH_Z_MIN)
        if force or d_xy >= UNLATCH_DXY_M or in_ready:
            cfg = self.dr_config
            if cfg.enabled and cfg.xy_jitter_std_m > 0.0:
                jitter = self._dr_rng.normal(0.0, cfg.xy_jitter_std_m, size=2)
            else:
                jitter = np.zeros(2, dtype=np.float64)
            self._latched_xy = gt_xy + self._xy_bias + jitter
            self._latched_yaw = float(self.mon.cube_yaw(self.data) + self._yaw_bias)
            self._is_latched = False
        else:
            self._is_latched = True

    def _sample_dr(self) -> None:
        cfg = self.dr_config
        self.model.geom_friction[self.mon.cube_gid] = self._default_cube_friction
        self.model.body_mass[self.mon.cube_bid] = self._default_cube_mass
        self.model.body_inertia[self.mon.cube_bid] = self._default_cube_inertia
        self._xy_bias = np.zeros(2, dtype=np.float64)
        self._yaw_bias = 0.0
        self._friction_scale = 1.0
        self._mass_scale = 1.0
        self._latency_ms = 0.0
        self._vel_scale = 1.0
        self._joint_zero_bias = np.zeros(6, dtype=np.float64)
        self._empty_grip_armed = False
        self._rigid_q5_active = False
        self._rigid_q5_stop = 0.0

        if cfg.enabled:
            r = self._dr_rng
            self._friction_scale = float(r.uniform(*cfg.friction_scale_range))
            self._mass_scale = float(r.uniform(*cfg.mass_scale_range))
            if cfg.xy_bias_max_m > 0.0:
                self._xy_bias = r.uniform(-cfg.xy_bias_max_m, cfg.xy_bias_max_m, size=2)
            if cfg.yaw_bias_max_deg > 0.0:
                self._yaw_bias = float(np.radians(r.uniform(-cfg.yaw_bias_max_deg, cfg.yaw_bias_max_deg)))
            self._latency_ms = float(r.uniform(*cfg.latency_ms_range))
            self._vel_scale = float(r.uniform(*cfg.vel_scale_range))
            if cfg.joint_zero_bias_deg > 0.0:
                self._joint_zero_bias[:5] = np.radians(
                    r.uniform(-cfg.joint_zero_bias_deg, cfg.joint_zero_bias_deg, size=5)
                )
            self._empty_grip_armed = bool(r.uniform() < cfg.empty_grip_prob)
            if cfg.rigid_q5_fixed_rad is not None:
                self._rigid_q5_active = True
                self._rigid_q5_stop = float(cfg.rigid_q5_fixed_rad)
            elif cfg.rigid_q5_aug_prob > 0.0 and r.uniform() < cfg.rigid_q5_aug_prob:
                self._rigid_q5_active = True
                self._rigid_q5_stop = float(r.uniform(*RIGID_Q5_STOP_RANGE))

            self.model.geom_friction[self.mon.cube_gid, 0] = (
                self._default_cube_friction[0] * self._friction_scale
            )
            self.model.body_mass[self.mon.cube_bid] = self._default_cube_mass * self._mass_scale
            self.model.body_inertia[self.mon.cube_bid] = self._default_cube_inertia * self._mass_scale

        if self.fixed_latency_ms is not None:
            self._latency_ms = self.fixed_latency_ms
        if self.fixed_vel_scale is not None:
            self._vel_scale = self.fixed_vel_scale
        self._delay_steps = int(round((self._latency_ms * 1e-3) / self._timestep))

    # ------------------------------------------------------- Mixed-Stage resets
    def _set_cube_pose(self, x: float, y: float, z: float, yaw: float) -> None:
        hy = 0.5 * float(yaw)
        self.data.qpos[self.mon.cube_qadr : self.mon.cube_qadr + 7] = (
            float(x),
            float(y),
            float(z),
            float(np.cos(hy)),
            0.0,
            0.0,
            float(np.sin(hy)),
        )
        self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0

    def _set_robot_pose(self, q_cmd: np.ndarray) -> np.ndarray:
        q_phys = np.clip(q_cmd + self._joint_zero_bias, self._q_lo, self._q_hi)
        self.data.qpos[self.ik.qadrs] = q_phys
        self.data.qvel[self.ik.qadrs] = 0.0
        self.data.ctrl[self.ik.act_ids] = q_phys
        return q_phys

    def _reset_ready(self, sx: float, sy: float, syaw: float) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self._set_robot_pose(self.q_ready)
        self._set_cube_pose(sx, sy, CUBE_CENTER_Z, syaw)
        mujoco.mj_forward(self.model, self.data)
        if self.mon.contacts(self.data)["robot_cube"]:
            raise AssertionError("robot-cube contact at reset (ready pose must be contact-free)")
        for _ in range(self._frame_skip):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._has_lifted = False
        self._lift_milestone_paid = False
        self._reset_stage = "ready"
        return self.q_ready.copy()

    @staticmethod
    def _pocket_center_tcp(cube_c: np.ndarray, c_axis: np.ndarray, a_axis: np.ndarray) -> np.ndarray:
        """TCP whose reward-only pocket point coincides with ``cube_c`` (z >= SURFACE_Z + 0.011)."""
        tcp = np.asarray(cube_c, dtype=np.float64) - POCKET_C_OFFSET_M * c_axis - POCKET_A_OFFSET_M * a_axis
        tcp[2] = max(float(tcp[2]), BRIDGE_MIN_TCP_Z)
        return tcp

    def _solve_cube_aligned_pose(
        self,
        cube_c: np.ndarray,
        cube_yaw: float,
        pitch_rad: float,
        q4_delta: float,
        tcp_from_axes: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> Optional[np.ndarray]:
        """5D IK for a TCP defined in the jaw frame (``c_axis``/``a_axis``) around a floor cube.

        The jaw axes depend on the pan angle ``q0`` which IK only determines from the TCP, so the
        pan estimate is refined by a short fixed-point iteration (all random draws are made by the
        caller beforehand -> deterministic). ``q4`` aligns the closing axis with the cube faces.
        """
        ym90 = yaw_mod_90(cube_yaw)
        q0 = float(-np.arctan2(cube_c[1] - self.ik.p_pan[1], cube_c[0] - self.ik.p_pan[0]))
        q5: Optional[np.ndarray] = None
        for _ in range(3):
            q4 = _closing_q4(self.ik, q0, pitch_rad, ym90, READY_Q4_RAD)
            q4 = float(np.clip(q4 + float(q4_delta), -1.75, 1.75))
            c_axis = self.ik.closing_axis_world(q0, pitch_rad, q4)
            a_axis = self.ik.approach_axis_world(q0, pitch_rad)
            tcp = np.clip(tcp_from_axes(c_axis, a_axis), self.shield.tcp_bounds_lo, self.shield.tcp_bounds_hi)
            q5 = solve_nearest(self.ik, tcp, pitch_rad, q4, self.q_ready)
            if q5 is None:
                return None
            if abs(float(q5[0]) - q0) < 1e-6:
                break
            q0 = float(q5[0])
        return q5

    def _cube_still_on_floor(self, sx: float, sy: float, max_disp_m: float) -> bool:
        """Bridge-reset sanity: cube not knocked away / lifted / out of the workspace."""
        cube = self._cube_pos()
        if float(np.linalg.norm(cube[:2] - np.array([sx, sy], dtype=np.float64))) > float(max_disp_m):
            return False
        if self.mon.cube_bottom_above_surface(self.data) > BRIDGE_MAX_H_BOTTOM_M:
            return False
        return bool(WS_LO[0] <= cube[0] <= WS_HI[0] and WS_LO[1] <= cube[1] <= WS_HI[1])

    def _pre_grasp_bridge_cmd(
        self,
        q_tight: np.ndarray,
        pitch_tight: float,
        alpha: float,
        alpha_ori: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Linear interpolation from the tight pre_grasp pose (``0``) toward the nominal ready
        pose (``1``): the TCP moves by ``alpha``; ``(pitch, q4, grip)`` move by ``alpha_ori``
        (defaults to ``alpha``). Returns ``None`` if IK / monitor clearance is infeasible."""
        a = float(np.clip(alpha, 0.0, 1.0))
        a_ori = a if alpha_ori is None else float(np.clip(alpha_ori, 0.0, 1.0))
        ready = self.shield.make_ready_state()  # FK(q_ready): the configured nominal ready pose
        tcp_tight = self.shield.fk_tcp(q_tight)
        tcp = (1.0 - a) * tcp_tight + a * ready.tcp_cmd
        tcp_lo = np.maximum(WS_LO, self.shield.tcp_bounds_lo)
        tcp_hi = np.minimum(WS_HI, self.shield.tcp_bounds_hi)
        tcp = np.clip(tcp, tcp_lo, tcp_hi)
        tcp[2] = max(float(tcp[2]), BRIDGE_MIN_TCP_Z)
        b = a_ori
        pitch = float(np.clip((1.0 - b) * float(pitch_tight) + b * ready.pitch_cmd, *self.shield.pitch_bounds_rad))
        q4 = float(np.clip((1.0 - b) * float(q_tight[4]) + b * ready.q4_cmd, *self.shield.q4_bounds_rad))
        grip = float(np.clip((1.0 - b) * float(q_tight[5]) + b * ready.grip_cmd, *self.shield.grip_bounds_rad))

        q5 = solve_nearest(self.ik, tcp, pitch, q4, self.q_ready)  # same IK helper / seed as tight
        if q5 is None:
            return None
        q_cmd = np.concatenate([q5, [grip]]).astype(np.float64)
        if self.shield.min_monitor_clearance_mm(q_cmd) < self.shield.min_clearance_mm + 2.0:
            return None
        return q_cmd

    def _settle_pre_grasp_pose(
        self, q_cmd: np.ndarray, sx: float, sy: float, syaw: float, *, strict: bool
    ) -> bool:
        """Place robot + floor cube and settle. ``strict`` (bridge poses) additionally rejects any
        per-substep robot/jaw-cube or obstacle contact and any cube displacement / lift."""
        mujoco.mj_resetData(self.model, self.data)
        self._set_robot_pose(q_cmd)
        self._set_cube_pose(sx, sy, CUBE_CENTER_Z, syaw)
        mujoco.mj_forward(self.model, self.data)
        c0 = self.mon.contacts(self.data)
        if c0["robot_cube"] or c0["robot_obstacle"]:
            return False
        for _ in range(PRE_GRASP_SETTLE_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if strict:
                c = self.mon.contacts(self.data)
                if c["robot_cube"] or c["fixed"] or c["moving"] or c["robot_obstacle"]:
                    return False
        mujoco.mj_forward(self.model, self.data)
        c1 = self.mon.contacts(self.data)
        if c1["robot_cube"] or c1["robot_obstacle"]:
            return False
        if strict:
            if c1["fixed"] or c1["moving"]:
                return False
            if not self._cube_still_on_floor(sx, sy, PRE_GRASP_BRIDGE_MAX_CUBE_DISP_M):
                return False
        return True

    def _try_reset_pre_grasp(self, sx: float, sy: float, syaw: float) -> Optional[np.ndarray]:
        """Open jaws pulled back along ``-a_axis`` from the exact pocket center (Phase 2C aligned):
        a straight descent along ``+a_axis`` lands directly inside ``grasp_pocket``.

        3-band continuous overlap bridge (training-only; one draw ``u ~ U(0, 1)``):

        - ``u < 0.30``  tight: this exact pose (``alpha = alpha_ori = 0``, d ~ 20-40 mm).
        - ``u < 0.70``  near-mid overlap: ``alpha ~ U(0.05, 0.35)``, ``alpha_ori = 0.3 * alpha``
          (TCP pulled toward ready, pitch / q4 / grip kept ~70% grasp-aligned; d ~ 35-75 mm).
        - ``u >= 0.70`` far-mid bridge: ``alpha ~ U(0.35, 0.90)``, ``alpha_ori = alpha``
          (d ~ 75-140 mm).

        Bridge poses are clamped to the workspace / shield bounds, solved with ``solve_nearest`` and
        accepted only if the strict settle sees no robot<->obstacle / robot<->cube / jaw contact and
        the cube moves < 2 mm; otherwise the tight pose is used. The bridge draws use ``self._rng``
        so the tight ``_curr_rng`` stream is unchanged.
        """
        r = self._curr_rng
        pitch_deg = float(np.clip(75.0 + r.uniform(-4.0, 3.0), 55.0, 80.0))
        pitch_rad = float(np.radians(pitch_deg))
        q4_delta = float(np.radians(r.uniform(-5.0, 5.0)))
        backoff = float(r.uniform(*PRE_GRASP_BACKOFF_RANGE_M))
        jitter = np.array([r.uniform(-0.005, 0.005), r.uniform(-0.005, 0.005), r.uniform(-0.003, 0.005)])
        grip = float(r.uniform(*PRE_GRASP_GRIP_RANGE))
        cube_c = np.array([sx, sy, SURFACE_Z + CUBE_HALF], dtype=np.float64)

        def _pre_tcp(c_axis: np.ndarray, a_axis: np.ndarray) -> np.ndarray:
            grasp_tcp = self._pocket_center_tcp(cube_c, c_axis, a_axis)
            return grasp_tcp - backoff * a_axis + jitter

        q5 = self._solve_cube_aligned_pose(cube_c, syaw, pitch_rad, q4_delta, _pre_tcp)
        if q5 is None:
            return None
        q_cmd = np.concatenate([q5, [grip]]).astype(np.float64)
        if self.shield.min_monitor_clearance_mm(q_cmd) < self.shield.min_clearance_mm + 2.0:
            return None

        q_out: Optional[np.ndarray] = None
        alpha_out, alpha_ori_out, band_out = 0.0, 0.0, "tight"
        u = float(self._rng.random())
        if u >= PRE_GRASP_BAND_CUTS[0]:
            if u < PRE_GRASP_BAND_CUTS[1]:
                band = "near_mid"
                alpha = float(self._rng.uniform(*PRE_GRASP_NEAR_MID_ALPHA_RANGE))
                alpha_ori = PRE_GRASP_NEAR_MID_ORI_SCALE * alpha
            else:
                band = "far_mid"
                alpha = float(self._rng.uniform(*PRE_GRASP_FAR_MID_ALPHA_RANGE))
                alpha_ori = alpha
            q_bridge = self._pre_grasp_bridge_cmd(q_cmd, pitch_rad, alpha, alpha_ori)
            if q_bridge is not None and self._settle_pre_grasp_pose(q_bridge, sx, sy, syaw, strict=True):
                q_out, alpha_out, alpha_ori_out, band_out = q_bridge, alpha, alpha_ori, band
        if q_out is None:
            # Tight pre_grasp (also the clean fallback for a rejected bridge sample).
            if not self._settle_pre_grasp_pose(q_cmd, sx, sy, syaw, strict=False):
                return None
            q_out = q_cmd

        self._has_lifted = False
        self._lift_milestone_paid = False
        self._reset_stage = "pre_grasp"
        self._pre_grasp_bridge_alpha = float(alpha_out)
        self._pre_grasp_bridge_alpha_ori = float(alpha_ori_out)
        self._pre_grasp_bridge_band = str(band_out)
        return q_out

    def _try_reset_grasp_pocket(self, sx: float, sy: float, syaw: float) -> Optional[np.ndarray]:
        """Bridge stage: open jaws already around the floor cube (pocket center +- small offsets).

        Training-only. The cube rests on the floor (``h_bottom ~ 0``), so a ZeroAction step can never
        reach ``has_lifted`` -> the lift milestone stays unpaid and must be earned (anti-free-milestone).
        """
        r = self._curr_rng
        pitch_rad = float(np.radians(r.uniform(*BRIDGE_PITCH_DEG_RANGE)))
        q4_delta = float(np.radians(r.uniform(-GRASP_POCKET_Q4_JITTER_DEG, GRASP_POCKET_Q4_JITTER_DEG)))
        backoff = float(r.uniform(*GRASP_POCKET_BACKOFF_RANGE_M))
        jitter = r.uniform(-GRASP_POCKET_JITTER_M, GRASP_POCKET_JITTER_M, size=3)
        grip_lo, grip_hi = GRASP_POCKET_GRIP_RANGE
        grip = float(r.uniform(grip_lo, grip_hi))
        cube_c = np.array([sx, sy, SURFACE_Z + CUBE_HALF], dtype=np.float64)

        def _pocket_tcp(c_axis: np.ndarray, a_axis: np.ndarray) -> np.ndarray:
            tcp = self._pocket_center_tcp(cube_c, c_axis, a_axis) - backoff * a_axis + jitter
            tcp[2] = max(float(tcp[2]), BRIDGE_MIN_TCP_Z)
            return tcp

        q5 = self._solve_cube_aligned_pose(cube_c, syaw, pitch_rad, q4_delta, _pocket_tcp)
        if q5 is None:
            return None

        # Place robot + cube; if the moving jaw starts inside the cube, open it further (within range).
        while True:
            q_cmd = np.concatenate([q5, [grip]]).astype(np.float64)
            if self.shield.min_monitor_clearance_mm(q_cmd) < self.shield.min_clearance_mm + 2.0:
                return None
            mujoco.mj_resetData(self.model, self.data)
            self._set_robot_pose(q_cmd)
            self._set_cube_pose(sx, sy, CUBE_CENTER_Z, syaw)
            mujoco.mj_forward(self.model, self.data)
            c0 = self.mon.contacts(self.data)
            if c0["robot_obstacle"]:
                return None
            if c0["moving"] and grip < grip_hi - 1e-9:
                grip = float(min(grip_hi, grip + GRASP_POCKET_GRIP_BUMP))
                continue
            break

        any_obstacle = False
        for _ in range(GRASP_POCKET_SETTLE_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            any_obstacle |= bool(self.mon.contacts(self.data)["robot_obstacle"])
        mujoco.mj_forward(self.model, self.data)
        if any_obstacle or self.mon.contacts(self.data)["robot_obstacle"]:
            return None
        if not self._cube_still_on_floor(sx, sy, GRASP_POCKET_MAX_CUBE_DISP_M):
            return None

        self._has_lifted = False
        self._lift_milestone_paid = False  # h_bottom ~ 0: ZeroAction never pays the milestone
        self._reset_stage = "grasp_pocket"
        return q_cmd

    def _try_reset_grasp_closed(self, sx: float, sy: float, syaw: float) -> Optional[np.ndarray]:
        """Bridge stage: jaws closed on the floor cube at the exact pocket center (not lifted).

        Training-only. Opens at ``grip = 0.45``, closes linearly to ``0.05`` over 50 substeps, then
        settles 15 substeps (extended by at most 30 substeps only while both jaw contacts are not yet
        established). Rejected unless BOTH jaws touch the cube and no robot<->obstacle contact
        occurred. ``has_lifted`` / milestone stay False: the lift milestone must be earned.
        """
        r = self._curr_rng
        pitch_rad = float(np.radians(r.uniform(*BRIDGE_PITCH_DEG_RANGE)))
        cube_c = np.array([sx, sy, SURFACE_Z + CUBE_HALF], dtype=np.float64)

        def _closed_tcp(c_axis: np.ndarray, a_axis: np.ndarray) -> np.ndarray:
            return self._pocket_center_tcp(cube_c, c_axis, a_axis)

        q5 = self._solve_cube_aligned_pose(cube_c, syaw, pitch_rad, 0.0, _closed_tcp)
        if q5 is None:
            return None
        q_open = np.concatenate([q5, [GRASP_CLOSED_GRIP_OPEN]]).astype(np.float64)
        q_close = np.concatenate([q5, [GRASP_CLOSED_GRIP_CLOSE]]).astype(np.float64)
        for q_chk in (q_open, q_close):
            if self.shield.min_monitor_clearance_mm(q_chk) < self.shield.min_clearance_mm + 2.0:
                return None

        mujoco.mj_resetData(self.model, self.data)
        self._set_robot_pose(q_open)
        self._set_cube_pose(sx, sy, CUBE_CENTER_Z, syaw)
        mujoco.mj_forward(self.model, self.data)
        if self.mon.contacts(self.data)["robot_obstacle"]:
            return None

        q_open_phys = np.clip(q_open + self._joint_zero_bias, self._q_lo, self._q_hi)
        q_close_phys = np.clip(q_close + self._joint_zero_bias, self._q_lo, self._q_hi)
        any_obstacle = False
        for k in range(1, GRASP_CLOSED_CLOSE_SUBSTEPS + 1):
            u = k / float(GRASP_CLOSED_CLOSE_SUBSTEPS)
            self.data.ctrl[self.ik.act_ids] = q_open_phys + u * (q_close_phys - q_open_phys)
            mujoco.mj_step(self.model, self.data)
            any_obstacle |= bool(self.mon.contacts(self.data)["robot_obstacle"])
        self.data.ctrl[self.ik.act_ids] = q_close_phys
        for _ in range(GRASP_CLOSED_SETTLE_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            any_obstacle |= bool(self.mon.contacts(self.data)["robot_obstacle"])
        for _ in range(GRASP_CLOSED_EXTRA_SETTLE_MAX):
            c = self.mon.contacts(self.data)
            if c["fixed"] and c["moving"]:
                break
            mujoco.mj_step(self.model, self.data)
            any_obstacle |= bool(self.mon.contacts(self.data)["robot_obstacle"])
        mujoco.mj_forward(self.model, self.data)

        c_end = self.mon.contacts(self.data)
        if any_obstacle or c_end["robot_obstacle"]:
            return None
        if not (c_end["fixed"] and c_end["moving"]):
            return None
        if not self._cube_still_on_floor(sx, sy, 0.010):
            return None
        if float(np.linalg.norm(self._pocket_point() - self._cube_pos())) > GRASP_CLOSED_MAX_D_POCKET_M:
            return None

        self._has_lifted = False
        self._lift_milestone_paid = False  # cube on the floor (h = 0): ZeroAction milestone == 0.0
        self._reset_stage = "grasp_closed"
        return q_close

    def _try_reset_grasped(
        self,
        cube_xy: np.ndarray,
        cube_yaw: float,
        h_bottom_range: tuple[float, float],
        pitch_deg_range: tuple[float, float],
        c_offset: float,
        stage_name: str,
        min_h_after: float,
    ) -> Optional[np.ndarray]:
        r = self._curr_rng
        ym90 = yaw_mod_90(cube_yaw)
        cx, cy = float(cube_xy[0]), float(cube_xy[1])
        h_bot = float(r.uniform(*h_bottom_range))
        cz = SURFACE_Z + CUBE_HALF + h_bot
        q0_est = float(-np.arctan2(cy - self.ik.p_pan[1], cx - self.ik.p_pan[0]))
        pitch_deg = float(r.uniform(*pitch_deg_range))
        pitch_rad = float(np.radians(pitch_deg))
        q4 = _closing_q4(self.ik, q0_est, pitch_rad, ym90, READY_Q4_RAD)
        c_axis = self.ik.closing_axis_world(q0_est, pitch_rad, q4)
        tcp = np.array([cx, cy, cz], dtype=np.float64) - float(c_offset) * c_axis
        tcp = np.clip(tcp, self.shield.tcp_bounds_lo, self.shield.tcp_bounds_hi)

        q5 = solve_nearest(self.ik, tcp, pitch_rad, q4, self.q_ready)
        if q5 is None:
            return None
        q_open = np.concatenate([q5, [0.42]]).astype(np.float64)
        q_close = np.concatenate([q5, [0.05]]).astype(np.float64)
        if self.shield.min_monitor_clearance_mm(q_close) < self.shield.min_clearance_mm + 2.0:
            return None

        mujoco.mj_resetData(self.model, self.data)
        self._set_robot_pose(q_open)
        mujoco.mj_forward(self.model, self.data)
        # Place cube at the measured in-jaw pocket flush with the jaw axes (a_act, c_act, h_act)
        q_act = self.data.qpos[self.ik.qadrs]
        p_act = float(q_act[1] + q_act[2] + q_act[3])
        c_act = self.ik.closing_axis_world(float(q_act[0]), p_act, float(q_act[4]))
        a_act = self.ik.approach_axis_world(float(q_act[0]), p_act)
        c_act = c_act / max(float(np.linalg.norm(c_act)), 1e-9)
        a_act = a_act / max(float(np.linalg.norm(a_act)), 1e-9)
        h_act = np.cross(a_act, c_act)
        h_act = h_act / max(float(np.linalg.norm(h_act)), 1e-9)
        c_act = np.cross(h_act, a_act)
        rot_mat = np.column_stack([c_act, h_act, a_act]).reshape(9)
        cube_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(cube_quat, rot_mat)

        tcp_act = self.data.site_xpos[self.ik.sid_tcp].copy()
        cube_p = tcp_act + 0.0020 * a_act + 0.0105 * c_act

        def _place_in_jaws() -> None:
            self.data.qpos[self.mon.cube_qadr : self.mon.cube_qadr + 3] = cube_p
            self.data.qpos[self.mon.cube_qadr + 3 : self.mon.cube_qadr + 7] = cube_quat
            self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0

        _place_in_jaws()
        mujoco.mj_forward(self.model, self.data)
        if self.mon.contacts(self.data)["robot_obstacle"]:
            return None

        # Close jaws smoothly onto the cube, then let physics settle under gravity
        q_open_phys = np.clip(q_open + self._joint_zero_bias, self._q_lo, self._q_hi)
        q_close_phys = np.clip(q_close + self._joint_zero_bias, self._q_lo, self._q_hi)
        for k in range(1, 61):
            u = min(1.0, k / 50.0)
            self.data.ctrl[self.ik.act_ids] = q_open_phys + u * (q_close_phys - q_open_phys)
            if k <= 38:
                _place_in_jaws()
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[self.ik.act_ids] = q_close_phys
        for _ in range(35):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        c_end = self.mon.contacts(self.data)
        if not (c_end["fixed"] and c_end["moving"]):
            return None
        if c_end["robot_obstacle"] or c_end["cube_floor"]:
            return None
        if self.mon.cube_bottom_above_surface(self.data) < min_h_after:
            return None

        self._has_lifted = True
        self._lift_milestone_paid = True  # anti-free-milestone guard
        self._reset_stage = stage_name
        return q_close

    def _try_reset_soft_drop_release(self) -> Optional[np.ndarray]:
        r = self._curr_rng
        cx = float(TARGET_XY[0] + r.uniform(-0.008, 0.008))
        cy = float(TARGET_XY[1] + r.uniform(-0.008, 0.008))
        cyaw = float(np.radians(r.uniform(-10.0, 10.0)))
        q0_est = float(-np.arctan2(cy - self.ik.p_pan[1], cx - self.ik.p_pan[0]))
        pitch_rad = float(np.radians(r.uniform(47.0, 53.0)))
        q4 = _closing_q4(self.ik, q0_est, pitch_rad, cyaw, READY_Q4_RAD)
        c_axis = self.ik.closing_axis_world(q0_est, pitch_rad, q4)
        a_axis = self.ik.approach_axis_world(q0_est, pitch_rad)

        # Two sub-variants: (a) right above resting cube with half-open jaws (Stage 4 -> 5),
        # (b) slightly retracted with open jaws (Stage 5 -> 2.0s hold).
        if float(r.uniform()) < 0.55:
            tcp = np.array([cx, cy, SURFACE_Z + CUBE_HALF + float(r.uniform(0.006, 0.016))]) - 0.013 * c_axis
            tcp -= float(r.uniform(0.010, 0.025)) * a_axis
            grip = float(r.uniform(0.18, 0.30))
        else:
            tcp = np.array([cx, cy, SURFACE_Z + CUBE_HALF + float(r.uniform(0.022, 0.045))]) - 0.013 * c_axis
            tcp -= float(r.uniform(0.030, 0.065)) * a_axis
            grip = float(r.uniform(0.28, 0.45))
        tcp = np.clip(tcp, self.shield.tcp_bounds_lo, self.shield.tcp_bounds_hi)

        q5 = solve_nearest(self.ik, tcp, pitch_rad, q4, self.q_ready)
        if q5 is None:
            return None
        q_cmd = np.concatenate([q5, [grip]]).astype(np.float64)
        if self.shield.min_monitor_clearance_mm(q_cmd) < self.shield.min_clearance_mm + 2.0:
            return None

        mujoco.mj_resetData(self.model, self.data)
        self._set_robot_pose(q_cmd)
        self._set_cube_pose(cx, cy, CUBE_CENTER_Z, cyaw)
        mujoco.mj_forward(self.model, self.data)
        c0 = self.mon.contacts(self.data)
        if c0["robot_obstacle"] or c0["robot_cube"]:
            return None
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        c1 = self.mon.contacts(self.data)
        if c1["robot_obstacle"] or self.mon.target_margin_mm(self.data) < 0.0:
            return None
        if not self.mon.resting_on_floor(self.data):
            return None

        self._has_lifted = True
        self._lift_milestone_paid = True  # anti-free-milestone guard
        self._reset_stage = "soft_drop_release"
        return q_cmd

    def _choose_reset_stage(self, requested: Optional[str]) -> str:
        if requested is not None:
            if requested not in RESET_STAGES:
                raise ValueError(f"Unknown reset_stage {requested!r}; expected one of {RESET_STAGES}")
            return requested
        if self.eval_mode or not self.curriculum_enabled:
            return "ready"
        probs = np.array([self._stage_probs[s] for s in RESET_STAGES], dtype=np.float64)
        probs = probs / max(float(np.sum(probs)), 1e-12)
        return str(self._curr_rng.choice(RESET_STAGES, p=probs))

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        if seed is not None:
            seed = int(seed)
            if OFFICIAL_SEED_RANGE[0] <= seed < OFFICIAL_SEED_RANGE[1] and not self.allow_official_seeds:
                raise ValueError(
                    f"Seed {seed} is a sealed official evaluation seed (0..9); "
                    "pass allow_official_seeds=True only for the final Gate 5 evaluation."
                )
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._dr_rng = np.random.default_rng([seed, 101])
            self._curr_rng = np.random.default_rng([seed, 202])

        self._init_episode_state()

        sx = float(self._rng.uniform(*SPAWN_X))
        sy = float(self._rng.uniform(*SPAWN_Y))
        syaw = float(self._rng.uniform(-np.pi, np.pi))
        self._spawn = (sx, sy, syaw)
        self._sample_dr()

        opts = options or {}
        req_stage = opts.get("reset_stage")
        stage_choice = self._choose_reset_stage(req_stage)

        q_cmd_init: Optional[np.ndarray] = None
        if stage_choice in ("pre_grasp", "grasp_pocket", "grasp_closed"):
            bridge_fn = {
                "pre_grasp": self._try_reset_pre_grasp,
                "grasp_pocket": self._try_reset_grasp_pocket,
                "grasp_closed": self._try_reset_grasp_closed,
            }[stage_choice]
            for _attempt in range(BRIDGE_RESET_ATTEMPTS):
                q_cmd_init = bridge_fn(sx, sy, syaw)
                if q_cmd_init is not None:
                    break
        elif stage_choice == "grasped_lifted":
            xy = np.array([
                float(np.clip(sx + self._curr_rng.uniform(-0.01, 0.01), 0.265, 0.335)),
                float(np.clip(sy + self._curr_rng.uniform(-0.01, 0.01), -0.065, 0.065)),
            ])
            q_cmd_init = self._try_reset_grasped(
                xy, syaw, (0.042, 0.068), (62.0, 75.0), 0.020, "grasped_lifted", 0.025
            )
        elif stage_choice == "above_target":
            for _attempt in range(ABOVE_TARGET_RESET_ATTEMPTS):
                xy = TARGET_XY + self._curr_rng.uniform(-0.008, 0.008, size=2)
                yaw_t = float(np.radians(self._curr_rng.uniform(-10.0, 10.0)))
                q_cmd_init = self._try_reset_grasped(
                    xy,
                    yaw_t,
                    ABOVE_TARGET_H_BOTTOM_RANGE,
                    (48.0, 54.0),
                    0.013,
                    "above_target",
                    ABOVE_TARGET_MIN_H_AFTER,
                )
                if q_cmd_init is not None:
                    break
        elif stage_choice == "soft_drop_release":
            q_cmd_init = self._try_reset_soft_drop_release()

        if q_cmd_init is None:
            q_cmd_init = self._reset_ready(sx, sy, syaw)
        # Horizon of the ACTUAL reset stage (after any fallback to ``ready``).
        self._episode_max_steps = self.compute_episode_max_steps(self._reset_stage)

        self.data.time = 0.0
        self.cmd_state = self.shield.make_command_state(q_cmd_init)
        self._driver_cmd = q_cmd_init.copy()
        self._cmd_queue = deque([q_cmd_init.copy() for _ in range(max(1, self._delay_steps))])
        self._min_monitor_clear_mm = float(self.mon.min_monitor_clearance_mm(self.data))

        # Vision initialization matching real rollout perception at each reset stage
        if self._reset_stage == "ready":
            self._update_vision(force=True)
        elif self._reset_stage in ("pre_grasp", "grasp_pocket", "grasp_closed"):
            # In a real rollout arriving at pre_grasp / the pocket / a closed (unlifted) grasp, the
            # cube was observed before entering 90 mm; then the real latch rule applies.
            self._update_vision(force=True)
            self._update_vision(force=False)
        else:
            # Carrying / releasing: prior spawn was observed before occlusion; then apply real latch rule.
            self._latched_xy = np.array([sx, sy], dtype=np.float64) + self._xy_bias
            self._latched_yaw = float(syaw + self._yaw_bias)
            self._is_latched = True
            self._update_vision(force=False)

        c = self.mon.contacts(self.data)
        both_jaws = bool(c["fixed"] and c["moving"])
        q_meas = self.get_q_meas()
        q_obs = self._observed_q(q_meas, both_jaws)
        snap0 = self._obs_builder.make_snap(q_obs, self.cmd_state.grip_cmd, self._prev_action)
        self._history = [snap0, snap0.copy()]  # replicate padding
        obs = self._build_obs(q_obs, None, is_first_step=True)
        self._q_obs_last = q_obs

        geo = self._judge_geometry(c)
        geo["resting_inside"] = bool(geo["margin_mm"] >= 0.0 and self.mon.resting_on_floor(self.data))
        geo["fully_released"] = bool(
            (not c["robot_cube"])
            and self.data.qpos[self._qadr_grip] >= RELEASE_GRIP_RAD
            and geo["d3_eef_cube"] >= RELEASE_DIST_M
        )
        obs = self._compose_obs(
            obs,
            contacts=c,
            resting_inside=bool(geo["resting_inside"]),
            fully_released=bool(geo["fully_released"]),
        )
        self._phi_prev, self._stage_idx = compute_potential(self._potential_input(geo, both_jaws), self.reward_weights)
        self._max_stage_reached = int(self._stage_idx)
        self._reached_grasp = bool(self._stage_idx >= 1 or both_jaws)
        self._reached_lift = bool(self._has_lifted)
        self._reached_place = bool(self._stage_idx >= 3)
        self._reached_release = bool(self._stage_idx >= 5)

        info = {
            "spawn_xy": (sx, sy),
            "spawn_yaw_rad": syaw,
            "reset_stage": self._reset_stage,
            "curriculum_phase": self._curriculum_phase,
            "curriculum_level_id": int(self._episode_level_id),
            "episode_max_steps": int(self._episode_max_steps),
            "phi": float(self._phi_prev),
            "stage_idx": int(self._stage_idx),
            "max_stage_reached": int(self._max_stage_reached),
            "is_latched": bool(self._is_latched),
            "latched_xy": self._latched_xy.copy(),
            "latched_yaw": float(self._latched_yaw),
            "empty_grip_triggered": False,
            "is_success": False,
            "failure_reason": "",
        }
        return obs, info

    def _build_obs(
        self, q_obs: np.ndarray, q_obs_prev: Optional[np.ndarray], *, is_first_step: bool
    ) -> np.ndarray:
        tcp_meas = self.shield.fk_tcp(q_obs)
        obs = self._obs_builder.build(
            q_meas=q_obs,
            q_meas_prev=q_obs_prev,
            tcp_meas=tcp_meas,
            tcp_cmd=self.cmd_state.tcp_cmd,
            grip_cmd=self.cmd_state.grip_cmd,
            latched_xy=self._latched_xy,
            latched_yaw=self._latched_yaw,
            is_latched=self._is_latched,
            prev_action=self._prev_action,
            elapsed_time_s=float(self.data.time),
            hist_t1=self._history[0],
            hist_t2=self._history[1],
            is_first_step=is_first_step,
        )
        assert obs.shape == (OBSERVATION_SIZE,)
        return obs

    # ------------------------------------------------- privileged 91D (teacher only)
    def get_last_actor_obs_66d(self) -> np.ndarray:
        """Copy of the last 66D real-sensor actor observation (``obs[:66]`` in privileged mode)."""
        return self._last_actor_obs_66d.copy()

    def _compose_obs(
        self,
        obs_66d: np.ndarray,
        *,
        contacts: dict[str, bool],
        resting_inside: bool,
        fully_released: bool,
    ) -> np.ndarray:
        """``actor_66d``: returns ``obs_66d`` unchanged. ``privileged``: ``[obs_66d, extra_25d]`` (91D;
        with ``honest_privileged_xy`` the cube XY / XY velocity / yaw / margin of ``extra_25d`` are
        vision-honest estimates). ``privileged_honest``: ``[obs_66d, extra_10d]`` (76D, no GT cube
        xy / yaw / margin)."""
        self._last_actor_obs_66d = np.asarray(obs_66d, dtype=np.float32).copy()
        self._last_obs_contacts = dict(contacts)
        self._last_obs_resting_inside = bool(resting_inside)
        self._last_obs_fully_released = bool(fully_released)
        if self.obs_mode == "privileged_honest":
            extra10 = self._honest_extra_10d(contacts, resting_inside, fully_released)
            obs_76d = np.concatenate([self._last_actor_obs_66d, extra10]).astype(np.float32)
            assert obs_76d.shape == (HONEST_OBS_SIZE,)
            return obs_76d
        if self.obs_mode != "privileged":
            return obs_66d
        extra = self._privileged_extra_25d(contacts, resting_inside, fully_released)
        obs = np.concatenate([self._last_actor_obs_66d, extra]).astype(np.float32)
        assert obs.shape == (PRIVILEGED_OBS_SIZE,)
        return obs

    def _get_obs(self) -> np.ndarray:
        """Re-compose the observation for the CURRENT simulator state without advancing the episode.

        The 66D actor part is the last real-sensor observation (``get_last_actor_obs_66d``) and the
        contacts / ``resting_inside`` / ``fully_released`` flags are exactly those of the latest reset /
        step; only the teacher extra (91D / 76D) is re-evaluated from ``self.data``. Used to probe
        which simulator quantities leak into the teacher observation.
        """
        return self._compose_obs(
            self._last_actor_obs_66d.copy(),
            contacts=dict(self._last_obs_contacts),
            resting_inside=bool(self._last_obs_resting_inside),
            fully_released=bool(self._last_obs_fully_released),
        )

    def _psi_ee_gt(self) -> float:
        """World yaw of the jaw closing axis from the simulator joint state (as in ``_judge_geometry``)."""
        q = self.data.qpos[self.ik.qadrs]
        pitch = float(q[1] + q[2] + q[3])
        c_axis = self.ik.closing_axis_world(float(q[0]), pitch, float(q[4]))
        return float(np.arctan2(c_axis[1], c_axis[0]))

    def _privileged_extra_25d(
        self, contacts: dict[str, bool], resting_inside: bool, fully_released: bool
    ) -> np.ndarray:
        cube = self._cube_pos()
        cube_vel = self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3].copy()
        p_pocket = self._pocket_point()
        if self.honest_privileged_xy:
            # Vision-Honest 91D masking: ZERO ground-truth cube XY / XY velocity / yaw / margin.
            # Holding (both jaws on the cube) -> the cube is where the jaw pocket is, aligned with the
            # jaws; otherwise -> the vision latch (DR bias / jitter included). Only Z is ground truth.
            holding = bool(contacts.get("fixed", False) and contacts.get("moving", False))
            est_xy = p_pocket[:2] if holding else self._latched_xy
            est_yaw = self._psi_ee_gt() if holding else float(self._latched_yaw)
            est_cube_pos = np.array([float(est_xy[0]), float(est_xy[1]), float(cube[2])], dtype=np.float64)
            est_cube_vel = np.array([0.0, 0.0, float(cube_vel[2])], dtype=np.float64)
            est_margin_mm = float(target_margin_mm_from_pose(float(est_xy[0]), float(est_xy[1]), est_yaw))
            cube_in, vel_in, psi_in, margin_in = est_cube_pos, est_cube_vel, float(est_yaw), est_margin_mm
        else:
            cube_in = cube
            vel_in = cube_vel
            psi_in = float(self.mon.cube_yaw(self.data))
            margin_in = float(self.mon.target_margin_mm(self.data))
        return build_privileged_extra_25d(
            cube_pos=cube_in,
            cube_vel=vel_in,
            psi_cube=psi_in,
            p_pocket=p_pocket,
            h_bottom=float(self.mon.cube_bottom_above_surface(self.data)),
            margin_mm=margin_in,
            contact_fixed_jaw=bool(contacts.get("fixed", False)),
            contact_moving_jaw=bool(contacts.get("moving", False)),
            contact_cube_floor=bool(contacts.get("cube_floor", False)),
            contact_robot_floor=bool(contacts.get("robot_floor", False)),
            has_lifted=bool(self._has_lifted),
            resting_inside=bool(resting_inside),
            fully_released=bool(fully_released),
            hold_steps=int(self._hold_steps),
            friction_scale=float(self._friction_scale),
            latency_ms=float(self._latency_ms),
        )

    def _honest_extra_10d(
        self, contacts: dict[str, bool], resting_inside: bool, fully_released: bool
    ) -> np.ndarray:
        """Vision-Honest 10D extra (contacts, h_bottom, cube v_z, judge phase flags; no GT xy/yaw/margin)."""
        cube_vel = self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3].copy()
        return build_honest_extra_10d(
            contact_fixed_jaw=bool(contacts.get("fixed", False)),
            contact_moving_jaw=bool(contacts.get("moving", False)),
            contact_cube_floor=bool(contacts.get("cube_floor", False)),
            contact_robot_floor=bool(contacts.get("robot_floor", False)),
            h_bottom=float(self.mon.cube_bottom_above_surface(self.data)),
            cube_vel=cube_vel,
            has_lifted=bool(self._has_lifted),
            resting_inside=bool(resting_inside),
            fully_released=bool(fully_released),
            hold_steps=int(self._hold_steps),
        )

    def _pocket_point(self) -> np.ndarray:
        """Grasp pocket point between the jaws (reward geometry / privileged teacher state only)."""
        tcp = self._tcp_gt()
        q = self.data.qpos[self.ik.qadrs]
        pitch = float(q[1] + q[2] + q[3])
        c_axis = self.ik.closing_axis_world(float(q[0]), pitch, float(q[4]))
        a_axis = self.ik.approach_axis_world(float(q[0]), pitch)
        c_unit = c_axis / max(float(np.linalg.norm(c_axis)), 1e-9)
        a_unit = a_axis / max(float(np.linalg.norm(a_axis)), 1e-9)
        return tcp + POCKET_C_OFFSET_M * c_unit + POCKET_A_OFFSET_M * a_unit

    def _judge_geometry(self, c_end: dict[str, bool]) -> dict[str, Any]:
        tcp = self._tcp_gt()
        cube = self._cube_pos()
        q = self.data.qpos[self.ik.qadrs]
        pitch = float(q[1] + q[2] + q[3])
        c_axis = self.ik.closing_axis_world(float(q[0]), pitch, float(q[4]))
        a_axis = self.ik.approach_axis_world(float(q[0]), pitch)
        c_unit = c_axis / max(float(np.linalg.norm(c_axis)), 1e-9)
        a_unit = a_axis / max(float(np.linalg.norm(a_axis)), 1e-9)
        # Reward-only grasp pocket point between the jaws (zero change to the 66D observation).
        p_pocket = tcp + POCKET_C_OFFSET_M * c_unit + POCKET_A_OFFSET_M * a_unit
        return {
            "d_pocket": float(np.linalg.norm(p_pocket - cube)),
            "d3_eef_cube": float(np.linalg.norm(tcp - cube)),
            "dxy_eef_cube": float(np.linalg.norm(tcp[:2] - cube[:2])),
            "dxy_cube_tgt": float(np.linalg.norm(cube[:2] - TARGET_XY)),
            "h_bottom": float(self.mon.cube_bottom_above_surface(self.data)),
            "margin_mm": float(self.mon.target_margin_mm(self.data)),
            "psi_ee": float(np.arctan2(c_axis[1], c_axis[0])),
            "psi_cube": float(self.mon.cube_yaw(self.data)),
            "q_grip": float(self.data.qpos[self._qadr_grip]),
            "resting_inside": False,
            "fully_released": False,
        }

    def _potential_input(self, geo: dict[str, Any], both_jaws: bool) -> PotentialInput:
        return PotentialInput(
            has_lifted=bool(self._has_lifted),
            resting_inside=bool(geo["resting_inside"]),
            fully_released=bool(geo["fully_released"]),
            bottom_xy_inside=bool(geo["margin_mm"] >= 0.0),
            both_jaws=bool(both_jaws),
            hold_steps=int(self._hold_steps),
            q_grip=float(geo["q_grip"]),
            d3_eef_cube=float(geo["d3_eef_cube"]),
            dxy_eef_cube=float(geo["dxy_eef_cube"]),
            dxy_cube_tgt=float(geo["dxy_cube_tgt"]),
            h_bottom=float(geo["h_bottom"]),
            margin_mm=float(geo["margin_mm"]),
            psi_ee=float(geo["psi_ee"]),
            psi_cube=float(geo["psi_cube"]),
            d_pocket=(None if geo.get("d_pocket") is None else float(geo["d_pocket"])),
        )

    def inject_cube_displacement(self, disp_m: float, rng: Optional[np.random.Generator] = None) -> bool:
        r = rng if rng is not None else self._dr_rng
        q_adr = self.mon.cube_qadr
        old_qpos = self.data.qpos[q_adr : q_adr + 7].copy()
        cube_xy = old_qpos[:2].copy()
        tcp_xy = self._tcp_gt()[:2]
        for _ in range(32):
            ang = float(r.uniform(-np.pi, np.pi))
            new_xy = cube_xy + float(disp_m) * np.array([np.cos(ang), np.sin(ang)])
            new_xy = np.clip(new_xy, EMPTY_GRIP_BOX_LO, EMPTY_GRIP_BOX_HI)
            if float(np.linalg.norm(new_xy - tcp_xy)) < EMPTY_GRIP_MIN_TCP_DIST_M:
                continue
            self.data.qpos[q_adr : q_adr + 2] = new_xy
            self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            if self.mon.contacts(self.data)["robot_cube"]:
                self.data.qpos[q_adr : q_adr + 7] = old_qpos
                mujoco.mj_forward(self.model, self.data)
                continue
            self._empty_grip_triggered = True
            return True
        return False

    # -------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM)
        if not np.all(np.isfinite(a)):
            raise ValueError("action contains NaN or infinity")
        a = np.clip(a, -1.0, 1.0)

        snap_t = self._obs_builder.make_snap(self._q_obs_last, self.cmd_state.grip_cmd, self._prev_action)
        self._history = [snap_t, self._history[0]]
        q_obs_prev = self._q_obs_last.copy()
        prev_action = self._prev_action.copy()
        prev_has_lifted = bool(self._has_lifted)

        res = self.shield.step(self.cmd_state, a, self.get_q_meas())
        q_from = self.cmd_state.q_cmd.copy()
        q_to = res.q_next.copy()
        self.cmd_state = res.state

        cube_xy_before = self.data.xpos[self.mon.cube_bid][:2].copy()
        any_robot_cube = False
        any_obstacle = False
        any_floor = False
        any_monitor = False
        any_other = False  # robot <-> obstacle other than floor/monitor, tracked per substep
        step_min_clr = 999.0
        max_step = self._vel_scale * self.shield.max_vel * self._timestep

        for k in range(1, self._frame_skip + 1):
            q_interp = q_from + (k / self._frame_skip) * (q_to - q_from)
            if self._delay_steps <= 0:
                delayed = q_interp
            else:
                self._cmd_queue.append(q_interp.copy())
                if len(self._cmd_queue) > self._delay_steps:
                    delayed = self._cmd_queue.popleft()
                else:
                    delayed = self._cmd_queue[0]
            self._driver_cmd = self._driver_cmd + np.clip(delayed - self._driver_cmd, -max_step, max_step)
            self.data.ctrl[self.ik.act_ids] = np.clip(
                self._driver_cmd + self._joint_zero_bias, self._q_lo, self._q_hi
            )
            mujoco.mj_step(self.model, self.data)

            c = self.mon.contacts(self.data)
            any_robot_cube |= c["robot_cube"]
            any_obstacle |= c["robot_obstacle"]
            any_floor |= c["robot_floor"]
            any_monitor |= c["monitor_hit"]
            any_other |= bool(
                c.get(
                    "other_obstacle",
                    c["robot_obstacle"] and not c["robot_floor"] and not c["monitor_hit"],
                )
            )

            if self._has_lifted and c["cube_floor"]:
                if (
                    self.mon.cube_bottom_above_surface(self.data) <= PUSH_RESET_BOTTOM_M
                    and not (self.mon.target_margin_mm(self.data) >= 0.0)
                ):
                    self._has_lifted = False
                    self._lift_streak = 0
                    self._lift_reset_count += 1

            if k in MONITOR_CHECK_SUBSTEPS:
                clr = self.mon.min_monitor_clearance_mm(self.data)
                step_min_clr = min(step_min_clr, clr)

        self._step_count += 1
        self._min_monitor_clear_mm = min(self._min_monitor_clear_mm, step_min_clr)
        self._episode_collision |= any_obstacle
        self._episode_robot_floor |= any_floor
        self._episode_monitor_hit |= any_monitor
        cube_xy_disp_mm = float(np.linalg.norm(self.data.xpos[self.mon.cube_bid][:2] - cube_xy_before) * 1000.0)

        if self._empty_grip_armed and not self._empty_grip_triggered and not self._has_lifted:
            q_m = self.get_q_meas()
            tcp_m = self.shield.fk_tcp(q_m)
            if (
                self._is_latched
                and tcp_m[2] <= EMPTY_GRIP_Z_MAX
                and not any_robot_cube
                and q_m[5] >= EMPTY_GRIP_GRIP_MIN
            ):
                disp = float(self._dr_rng.uniform(*EMPTY_GRIP_DISP_RANGE_M))
                self.inject_cube_displacement(disp)

        c_end = self.mon.contacts(self.data)
        both_jaws = bool(c_end["fixed"] and c_end["moving"])

        if both_jaws and self.mon.cube_bottom_above_surface(self.data) >= LIFT_HEIGHT_M:
            self._lift_streak += 1
        else:
            self._lift_streak = 0
        if self._lift_streak >= LIFT_STREAK_REQUIRED:
            self._has_lifted = True

        geo = self._judge_geometry(c_end)
        tcp_gt = self._tcp_gt()
        cube = self._cube_pos()
        bottom_xy_inside = geo["margin_mm"] >= 0.0
        resting_inside = bool(bottom_xy_inside and self.mon.resting_on_floor(self.data))
        fully_released = bool(
            (not any_robot_cube)
            and self.data.qpos[self._qadr_grip] >= RELEASE_GRIP_RAD
            and float(np.linalg.norm(tcp_gt - cube)) >= RELEASE_DIST_M
        )
        retreated = bool(geo["dxy_eef_cube"] >= RETREAT_DXY_M)
        geo["resting_inside"] = resting_inside
        geo["fully_released"] = fully_released

        base_ok = self._has_lifted and resting_inside and fully_released
        released_before = bool(self._released_once)
        self._released_once |= bool(base_ok)
        self._hold_steps = self._hold_steps + 1 if (base_ok and retreated) else 0
        self._hold_steps_rule = self._hold_steps_rule + 1 if base_ok else 0
        within_time = float(self.data.time) <= EPISODE_TIME_LIMIT_S + 1e-9
        is_success = bool(self._hold_steps >= HOLD_STEPS_REQUIRED and within_time)
        is_success_rule = bool(self._hold_steps_rule >= HOLD_STEPS_REQUIRED and within_time)

        out_of_ws = bool(
            not (WS_LO[0] <= cube[0] <= WS_HI[0])
            or not (WS_LO[1] <= cube[1] <= WS_HI[1])
            or cube[2] < SURFACE_Z - 0.01
        )

        self._update_vision()
        q_meas = self.get_q_meas()
        q_obs = self._observed_q(q_meas, both_jaws)
        self._prev_action = a.copy()
        obs = self._build_obs(q_obs, q_obs_prev, is_first_step=False)
        self._q_obs_last = q_obs
        obs = self._compose_obs(
            obs, contacts=c_end, resting_inside=resting_inside, fully_released=fully_released
        )

        phi_next, stage_idx = compute_potential(self._potential_input(geo, both_jaws), self.reward_weights)
        final_yaw = float(geo["psi_cube"])
        reward, terms, paid = compute_step_reward(
            RewardStepInput(
                phi_prev=self._phi_prev,
                phi_next=phi_next,
                is_success=is_success,
                out_of_workspace=out_of_ws,
                prev_has_lifted=prev_has_lifted,
                has_lifted=bool(self._has_lifted),
                lift_milestone_paid=self._lift_milestone_paid,
                both_jaws=both_jaws,
                margin_mm=float(geo["margin_mm"]),
                final_yaw=final_yaw,
                any_robot_obstacle_in_step=any_obstacle,
                step_min_mon_clr_mm=step_min_clr,
                cube_xy_disp_mm=cube_xy_disp_mm,
                shield_hard=res.shield_hard,
                shield_vel_scale=res.shield_vel_scale,
                action=a,
                prev_action=prev_action,
                any_robot_floor_in_step=bool(any_floor),
                any_monitor_hit_in_step=bool(any_monitor),
                any_other_obstacle_in_step=bool(any_other),
                released_once=released_before,
                robot_cube_contact_in_step=bool(any_robot_cube),
            ),
            config=self.reward_weights,
        )
        phi_prev_val = float(self._phi_prev)
        self._lift_milestone_paid = paid
        self._phi_prev = phi_next
        self._stage_idx = stage_idx
        self._max_stage_reached = max(self._max_stage_reached, int(stage_idx))
        self._reached_grasp |= bool(stage_idx >= 1 or both_jaws)
        self._reached_lift |= bool(self._has_lifted)
        self._reached_place |= bool(stage_idx >= 3)
        self._reached_release |= bool(stage_idx >= 5)

        terminated = bool(is_success or out_of_ws)
        truncated = bool((not terminated) and self._step_count >= self._episode_max_steps)
        failure_reason = "out_of_workspace" if (out_of_ws and not is_success) else ""

        info: dict[str, Any] = {
            "is_success": is_success,
            "is_success_rule": is_success_rule,
            "failure_reason": failure_reason,
            "reset_stage": self._reset_stage,
            "curriculum_phase": self._curriculum_phase,
            "curriculum_level_id": int(self._episode_level_id),
            "episode_max_steps": int(self._episode_max_steps),
            "has_lifted": bool(self._has_lifted),
            "lift_reset_count": int(self._lift_reset_count),
            "hold_steps": int(self._hold_steps),
            "hold_steps_rule": int(self._hold_steps_rule),
            "resting_inside": resting_inside,
            "fully_released": fully_released,
            "retreated": retreated,
            "both_jaws": both_jaws,
            "margin_mm": float(geo["margin_mm"]),
            "final_yaw_deg": float(np.degrees(final_yaw)),
            "elapsed_time_s": float(self.data.time),
            "elapsed_steps": int(self._step_count),
            "any_robot_obstacle": bool(any_obstacle),
            "any_robot_floor": bool(any_floor),
            "any_monitor_hit": bool(any_monitor),
            "any_other_obstacle": bool(any_other),
            "episode_collision": bool(self._episode_collision),
            "episode_robot_floor": bool(self._episode_robot_floor),
            "episode_monitor_hit": bool(self._episode_monitor_hit),
            "min_monitor_clear_mm": float(self._min_monitor_clear_mm),
            "step_min_monitor_clear_mm": float(step_min_clr),
            "shield_hard": bool(res.shield_hard),
            "shield_vel_scale": float(res.shield_vel_scale),
            "shield_ik_projected": bool(res.ik_projected),
            "shield_monitor_clamped": bool(res.monitor_clamped),
            "shield_max_vel_ratio": float(res.max_vel_ratio),
            "is_latched": bool(self._is_latched),
            "latched_xy": self._latched_xy.copy(),
            "latched_yaw": float(self._latched_yaw),
            "out_of_workspace": out_of_ws,
            "stage_idx": int(stage_idx),
            "max_stage_reached": int(self._max_stage_reached),
            "reached_grasp": bool(self._reached_grasp),
            "reached_lift": bool(self._reached_lift),
            "reached_place": bool(self._reached_place),
            "reached_release": bool(self._reached_release),
            "phi_prev": phi_prev_val,
            "phi": float(phi_next),
            "empty_grip_triggered": bool(self._empty_grip_triggered),
            "spawn_xy": (self._spawn[0], self._spawn[1]),
            "spawn_yaw_rad": float(self._spawn[2]),
            "cube_xy_disp_mm": cube_xy_disp_mm,
            "reward_terms": terms,
        }
        return obs, float(reward), terminated, truncated, info

    # --------------------------------------------------------------- rendering
    def render_camera(self, camera_name: str = "top_view") -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def render(self) -> Optional[np.ndarray]:
        return self.render_camera("top_view")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
