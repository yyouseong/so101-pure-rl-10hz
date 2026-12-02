"""Potential-based shaped reward for the 10 Hz pure-RL Pick-and-Place MDP (design doc §3.4).

Follows Week 11's ``(reward, terms)`` breakdown contract:
    ``abs(sum(terms.values()) - reward) < 1e-12``
All weights are read from ``config.yaml``'s ``reward`` section (with defaults matching
``RewardWeights``, the Phase 2 reward version).

Phase 2 changes (v2.0):
- ``prog_gamma = 1.0``: the progress term ``prog_scale * (prog_gamma * Phi' - Phi)`` telescopes
  exactly, so holding a state no longer "bleeds" ``(1 - gamma) * Phi`` per step (which made idling
  in high-potential states net-negative and long carries costly). SAC's own Bellman discount stays
  in ``training.gamma`` (0.99).
- Collision penalties are separated: robot<->floor (light, -0.20), robot<->monitor (-1.5) and
  robot<->other obstacle (-1.5). Legacy callers that only set ``any_robot_obstacle_in_step`` get
  ``obstacle_collision_penalty``.
- Stage 0 potential is pocket-centered and C^0-continuous, bounded in ``[0, 0.95] < 1.0``.
  Its distance term is multi-scale: ``0.25 * (1 - clip(d / 0.22)) + 0.25 * exp(-12 d)`` (in
  ``[0, 0.50]``), giving a stronger far-approach gradient than the former ``0.50 * exp(-10 d)``.

Phase 2C exploration balance (weights only; potential, terms and collision penalties unchanged):
``prog_scale 3.0 -> 4.0``, ``smooth_diff_coef 0.02 -> 0.005``, ``smooth_mag_coef 0.003 -> 0.001``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Optional, Union

import numpy as np

REWARD_VERSION = "v2.0"
GAMMA = 0.99  # SAC Bellman discount (training.gamma); NOT used by the progress term anymore.

# Keys that may still appear in older ``reward:`` config sections; accepted and mapped/ignored.
_LEGACY_REWARD_KEYS = ("gamma", "collision_penalty")


@dataclass(frozen=True)
class RewardWeights:
    """All reward weights (Phase 2 defaults; mirrored in ``config.yaml``'s ``reward`` section)."""

    prog_gamma: float = 1.0
    prog_scale: float = 4.0  # Phase 2C (was 3.0)
    lift_milestone: float = 3.0
    lift_reset_penalty: float = -1.5
    quality_margin_coef: float = 0.20
    quality_margin_cap_mm: float = 12.5
    quality_yaw_coef: float = 0.80
    floor_collision_penalty: float = -0.20
    monitor_collision_penalty: float = -1.5
    obstacle_collision_penalty: float = -1.5
    monitor_soft_mm: float = 25.0
    monitor_soft_coef: float = 0.5
    push_coef: float = 0.02
    push_deadzone_mm: float = 2.0
    shield_hard_penalty: float = 0.05
    shield_vel_coef: float = 0.03
    time_penalty: float = -0.02
    smooth_diff_coef: float = 0.005  # Phase 2C (was 0.02)
    smooth_mag_coef: float = 0.001  # Phase 2C (was 0.003)
    success_bonus: float = 20.0
    out_of_ws_penalty: float = -3.0
    # v2.1 monotone Stage-0 grip shaping (0 = legacy v2.0 potential, 1 = enabled). With the legacy
    # grip term an open gripper peaks at 28 mm and loses potential closer in (hover local optimum).
    # v2.1: constant open bonus + close bonus that grows inside the pocket -> Phi strictly
    # decreasing in d_pocket for every fixed grip, still bounded by 0.5 + 0.2 + 0.20 + 0.05 < 1.0.
    s0_monotone: float = 0.0
    s0_open_bonus: float = 0.05
    s0_close_bonus: float = 0.20
    s0_pocket_outer_m: float = 0.040
    s0_pocket_inner_m: float = 0.008
    # v2.2 split post-lift stages (0 = legacy Stage 2-5 potential, 1 = enabled):
    #   lift (h_bottom < carry_h) -> carry (horizontal only, soft band above carry_h_hi)
    #   -> descend (dxy_cube_tgt <= place_r: horizontal + vertical) -> release (open the gripper only)
    #   -> retreat (move away; touching the cube after the first release is penalised).
    # Every stage's maximum stays below the next stage's minimum (2.8 < 2.85, 3.8 < 4.0, ...).
    s_split: float = 0.0
    carry_h_m: float = 0.050
    carry_h_hi_m: float = 0.090
    place_r_m: float = 0.015
    release_h_m: float = 0.008  # descend potential saturates here: opening at <= 3 mm shoves the cube
    release_touch_penalty: float = -0.5
    release_disp_coef: float = 0.05

    @classmethod
    def from_config(
        cls, config: Optional[Union["RewardWeights", Mapping[str, Any]]] = None
    ) -> "RewardWeights":
        """Build from a ``reward:`` mapping (missing keys -> defaults; unknown keys -> error)."""
        if config is None:
            return cls()
        if isinstance(config, RewardWeights):
            return config
        known = {f.name for f in fields(cls)}
        unknown = [k for k in config if k not in known and k not in _LEGACY_REWARD_KEYS]
        if unknown:
            raise KeyError(f"Unknown reward config keys: {sorted(unknown)}")
        values = {k: float(v) for k, v in config.items() if k in known}
        # Legacy single ``collision_penalty`` -> obstacle penalty (only if not given explicitly).
        if "collision_penalty" in config and "obstacle_collision_penalty" not in config:
            values["obstacle_collision_penalty"] = float(config["collision_penalty"])
        return cls(**values)

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


DEFAULT_REWARD_WEIGHTS = RewardWeights()
DEFAULT_REWARD_CONFIG: dict[str, float] = DEFAULT_REWARD_WEIGHTS.as_dict()


@dataclass
class PotentialInput:
    """Ground-truth judge/geometry state at one 10 Hz step boundary (reward-only)."""

    has_lifted: bool
    resting_inside: bool
    fully_released: bool
    bottom_xy_inside: bool
    both_jaws: bool
    hold_steps: int
    q_grip: float
    d3_eef_cube: float
    dxy_eef_cube: float
    dxy_cube_tgt: float
    h_bottom: float
    margin_mm: float
    psi_ee: float
    psi_cube: float
    # Distance from the in-jaw grasp pocket point to the cube center (reward-only geometry).
    # ``None`` -> falls back to ``d3_eef_cube`` for legacy callers.
    d_pocket: Optional[float] = None


def _split_post_lift_potential(inp: PotentialInput, w: RewardWeights) -> tuple[float, int]:
    """v2.2 post-lift potential (``has_lifted`` is True). Legacy stage indices are kept:
    lift/carry -> 2, descend -> 3, release -> 4, retreat -> 5."""
    h, dxy = float(inp.h_bottom), float(inp.dxy_cube_tgt)
    H, H_hi, R = float(w.carry_h_m), float(w.carry_h_hi_m), float(w.place_r_m)
    h_rel = float(w.release_h_m)
    if inp.resting_inside and inp.fully_released:  # retreat: [6.0, 7.0]
        phi = 6.0 + 0.40 * _clip01(inp.dxy_eef_cube / 0.090) + 0.60 * _clip01(inp.hold_steps / 21.0)
        return float(phi), 5
    if inp.resting_inside:  # release: open the gripper only, [5.0, 5.8]
        return float(5.0 + 0.80 * _clip01((inp.q_grip - 0.05) / 0.20)), 4
    if dxy <= R:  # descend: horizontal + vertical, [4.0, 4.85]
        phi = 4.0 + 0.30 * (1.0 - _clip01(dxy / R)) + 0.55 * (1.0 - _clip01((h - h_rel) / H_hi))
        return float(phi), 3
    if h >= H:  # carry: horizontal distance only, soft band above H_hi, [2.85, 3.8]
        phi = (
            3.0
            + 0.55 * (1.0 - _clip01(dxy / 0.20))
            + 0.25 * float(np.exp(-10.0 * dxy))
            - 0.15 * _clip01((h - H_hi) / 0.080)
        )
        return float(phi), 2
    return float(2.0 + 0.80 * _clip01(h / H)), 2  # lift: [2.0, 2.8]


@dataclass
class RewardStepInput:
    phi_prev: float
    phi_next: float
    is_success: bool
    out_of_workspace: bool
    prev_has_lifted: bool
    has_lifted: bool
    lift_milestone_paid: bool
    both_jaws: bool
    margin_mm: float
    final_yaw: float
    any_robot_obstacle_in_step: bool
    step_min_mon_clr_mm: float
    cube_xy_disp_mm: float
    shield_hard: bool
    shield_vel_scale: float
    action: np.ndarray
    prev_action: np.ndarray
    # Phase 2: separated contact categories (any substep of this 10 Hz step).
    any_robot_floor_in_step: bool = False
    any_monitor_hit_in_step: bool = False
    any_other_obstacle_in_step: bool = False
    # v2.2: the cube was fully released at least once this episode / robot-cube contact this step.
    released_once: bool = False
    robot_cube_contact_in_step: bool = False


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def compute_potential(
    inp: PotentialInput, weights: Optional[RewardWeights] = None
) -> tuple[float, int]:
    """Monotone stage potential Phi(s) in [0, 6]; strict Stage 5 -> 0 ``if/elif`` order.

    Stage 0 is bounded in ``[0, 0.95]`` (strictly below Stage 1's floor of 1.0).
    """
    if inp.has_lifted and weights is not None and weights.s_split > 0.5:
        return _split_post_lift_potential(inp, weights)
    if inp.has_lifted and inp.resting_inside and inp.fully_released:
        phi = (
            5.0
            + 0.40 * _clip01(inp.dxy_eef_cube / 0.090)
            + 0.60 * _clip01(inp.hold_steps / 21.0)
        )
        return float(phi), 5
    elif inp.has_lifted and inp.resting_inside:
        open_term = 0.55 * _clip01((inp.q_grip - 0.05) / 0.20)
        sep_term = (
            0.35 * _clip01((inp.d3_eef_cube - 0.015) / 0.020) if inp.q_grip >= 0.20 else 0.0
        )
        return float(4.0 + open_term + sep_term), 4
    elif inp.has_lifted and inp.bottom_xy_inside:
        phi = (
            3.0
            + 0.70 * float(np.exp(-30.0 * max(0.0, inp.h_bottom - 0.010)))
            + 0.20 * _clip01(inp.margin_mm / 12.5)
        )
        return float(phi), 3
    elif inp.has_lifted:
        phi = (
            2.0
            + 0.65 * float(np.exp(-10.0 * inp.dxy_cube_tgt))
            + 0.25 * 0.5 * (1.0 + float(np.cos(4.0 * inp.psi_cube)))
        )
        return float(phi), 2
    elif inp.both_jaws:
        return float(1.0 + 0.90 * _clip01(inp.h_bottom / 0.030)), 1
    else:
        # Pocket-centered, C^0-continuous approach potential in [0, 0.95].
        # Multi-scale distance term in [0, 0.50]: a linear ramp (zero beyond 220 mm) keeps a constant
        # far-approach gradient (1.14 / m) where the exponential has flattened, plus a sharper
        # exp(-12 d) near the cube. dist (0.50) + yaw (0.20) + grip (<= 0.25) <= 0.95 < 1.0.
        d_pocket = float(inp.d3_eef_cube if inp.d_pocket is None else inp.d_pocket)
        dist_term = 0.25 * (1.0 - _clip01(d_pocket / 0.22)) + 0.25 * float(np.exp(-12.0 * d_pocket))
        open_frac = _clip01((inp.q_grip - 0.15) / 0.30)
        close_frac = _clip01((0.45 - inp.q_grip) / 0.40)
        in_pocket = _clip01((0.028 - d_pocket) / 0.020)  # 0 at >=28 mm, 1 at <=8 mm
        if weights is not None and weights.s0_monotone > 0.5:
            outer, inner = float(weights.s0_pocket_outer_m), float(weights.s0_pocket_inner_m)
            in_pocket = _clip01((outer - d_pocket) / max(outer - inner, 1e-9))
            grip_term = (
                float(weights.s0_open_bonus) * open_frac
                + float(weights.s0_close_bonus) * in_pocket * close_frac
            )
        else:
            grip_term = 0.10 * (1.0 - in_pocket) * open_frac + 0.25 * in_pocket * close_frac
        phi = (
            dist_term
            + 0.20 * 0.5 * (1.0 + float(np.cos(4.0 * (inp.psi_ee - inp.psi_cube))))
            + grip_term
        )
        return float(phi), 0


def compute_step_reward(
    inp: RewardStepInput,
    config: Optional[Union[RewardWeights, Mapping[str, Any]]] = None,
) -> tuple[float, dict[str, float], bool]:
    """Compute step reward, additive ``terms`` dict (``sum(terms) == reward``), and paid flag."""
    w = RewardWeights.from_config(config)

    phi_next_eff = 0.0 if inp.out_of_workspace else float(inp.phi_next)
    r_prog = float(w.prog_scale) * (float(w.prog_gamma) * phi_next_eff - float(inp.phi_prev))

    # Edge-triggered milestones (anti-farming)
    r_milestone = 0.0
    paid = bool(inp.lift_milestone_paid)
    if inp.has_lifted and not paid:
        r_milestone += float(w.lift_milestone)
        paid = True
    if inp.prev_has_lifted and not inp.has_lifted:
        r_milestone += float(w.lift_reset_penalty)

    # Placement quality (success step only)
    r_quality = 0.0
    if inp.is_success:
        r_quality = float(w.quality_margin_coef) * float(
            np.clip(inp.margin_mm, 0.0, float(w.quality_margin_cap_mm))
        ) + float(w.quality_yaw_coef) * float(np.cos(4.0 * inp.final_yaw))

    # Safety / physics: separated contact categories (legacy single flag as fallback)
    any_floor = bool(inp.any_robot_floor_in_step)
    any_monitor = bool(inp.any_monitor_hit_in_step)
    any_other = bool(inp.any_other_obstacle_in_step)
    if any_floor or any_monitor or any_other:
        r_collision = (
            float(w.floor_collision_penalty) * float(any_floor)
            + float(w.monitor_collision_penalty) * float(any_monitor)
            + float(w.obstacle_collision_penalty) * float(any_other)
        )
    elif inp.any_robot_obstacle_in_step:
        r_collision = float(w.obstacle_collision_penalty)
    else:
        r_collision = 0.0

    clr = float(inp.step_min_mon_clr_mm)
    soft_mm = float(w.monitor_soft_mm)
    r_monitor = -float(w.monitor_soft_coef) * (soft_mm - clr) / soft_mm if clr < soft_mm else 0.0
    r_push = 0.0
    if (not inp.has_lifted) and (not inp.both_jaws):
        r_push = -float(w.push_coef) * max(
            0.0, float(inp.cube_xy_disp_mm) - float(w.push_deadzone_mm)
        )
    r_shield = -float(w.shield_hard_penalty) * float(bool(inp.shield_hard)) - float(
        w.shield_vel_coef
    ) * (1.0 - float(inp.shield_vel_scale))
    r_time = float(w.time_penalty)

    # CAPS temporal smoothing + magnitude regularisation
    a = np.asarray(inp.action, dtype=np.float64).reshape(-1)
    a_prev = np.asarray(inp.prev_action, dtype=np.float64).reshape(-1)
    r_smooth_diff = -float(w.smooth_diff_coef) * float(np.sum((a - a_prev) ** 2))
    r_smooth_mag = -float(w.smooth_mag_coef) * float(np.sum(a**2))

    # Terminal
    r_term = 0.0
    if inp.is_success:
        r_term += float(w.success_bonus)
    if inp.out_of_workspace:
        r_term += float(w.out_of_ws_penalty)

    terms: dict[str, float] = {
        "prog": float(r_prog),
        "milestone": float(r_milestone),
        "quality": float(r_quality),
        "collision": float(r_collision),
        "monitor": float(r_monitor),
        "push": float(r_push),
        "shield": float(r_shield),
        "time": float(r_time),
        "smooth_diff": float(r_smooth_diff),
        "smooth_mag": float(r_smooth_mag),
        "terminal": float(r_term),
    }
    if float(w.s_split) > 0.5:
        r_release = 0.0
        if inp.released_once:
            r_release = float(w.release_touch_penalty) * float(bool(inp.robot_cube_contact_in_step))
            r_release -= float(w.release_disp_coef) * max(
                0.0, float(inp.cube_xy_disp_mm) - float(w.push_deadzone_mm)
            )
        terms["release_touch"] = float(r_release)
    total = float(sum(terms.values()))
    return total, terms, paid
