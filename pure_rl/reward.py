"""Potential-based shaped reward for the 10 Hz pure-RL Pick-and-Place MDP (reward v2.2).

Follows Week 11's ``(reward, terms)`` breakdown contract:
    ``abs(sum(terms.values()) - reward) < 1e-12``
All weights come from ``config.yaml``'s ``reward`` section (defaults = ``RewardWeights``).

Progress term: ``prog_scale * (Phi' - Phi)`` (``prog_gamma = 1``) telescopes exactly, so the
episode's progress reward depends only on the first and last potential (no farming by moving
back and forth between stages). SAC's own Bellman discount is ``training.gamma``.

Stage potential Phi(s) in [0, 7]; every stage's maximum stays below the next stage's minimum:

    0 approach  [0, 0.90]   not grasped: pocket distance, yaw alignment, open far / close near
    1 grasp     [1, 1.90]   both jaws on the cube: cube bottom height (to 30 mm) + grasp depth
    2 lift      [2, 2.80]   lifted, bottom < carry_h: height (to carry_h = 50 mm) + grasp depth
    3 carry     [2.85, 3.8] bottom >= carry_h: horizontal distance to the target only + grasp depth
                            (soft penalty above carry_h_hi = 90 mm)
    4 descend   [4, 4.85]   within place_r = 15 mm of the target: horizontal + height + grasp depth
                            (saturates at release_h = 8 mm: opening at <= 3 mm shoves the cube)
    5 release   [5, 5.80]   cube resting inside the target: opening the gripper only
    6 retreat   [6, 7.00]   fully released: moving away + hold steps (21)

Grasp depth (stages 1-4): the cube center should sit at the in-jaw pocket point. A fingertip grasp
(cube 10-13 mm off the pocket) shoves the cube ~15 mm out of the target when the jaws open; a deep
grasp shifts it ~7 mm. ``depth = 1`` at d_pocket <= 4 mm and 0 at >= 14 mm, weighted 0.15.

After the first full release, touching or shoving the cube is penalised (``release_touch``).
The returned stage index keeps the judge/logging meaning used by env and evaluation:
lift/carry -> 2, descend -> 3, release -> 4, retreat -> 5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Optional, Union

import numpy as np

REWARD_VERSION = "v2.2"

# Keys that may still appear in older ``reward:`` config sections; accepted and mapped/ignored.
_LEGACY_REWARD_KEYS = ("gamma", "collision_penalty", "s0_monotone", "s_split")


@dataclass(frozen=True)
class RewardWeights:
    """All reward weights (mirrored in ``config.yaml``'s ``reward`` section)."""

    prog_gamma: float = 1.0
    prog_scale: float = 4.0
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
    smooth_diff_coef: float = 0.005
    smooth_mag_coef: float = 0.001
    success_bonus: float = 20.0
    out_of_ws_penalty: float = -3.0
    # Stage 0 grip term: constant open bonus + close bonus ramping in from pocket_outer to
    # pocket_inner, so Phi strictly decreases with d_pocket for every fixed grip.
    s0_open_bonus: float = 0.05
    s0_close_bonus: float = 0.20
    s0_pocket_outer_m: float = 0.040
    s0_pocket_inner_m: float = 0.008
    # Post-lift stages.
    carry_h_m: float = 0.050
    carry_h_hi_m: float = 0.090
    place_r_m: float = 0.015
    release_h_m: float = 0.008
    release_touch_penalty: float = -0.5
    release_disp_coef: float = 0.05
    # Grasp depth bonus in the grasp/lift/carry/descend stages.
    grasp_depth_coef: float = 0.15
    grasp_depth_full_m: float = 0.004
    grasp_depth_zero_m: float = 0.014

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


@dataclass
class PotentialInput:
    """Ground-truth judge/geometry state at one 10 Hz step boundary (reward-only)."""

    has_lifted: bool
    resting_inside: bool
    fully_released: bool
    both_jaws: bool
    hold_steps: int
    q_grip: float
    d3_eef_cube: float
    dxy_eef_cube: float
    dxy_cube_tgt: float
    h_bottom: float
    psi_ee: float
    psi_cube: float
    # Distance from the in-jaw grasp pocket point to the cube center; ``None`` -> ``d3_eef_cube``.
    d_pocket: Optional[float] = None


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
    # Separated contact categories (any substep of this 10 Hz step).
    any_robot_floor_in_step: bool = False
    any_monitor_hit_in_step: bool = False
    any_other_obstacle_in_step: bool = False
    # The cube was fully released at least once before this step / robot-cube contact this step.
    released_once: bool = False
    robot_cube_contact_in_step: bool = False


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def compute_potential(
    inp: PotentialInput, weights: Optional[RewardWeights] = None
) -> tuple[float, int]:
    """Stage potential Phi(s) in [0, 7] and the judge stage index (see the module docstring)."""
    w = RewardWeights() if weights is None else weights
    h = float(inp.h_bottom)
    d = float(inp.d3_eef_cube if inp.d_pocket is None else inp.d_pocket)
    depth = w.grasp_depth_coef * (
        1.0 - _clip01((d - w.grasp_depth_full_m) / (w.grasp_depth_zero_m - w.grasp_depth_full_m))
    )
    if inp.has_lifted:
        dxy = float(inp.dxy_cube_tgt)
        if inp.resting_inside and inp.fully_released:  # 6 retreat
            phi = 6.0 + 0.40 * _clip01(inp.dxy_eef_cube / 0.090) + 0.60 * _clip01(inp.hold_steps / 21.0)
            return float(phi), 5
        if inp.resting_inside:  # 5 release: open the gripper only
            return float(5.0 + 0.80 * _clip01((inp.q_grip - 0.05) / 0.20)), 4
        if dxy <= w.place_r_m:  # 4 descend: horizontal + height, saturating at the release height
            phi = (
                4.0
                + 0.25 * (1.0 - _clip01(dxy / w.place_r_m))
                + 0.45 * (1.0 - _clip01((h - w.release_h_m) / w.carry_h_hi_m))
                + depth
            )
            return float(phi), 3
        if h >= w.carry_h_m:  # 3 carry: horizontal distance only, soft band above carry_h_hi
            phi = (
                3.0
                + 0.45 * (1.0 - _clip01(dxy / 0.20))
                + 0.20 * float(np.exp(-10.0 * dxy))
                + depth
                - 0.15 * _clip01((h - w.carry_h_hi_m) / 0.080)
            )
            return float(phi), 2
        return float(2.0 + 0.65 * _clip01(h / w.carry_h_m) + depth), 2  # 2 lift
    if inp.both_jaws:  # 1 grasp
        return float(1.0 + 0.75 * _clip01(h / 0.030) + depth), 1
    # 0 approach: multi-scale pocket distance (<= 0.50) + yaw (<= 0.20) + grip (<= 0.20).
    dist_term = 0.25 * (1.0 - _clip01(d / 0.22)) + 0.25 * float(np.exp(-12.0 * d))
    yaw_term = 0.20 * 0.5 * (1.0 + float(np.cos(4.0 * (inp.psi_ee - inp.psi_cube))))
    open_frac = _clip01((inp.q_grip - 0.15) / 0.30)
    close_frac = _clip01((0.45 - inp.q_grip) / 0.40)
    in_pocket = _clip01((w.s0_pocket_outer_m - d) / (w.s0_pocket_outer_m - w.s0_pocket_inner_m))
    grip_term = w.s0_open_bonus * open_frac + w.s0_close_bonus * in_pocket * close_frac
    return float(dist_term + yaw_term + grip_term), 0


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
    excess_disp = max(0.0, float(inp.cube_xy_disp_mm) - float(w.push_deadzone_mm))
    r_push = -float(w.push_coef) * excess_disp if (not inp.has_lifted and not inp.both_jaws) else 0.0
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

    # After the first full release: no touching / shoving the cube.
    r_release = 0.0
    if inp.released_once:
        r_release = float(w.release_touch_penalty) * float(bool(inp.robot_cube_contact_in_step))
        r_release -= float(w.release_disp_coef) * excess_disp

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
        "release_touch": float(r_release),
    }
    total = float(sum(terms.values()))
    return total, terms, paid
