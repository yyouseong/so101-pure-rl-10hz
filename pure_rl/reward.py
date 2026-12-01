"""Potential-based shaped reward for the 10 Hz pure-RL Pick-and-Place MDP (design doc §3.4).

Follows Week 11's ``(reward, terms)`` breakdown contract:
    ``abs(sum(terms.values()) - reward) < 1e-12``
All weights are read from ``config.yaml``'s ``reward`` section (with defaults matching v1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

REWARD_VERSION = "v1.0"
GAMMA = 0.99

DEFAULT_REWARD_CONFIG: dict[str, float] = {
    "gamma": 0.99,
    "prog_scale": 4.0,
    "lift_milestone": 2.0,
    "lift_reset_penalty": -3.0,
    "quality_margin_coef": 0.20,
    "quality_margin_cap_mm": 12.5,
    "quality_yaw_coef": 0.80,
    "collision_penalty": -1.5,
    "monitor_soft_mm": 25.0,
    "monitor_soft_coef": 0.5,
    "push_coef": 0.03,
    "push_deadzone_mm": 0.5,
    "shield_hard_penalty": 0.05,
    "shield_vel_coef": 0.03,
    "time_penalty": -0.015,
    "smooth_diff_coef": 0.06,
    "smooth_mag_coef": 0.01,
    "success_bonus": 15.0,
    "out_of_ws_penalty": -2.0,
}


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


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def compute_potential(inp: PotentialInput) -> tuple[float, int]:
    """Monotone stage potential Phi(s) in [0, 6]; strict Stage 5 -> 0 ``if/elif`` order."""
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
        near_or_open = (inp.q_grip > 0.35) or (inp.d3_eef_cube < 0.030)
        phi = (
            0.55 * float(np.exp(-8.0 * inp.d3_eef_cube))
            + 0.25 * 0.5 * (1.0 + float(np.cos(4.0 * (inp.psi_ee - inp.psi_cube))))
            + 0.15 * float(near_or_open)
        )
        return float(phi), 0


def compute_step_reward(
    inp: RewardStepInput,
    config: Optional[Mapping[str, Any]] = None,
) -> tuple[float, dict[str, float], bool]:
    """Compute step reward, additive ``terms`` dict (``sum(terms) == reward``), and paid flag."""
    cfg = DEFAULT_REWARD_CONFIG if config is None else {**DEFAULT_REWARD_CONFIG, **config}
    gamma = float(cfg["gamma"])

    phi_next_eff = 0.0 if inp.out_of_workspace else float(inp.phi_next)
    r_prog = float(cfg["prog_scale"]) * (gamma * phi_next_eff - float(inp.phi_prev))

    # Edge-triggered milestones (anti-farming)
    r_milestone = 0.0
    paid = bool(inp.lift_milestone_paid)
    if inp.has_lifted and not paid:
        r_milestone += float(cfg["lift_milestone"])
        paid = True
    if inp.prev_has_lifted and not inp.has_lifted:
        r_milestone += float(cfg["lift_reset_penalty"])

    # Placement quality (success step only)
    r_quality = 0.0
    if inp.is_success:
        r_quality = float(cfg["quality_margin_coef"]) * float(
            np.clip(inp.margin_mm, 0.0, float(cfg["quality_margin_cap_mm"]))
        ) + float(cfg["quality_yaw_coef"]) * float(np.cos(4.0 * inp.final_yaw))

    # Safety / physics
    r_collision = float(cfg["collision_penalty"]) if inp.any_robot_obstacle_in_step else 0.0
    clr = float(inp.step_min_mon_clr_mm)
    soft_mm = float(cfg["monitor_soft_mm"])
    r_monitor = (
        -float(cfg["monitor_soft_coef"]) * (soft_mm - clr) / soft_mm if clr < soft_mm else 0.0
    )
    r_push = 0.0
    if (not inp.has_lifted) and (not inp.both_jaws):
        r_push = -float(cfg["push_coef"]) * max(
            0.0, float(inp.cube_xy_disp_mm) - float(cfg["push_deadzone_mm"])
        )
    r_shield = -float(cfg["shield_hard_penalty"]) * float(bool(inp.shield_hard)) - float(
        cfg["shield_vel_coef"]
    ) * (1.0 - float(inp.shield_vel_scale))
    r_time = float(cfg["time_penalty"])

    # CAPS temporal smoothing + magnitude regularisation
    a = np.asarray(inp.action, dtype=np.float64).reshape(-1)
    a_prev = np.asarray(inp.prev_action, dtype=np.float64).reshape(-1)
    r_smooth_diff = -float(cfg["smooth_diff_coef"]) * float(np.sum((a - a_prev) ** 2))
    r_smooth_mag = -float(cfg["smooth_mag_coef"]) * float(np.sum(a**2))

    # Terminal
    r_term = 0.0
    if inp.is_success:
        r_term += float(cfg["success_bonus"])
    if inp.out_of_workspace:
        r_term += float(cfg["out_of_ws_penalty"])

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
    total = float(sum(terms.values()))
    return total, terms, paid
