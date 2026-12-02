"""Unit tests for the Week-11-aligned 10 Hz 6-DOF Pick-and-Place pure-RL package."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC
from stable_baselines3.common.logger import Logger

import pure_rl.evaluate as evaluate_mod
from pure_rl import gates as G
from pure_rl.curriculum import N_LEVELS, PHASE_B_LEVEL, PHASE_C_LEVEL, GatedCurriculum, entropy_floor
from pure_rl.env import (
    DRConfig,
    PRE_GRASP_BAND_CUTS,
    PRE_GRASP_BRIDGE_ALPHA_RANGE,
    PRE_GRASP_BRIDGE_BANDS,
    PRE_GRASP_FAR_MID_ALPHA_RANGE,
    PRE_GRASP_NEAR_MID_ALPHA_RANGE,
    PRE_GRASP_NEAR_MID_ORI_SCALE,
    PureRLPickPlace10HzEnv,
    READY_UNLATCH_X_MAX,
    READY_UNLATCH_Z_MIN,
    RESET_STAGES,
    UNLATCH_DXY_M,
    compute_curriculum_schedule,
    load_config,
)
from pure_rl.evaluate import DEV_SEEDS, evaluate_policy_on_seeds, load_policy_cpu
from pure_rl.observation import OBSERVATION_SIZE, PRIVILEGED_OBS_SIZE, TEACHER_ENV_VERSION
from pure_rl.reward import (
    PotentialInput,
    RewardStepInput,
    RewardWeights,
    compute_potential,
    compute_step_reward,
)
from pure_rl.train import (
    ActorAnchorCallback,
    ActorFreezeCallback,
    apply_resume_overrides,
    resolve_gradient_steps,
)

ENV_VERSION = "pure_rl_6dof_10hz_obs66_v1"
POLISH_CONFIG_PATH = Path(__file__).resolve().parents[1] / "pure_rl" / "config_polish.yaml"
TERM_KEYS = [
    "prog",
    "milestone",
    "quality",
    "collision",
    "monitor",
    "push",
    "shield",
    "time",
    "smooth_diff",
    "smooth_mag",
    "terminal",
]


def test_check_env_and_1d_obs_space() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        check_env(env, skip_render_check=True)
        assert env.observation_space.shape == (OBSERVATION_SIZE,)
        assert env.observation_space.dtype == np.float32
        assert env.action_space.shape == (6,)
        obs, info = env.reset(seed=100)
        assert obs.shape == (66,) and obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert info["reset_stage"] == "ready"
        # Replicate padding at t=0: hist(t-1) == hist(t-2)
        assert np.allclose(obs[40:53], obs[53:66], atol=1e-7)
    finally:
        env.close()


def test_official_seeds_sealed() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        for s in range(10):
            with pytest.raises(ValueError):
                env.reset(seed=s)
    finally:
        env.close()


def test_zero_action_invariant_and_zero_success() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        obs, _ = env.reset(seed=105)
        q0 = env.cmd_state.q_cmd.copy()
        for _ in range(30):
            obs, rew, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
            assert float(np.max(np.abs(env.cmd_state.q_cmd - q0))) < 1e-9
            assert abs(sum(info["reward_terms"].values()) - rew) < 1e-12
            assert not info["is_success"]
            assert not term and not trunc
    finally:
        env.close()


def test_shield_resync_and_monitor_clearance() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        env.reset(seed=102)
        rng = np.random.default_rng(7)
        for _ in range(25):
            a = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            _, rew, term, trunc, info = env.step(a)
            fk_tcp = env.shield.fk_tcp(env.cmd_state.q_cmd)
            assert np.allclose(env.cmd_state.tcp_cmd, fk_tcp, atol=1e-6)
            assert abs(sum(info["reward_terms"].values()) - rew) < 1e-12
            if term or trunc:
                break
    finally:
        env.close()


def test_reward_potential_monotonicity_and_sum_invariant() -> None:
    base = dict(
        has_lifted=False,
        resting_inside=False,
        fully_released=False,
        bottom_xy_inside=False,
        both_jaws=False,
        hold_steps=0,
        q_grip=0.50,
        d3_eef_cube=0.02,
        dxy_eef_cube=0.02,
        dxy_cube_tgt=0.05,
        h_bottom=0.0,
        margin_mm=5.0,
        psi_ee=0.0,
        psi_cube=0.0,
    )
    p0, s0 = compute_potential(PotentialInput(**base))
    p1, s1 = compute_potential(PotentialInput(**{**base, "both_jaws": True, "h_bottom": 0.01}))
    p2, s2 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "h_bottom": 0.04}))
    p3, s3 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "bottom_xy_inside": True, "h_bottom": 0.02}))
    p4, s4 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "resting_inside": True, "q_grip": 0.15}))
    p5, s5 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "resting_inside": True, "fully_released": True, "dxy_eef_cube": 0.09, "hold_steps": 21}))
    assert [s0, s1, s2, s3, s4, s5] == [0, 1, 2, 3, 4, 5]
    assert p0 < p1 < p2 < p3 < p4 < p5 <= 6.0 + 1e-9

    rew, terms, paid = compute_step_reward(
        RewardStepInput(
            phi_prev=p2,
            phi_next=p3,
            is_success=False,
            out_of_workspace=False,
            prev_has_lifted=True,
            has_lifted=True,
            lift_milestone_paid=True,
            both_jaws=True,
            margin_mm=5.0,
            final_yaw=0.0,
            any_robot_obstacle_in_step=False,
            step_min_mon_clr_mm=40.0,
            cube_xy_disp_mm=0.0,
            shield_hard=False,
            shield_vel_scale=1.0,
            action=np.zeros(6),
            prev_action=np.zeros(6),
        )
    )
    assert paid is True
    assert abs(sum(terms.values()) - rew) < 1e-12


def test_mixed_stage_resets_and_anti_free_milestone() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=False, curriculum_enabled=True, seed_offset=25000)
    try:
        for stage in RESET_STAGES:
            hits = 0
            for k in range(8):
                obs, info = env.reset(seed=200 + k, options={"reset_stage": stage})
                assert obs.shape == (66,) and np.all(np.isfinite(obs))
                if info["reset_stage"] == stage:
                    hits += 1
                    # Take a ZeroAction step: must NOT pay free +2.0 lift milestone
                    _, rew, _, _, step_info = env.step(np.zeros(6, dtype=np.float32))
                    assert step_info["reward_terms"]["milestone"] <= 0.0
                    assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
            assert hits >= 5, f"Stage {stage} succeeded only {hits}/8 resets"
    finally:
        env.close()


def test_curriculum_schedule_progression() -> None:
    cfg = {
        "phase_a_end": 0.25,
        "phase_b_end": 0.60,
        "phase_a_probs": {
            "ready": 0.30,
            "pre_grasp": 0.20,
            "grasped_lifted": 0.20,
            "above_target": 0.15,
            "soft_drop_release": 0.15,
        },
    }
    ph_a, pr_a, dr_a, sc_a = compute_curriculum_schedule(0.10, cfg)
    assert ph_a == "PhaseA" and abs(pr_a["ready"] - 0.30) < 1e-9 and not dr_a.enabled and sc_a == 0.0

    ph_b, pr_b, dr_b, sc_b = compute_curriculum_schedule(0.425, cfg)
    assert ph_b == "PhaseB" and 0.60 < pr_b["ready"] < 0.70 and dr_b.enabled and abs(sc_b - 0.5) < 1e-6

    ph_c, pr_c, dr_c, sc_c = compute_curriculum_schedule(0.80, cfg)
    assert ph_c == "PhaseC" and abs(pr_c["ready"] - 1.0) < 1e-9 and dr_c.enabled and dr_c.empty_grip_prob > 0.0 and sc_c == 1.0


def test_standard_sb3_sac_save_and_cpu_load(tmp_path: Path) -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        assert env.environment_version == ENV_VERSION
        training = load_config()["training"]
        assert training["network_architecture"] == [256, 256] and int(training["n_critics"]) == 3
        assert training["ent_coef"] == "auto_0.2" and float(training["target_entropy"]) == -3.0
        # Phase 2B: 48 envs, 24 gradient steps (UTD 0.5) at batch 1024, 15 [VAL] workers.
        assert int(training["n_envs"]) == 48 and int(training["gradient_steps"]) == 24
        assert int(training["batch_size"]) == 1024 and float(training["learning_rate"]) == 0.0003
        assert int(training["eval_workers"]) == 15
        assert int(load_config()["evaluation"]["eval_workers"]) == 30
        assert float(training["gamma"]) == 0.99

        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [256, 256], "n_critics": 3},
            ent_coef="auto_0.2",
            target_entropy=-3.0,
            device="cpu",
            seed=42,
            verbose=0,
        )
        model.environment_version = env.environment_version
        save_path = tmp_path / "policy_test"
        model.save(str(save_path))
        zip_path = tmp_path / "policy_test.zip"
        assert zip_path.is_file()

        # Plain standard load: no custom_objects, CPU device.
        loaded = SAC.load(str(zip_path), env=env, device="cpu", custom_objects=None)
        assert type(loaded) is SAC
        assert loaded.environment_version == ENV_VERSION
        assert loaded.observation_space.shape == (OBSERVATION_SIZE,)
        assert loaded.action_space.shape == (6,)
        assert loaded.policy.critic.n_critics == 3
        assert float(loaded.target_entropy) == -3.0
        assert abs(float(torch.exp(loaded.log_ent_coef.detach()).item()) - 0.2) < 1e-6
        loaded_v = load_policy_cpu(zip_path, env)  # version-checked deploy loader

        obs, _ = env.reset(seed=110)
        for _ in range(5):
            assert obs.shape == (66,) and obs.dtype == np.float32
            a1, _ = model.predict(obs, deterministic=True)
            a2, _ = loaded.predict(obs, deterministic=True)
            a3, _ = loaded_v.predict(obs, deterministic=True)
            assert a1.shape == (6,) and np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
            obs, _, term, trunc, _ = env.step(a1)
            if term or trunc:
                break
    finally:
        env.close()


# =============================================================================
# Phase 2: reward ordering / anti-farming / Stage 0 continuity / collision split
# =============================================================================
_W = RewardWeights()


def _phi(**overrides: Any) -> float:
    return _pot(**overrides)[0]


def _pot(**overrides: Any) -> tuple[float, int]:
    base: dict[str, Any] = dict(
        has_lifted=False,
        resting_inside=False,
        fully_released=False,
        bottom_xy_inside=False,
        both_jaws=False,
        hold_steps=0,
        q_grip=0.50,
        d3_eef_cube=0.15,
        dxy_eef_cube=0.15,
        dxy_cube_tgt=0.09,
        h_bottom=0.0,
        margin_mm=-20.0,
        psi_ee=0.3,
        psi_cube=0.0,
    )
    base.update(overrides)
    return compute_potential(PotentialInput(**base))


def _rsi(
    phi_prev: float,
    phi_next: float,
    *,
    prev_lifted: bool = False,
    lifted: bool = False,
    paid: bool = False,
    jaws: bool = False,
    success: bool = False,
    oow: bool = False,
    margin: float = 0.0,
    legacy_obstacle: bool = False,
    floor: bool = False,
    monitor: bool = False,
    other: bool = False,
) -> RewardStepInput:
    return RewardStepInput(
        phi_prev=phi_prev,
        phi_next=phi_next,
        is_success=success,
        out_of_workspace=oow,
        prev_has_lifted=prev_lifted,
        has_lifted=lifted,
        lift_milestone_paid=paid,
        both_jaws=jaws,
        margin_mm=margin,
        final_yaw=0.0,
        any_robot_obstacle_in_step=legacy_obstacle,
        step_min_mon_clr_mm=999.0,
        cube_xy_disp_mm=0.0,
        shield_hard=False,
        shield_vel_scale=1.0,
        action=np.zeros(6),
        prev_action=np.zeros(6),
        any_robot_floor_in_step=floor,
        any_monitor_hit_in_step=monitor,
        any_other_obstacle_in_step=other,
    )


def _episode_return(
    states: list[dict[str, Any]],
    phi0: float,
    horizon: int,
    gamma: float = 1.0,
    weights: RewardWeights = _W,
) -> float:
    """Roll per-step judge states through the reward (the last state is held until ``horizon``)."""
    total, phi_prev, prev_lifted, paid = 0.0, phi0, False, False
    for t in range(horizon):
        s = states[min(t, len(states) - 1)]
        rew, terms, paid = compute_step_reward(
            _rsi(
                phi_prev,
                s["phi"],
                prev_lifted=prev_lifted,
                lifted=bool(s.get("lifted", False)),
                paid=paid,
                jaws=bool(s.get("jaws", False)),
                success=bool(s.get("success", False)),
                oow=bool(s.get("oow", False)),
                margin=float(s.get("margin", 0.0)),
            ),
            weights,
        )
        assert list(terms) == TERM_KEYS and abs(sum(terms.values()) - rew) < 1e-12
        total += gamma**t * rew
        if s.get("success") or s.get("oow"):
            break
        phi_prev, prev_lifted = s["phi"], bool(s.get("lifted", False))
    return total


def test_reward_return_ordering_invariant() -> None:
    # Config <-> dataclass defaults stay in sync; SAC's Bellman gamma is separate from prog_gamma.
    cfg = load_config()
    assert RewardWeights.from_config(cfg["reward"]) == _W
    assert _W.prog_gamma == 1.0 and float(cfg["training"]["gamma"]) == 0.99
    assert RewardWeights.from_config({"gamma": 0.99, "collision_penalty": -2.0}).obstacle_collision_penalty == -2.0
    with pytest.raises(KeyError):
        RewardWeights.from_config({"not_a_weight": 1.0})
    # Phase 2C exploration balance (config + dataclass defaults).
    assert (_W.prog_scale, _W.smooth_diff_coef, _W.smooth_mag_coef) == (4.0, 0.005, 0.001)
    assert float(cfg["reward"]["prog_scale"]) == 4.0 and float(cfg["reward"]["prog_gamma"]) == 1.0
    assert float(cfg["reward"]["smooth_diff_coef"]) == 0.005 and float(cfg["reward"]["smooth_mag_coef"]) == 0.001
    assert (_W.lift_milestone, _W.success_bonus, _W.time_penalty, _W.out_of_ws_penalty) == (3.0, 20.0, -0.02, -3.0)
    rsi = _rsi(0.5, 0.75)
    rsi.action = np.ones(6)
    rew_s, terms_s, _ = compute_step_reward(rsi, _W)
    assert list(terms_s) == TERM_KEYS and abs(sum(terms_s.values()) - rew_s) < 1e-12
    assert terms_s["prog"] == pytest.approx(4.0 * 0.25)
    assert terms_s["smooth_diff"] == pytest.approx(-0.005 * 6.0)
    assert terms_s["smooth_mag"] == pytest.approx(-0.001 * 6.0)

    phi_ready = _phi()
    phi_approach = _phi(d3_eef_cube=0.03, psi_ee=0.0)
    phi_grasp = _phi(both_jaws=True, h_bottom=0.005, d3_eef_cube=0.015, q_grip=0.10, psi_ee=0.0)
    phi_lift = _phi(has_lifted=True, both_jaws=True, h_bottom=0.04, psi_ee=0.0, psi_cube=0.1)
    phi_place = _phi(has_lifted=True, bottom_xy_inside=True, h_bottom=0.005, margin_mm=8.0, dxy_cube_tgt=0.0)
    phi_rest = _phi(
        has_lifted=True, resting_inside=True, bottom_xy_inside=True, q_grip=0.30, d3_eef_cube=0.04, margin_mm=8.0
    )

    def phi_hold(k: int) -> float:
        return _phi(
            has_lifted=True,
            resting_inside=True,
            fully_released=True,
            bottom_xy_inside=True,
            q_grip=0.40,
            dxy_eef_cube=0.09,
            hold_steps=k,
            margin_mm=8.0,
        )

    assert phi_ready < phi_approach < 1.0 <= phi_grasp < 2.0 <= phi_lift < 3.0 <= phi_place < 4.0 <= phi_rest < 5.0
    A = {"phi": phi_approach}
    G = {"phi": phi_grasp, "jaws": True}
    L = {"phi": phi_lift, "lifted": True, "jaws": True}
    P = {"phi": phi_place, "lifted": True, "jaws": True}
    R = {"phi": phi_rest, "lifted": True}
    H = [{"phi": phi_hold(k), "lifted": True, "success": k == 21, "margin": 8.0} for k in range(1, 22)]
    episodes = {
        "success": [A] * 10 + [G] * 5 + [L] * 15 + [P] * 10 + [R] * 5 + H,
        "lifted_fail": [A] * 10 + [G] * 5 + [L],  # carries the cube until the horizon
        "grasp_no_lift": [A] * 10 + [G],
        "approach": [A],
        "idle": [{"phi": phi_ready}],
        "out_of_ws": [A] * 10 + [{"phi": phi_ready, "oow": True}],
    }
    # Undiscounted over the training ``ready`` horizon (150) and gamma=0.99 over the eval horizon (300).
    for horizon, gamma in ((150, 1.0), (300, 0.99)):
        r = {k: _episode_return(v, phi_ready, horizon, gamma) for k, v in episodes.items()}
        assert r["success"] > 2.0 * r["lifted_fail"] and r["success"] - r["lifted_fail"] > 10.0, r
        assert r["lifted_fail"] > r["grasp_no_lift"] > r["approach"] > r["idle"] > r["out_of_ws"], r

    # Anti-lift-farming: drop -> re-grasp -> re-lift is net negative (milestone pays only once).
    phi_drop = _phi(d3_eef_cube=0.02, d_pocket=0.012, q_grip=0.10, psi_ee=0.0)
    cycle = [
        (phi_lift, phi_drop, True, False, False),
        (phi_drop, phi_grasp, False, False, True),
        (phi_grasp, phi_lift, False, True, True),
    ]
    cycle_sum, milestone_sum, paid = 0.0, 0.0, True
    for p_prev, p_next, prev_l, l, jaws in cycle:
        rew, terms, paid = compute_step_reward(
            _rsi(p_prev, p_next, prev_lifted=prev_l, lifted=l, paid=paid, jaws=jaws), _W
        )
        cycle_sum += rew
        milestone_sum += terms["milestone"]
    assert milestone_sum == pytest.approx(_W.lift_reset_penalty)
    hold_sum = 3 * compute_step_reward(_rsi(phi_lift, phi_lift, prev_lifted=True, lifted=True, paid=True, jaws=True), _W)[0]
    assert cycle_sum < 0.0 and cycle_sum < hold_sum

    # Stage 0: C^0-continuous in d_pocket and q_grip, bounded in [0, 0.95] < 1.0 <= Stage 1.
    # Grid spans the far linear-ramp cut-off at d_pocket = 0.22 m (step 0.5 mm).
    ds = np.linspace(0.0, 0.30, 601)
    qs = np.linspace(0.0, 0.65, 131)
    grid = np.array(
        [[_phi(d_pocket=float(d), d3_eef_cube=0.05, q_grip=float(q), psi_ee=0.0) for q in qs] for d in ds]
    )
    assert grid.min() >= 0.0 and grid.max() <= 0.95 + 1e-12 and grid.max() < 1.0
    assert grid.max() == pytest.approx(0.95)  # attained at d = 0 with closed jaws (upper bound is tight)
    assert float(np.max(np.abs(np.diff(grid, axis=0)))) < 0.015  # Lipschitz in d_pocket (<= 30 / m)
    assert float(np.max(np.abs(np.diff(grid, axis=1)))) < 0.006  # Lipschitz in q_grip (<= 0.96 / rad)

    # Multi-scale far-approach distance term: exact formula, in [0, 0.50], strictly decreasing.
    def dist_term(d: float) -> float:
        return 0.25 * (1.0 - min(1.0, max(0.0, d / 0.22))) + 0.25 * float(np.exp(-12.0 * d))

    assert dist_term(0.0) == pytest.approx(0.50) and 0.0 < dist_term(1.0) < 1e-5
    far_ds = np.linspace(0.028, 0.30, 545)  # in_pocket == 0: grip term == 0.10 at q_grip = 0.50
    far = np.array([_phi(d_pocket=float(d), q_grip=0.50, psi_ee=0.0) for d in far_ds])
    np.testing.assert_allclose(far, [dist_term(float(d)) + 0.20 + 0.10 for d in far_ds], rtol=0.0, atol=1e-12)
    assert np.all(np.diff(far) < 0.0)  # strictly decreasing in d_pocket over the whole far range
    # Stronger far gradient than the former 0.50 * exp(-10 d) between 100 mm and 200 mm.
    old_drop = 0.50 * (np.exp(-1.0) - np.exp(-2.0))
    new_drop = _phi(d_pocket=0.10, psi_ee=0.0) - _phi(d_pocket=0.20, psi_ee=0.0)
    assert new_drop == pytest.approx(dist_term(0.10) - dist_term(0.20)) and new_drop > 1.25 * old_drop
    eps = 1e-9
    for d0 in (0.008, 0.028, 0.22):
        for q in (0.05, 0.30, 0.50):
            assert abs(_phi(d_pocket=d0 - eps, q_grip=q) - _phi(d_pocket=d0 + eps, q_grip=q)) < 1e-6
    for q0 in (0.05, 0.15, 0.45):
        for d in (0.005, 0.018, 0.05):
            assert abs(_phi(d_pocket=d, q_grip=q0 - eps) - _phi(d_pocket=d, q_grip=q0 + eps)) < 1e-6
    stage1_min, s1 = _pot(both_jaws=True, h_bottom=0.0, d3_eef_cube=0.0, q_grip=0.0)
    assert s1 == 1 and grid.max() < stage1_min == 1.0
    assert _phi(d3_eef_cube=0.02) == _phi(d3_eef_cube=0.02, d_pocket=0.02)  # legacy fallback

    # Collision split: floor (-0.20) vs monitor (-1.5) vs other obstacle (-1.5) + legacy fallback.
    assert (_W.floor_collision_penalty, _W.monitor_collision_penalty, _W.obstacle_collision_penalty) == (
        -0.20,
        -1.5,
        -1.5,
    )
    cases = [
        ({}, 0.0),
        ({"floor": True}, -0.20),
        ({"monitor": True}, -1.5),
        ({"other": True}, -1.5),
        ({"floor": True, "legacy_obstacle": True}, -0.20),
        ({"monitor": True, "legacy_obstacle": True}, -1.5),
        ({"floor": True, "other": True, "legacy_obstacle": True}, -1.70),
        ({"floor": True, "monitor": True, "other": True}, -3.20),
        ({"legacy_obstacle": True}, -1.5),  # legacy callers: obstacle_collision_penalty
    ]
    for flags, expected in cases:
        for cfg_arg in (None, _W, cfg["reward"]):
            rew, terms, _ = compute_step_reward(_rsi(0.5, 0.5, **flags), cfg_arg)
            assert list(terms) == TERM_KEYS
            assert terms["collision"] == pytest.approx(expected, abs=1e-12), flags
            assert abs(sum(terms.values()) - rew) < 1e-12


# =============================================================================
# Phase 2: training-only per-stage horizons (eval always 300 steps / 30.0 s)
# =============================================================================
def test_stage_dependent_train_vs_eval_horizons() -> None:
    expected = {
        "ready": 150,
        "pre_grasp": 90,
        "grasp_pocket": 90,
        "grasp_closed": 90,
        "grasped_lifted": 90,
        "above_target": 70,
        "soft_drop_release": 50,
    }
    assert set(expected) == set(RESET_STAGES)
    train = PureRLPickPlace10HzEnv(
        eval_mode=False, curriculum_enabled=True, seed_offset=26000, dr_config=DRConfig.clean()
    )
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        assert train.max_steps == ev.max_steps == 300
        for st in RESET_STAGES:
            assert train.compute_episode_max_steps(st) == expected[st]
            assert ev.compute_episode_max_steps(st) == 300

        # Train vs eval: identical 66D observations (t_norm / 30.0 s) and truncation at the stage horizon.
        obs_t, info_t = train.reset(seed=101, options={"reset_stage": "ready"})
        obs_e, info_e = ev.reset(seed=101, options={"reset_stage": "ready"})
        assert info_t["reset_stage"] == info_e["reset_stage"] == "ready"
        assert train._episode_max_steps == info_t["episode_max_steps"] == 150
        assert ev._episode_max_steps == info_e["episode_max_steps"] == 300
        np.testing.assert_allclose(obs_t, obs_e, rtol=0.0, atol=1e-6)
        zero = np.zeros(6, dtype=np.float32)
        for t in range(1, 151):
            obs_t, rew_t, term_t, trunc_t, step_info = train.step(zero)
            obs_e, _, term_e, trunc_e, _ = ev.step(zero)
            np.testing.assert_allclose(obs_t, obs_e, rtol=0.0, atol=1e-6)
            assert abs(float(obs_t[39]) - (2.0 * (0.1 * t / 30.0) - 1.0)) < 1e-5  # t_norm by 30.0 s
            assert list(step_info["reward_terms"]) == TERM_KEYS
            assert abs(sum(step_info["reward_terms"].values()) - rew_t) < 1e-12
            assert "any_other_obstacle" in step_info
            assert not term_t and not term_e and not trunc_e
            assert trunc_t is (t == 150)
        assert abs(float(obs_t[39])) < 1e-5  # 15.0 s of 30.0 s -> t_norm == 0

        # Every reset stage: train horizon follows the ACTUAL stage (after any fallback); eval is 300.
        for k, st in enumerate(RESET_STAGES):
            _, info = train.reset(seed=210 + k, options={"reset_stage": st})
            assert train._episode_max_steps == expected[info["reset_stage"]]
            _, info = ev.reset(seed=210 + k, options={"reset_stage": st})
            assert ev._episode_max_steps == info["episode_max_steps"] == 300

        # Phase C (by phase name) -> ready expands to 180 (other stages unchanged).
        train.set_curriculum_override("phase_c", {"ready": 1.0}, None, 1.0)
        assert train.compute_episode_max_steps("ready") == 180
        assert train.compute_episode_max_steps("pre_grasp") == 90
        _, info = train.reset(seed=230, options={"reset_stage": "ready"})
        assert train._episode_max_steps == info["episode_max_steps"] == 180
        # Back to phase_a: 150; empty_grip_prob > 0 alone also expands ready to 180.
        train.set_curriculum_override("phase_a", {"ready": 1.0}, None, 0.0)
        assert train.compute_episode_max_steps("ready") == 150
        train.set_dr_config(DRConfig.phase_c_ext())
        assert train.compute_episode_max_steps("ready") == 180
        _, info = train.reset(seed=231, options={"reset_stage": "ready"})
        assert train._episode_max_steps == 180
        # Eval with Phase C DR: still the full 300-step / 30.0 s horizon.
        ev.set_dr_config(DRConfig.phase_c_ext())
        _, info = ev.reset(seed=232)
        assert ev._episode_max_steps == info["episode_max_steps"] == 300
    finally:
        train.close()
        ev.close()


# =============================================================================
# Phase 2C: training-only bridge resets (grasp_pocket / grasp_closed)
# =============================================================================
def test_bridge_resets_grasp_pocket_and_closed() -> None:
    assert RESET_STAGES == (
        "ready",
        "pre_grasp",
        "grasp_pocket",
        "grasp_closed",
        "grasped_lifted",
        "above_target",
        "soft_drop_release",
    )
    seeds = [int(s) for s in DEV_SEEDS[:8]]
    assert all(100 <= s < 130 for s in seeds)  # DEV seeds only (Seed 0..9 stays sealed)
    train = PureRLPickPlace10HzEnv(
        eval_mode=False, curriculum_enabled=True, seed_offset=28000, dr_config=DRConfig.clean()
    )
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        for stage in ("grasp_pocket", "grasp_closed"):
            assert train.compute_episode_max_steps(stage) == 90
            assert ev.compute_episode_max_steps(stage) == 300
            hits = 0
            for seed in seeds:
                obs, info = train.reset(seed=seed, options={"reset_stage": stage})
                assert obs.shape == (66,) and obs.dtype == np.float32 and np.all(np.isfinite(obs))
                if info["reset_stage"] != stage:
                    continue  # fell back to ready
                hits += 1
                c = train.mon.contacts(train.data)
                assert not c["robot_obstacle"], (stage, seed)
                assert train._episode_max_steps == info["episode_max_steps"] == 90
                assert not train._has_lifted and not train._lift_milestone_paid
                assert train.mon.cube_bottom_above_surface(train.data) < 0.025  # cube still on the floor
                assert info["is_latched"]  # vision init identical to pre_grasp (latched near the cube)
                if stage == "grasp_closed":
                    assert c["fixed"] and c["moving"], seed
                    assert info["stage_idx"] == 1
                # Anti-free-milestone: ZeroAction never pays the lift milestone on a bridge stage.
                for _ in range(3):
                    _, rew, term, trunc, step_info = train.step(np.zeros(6, dtype=np.float32))
                    assert step_info["reward_terms"]["milestone"] <= 0.0, (stage, seed)
                    assert not step_info["has_lifted"]
                    assert list(step_info["reward_terms"]) == TERM_KEYS
                    assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
                    assert not term and not trunc
            assert hits >= 7, f"{stage} reset succeeded only {hits}/8 DEV seeds"

        # pre_grasp keeps its 90-step training horizon; eval ALWAYS resets to ready / 300 steps.
        assert train.compute_episode_max_steps("pre_grasp") == 90
        ev.set_curriculum_override("phase_a", {"grasp_closed": 1.0}, None, 0.0)
        for seed in seeds[:3]:
            _, info = ev.reset(seed=seed)
            assert info["reset_stage"] == "ready"
            assert ev._episode_max_steps == info["episode_max_steps"] == 300
    finally:
        train.close()
        ev.close()


def test_pre_grasp_bridge_spans_near_and_mid_approach() -> None:
    seeds = [int(s) for s in DEV_SEEDS]
    assert seeds == list(range(100, 130))  # all 30 DEV seeds; Seed 0..9 stays sealed
    # 3-band continuous overlap bridge constants (30% tight | 40% near-mid | 30% far-mid).
    assert PRE_GRASP_BAND_CUTS == (0.30, 0.70)
    assert PRE_GRASP_NEAR_MID_ALPHA_RANGE == (0.05, 0.35) and PRE_GRASP_NEAR_MID_ORI_SCALE == 0.3
    assert PRE_GRASP_FAR_MID_ALPHA_RANGE == (0.35, 0.90)
    assert PRE_GRASP_BRIDGE_ALPHA_RANGE == (0.05, 0.90)
    assert PRE_GRASP_BRIDGE_BANDS == ("tight", "near_mid", "far_mid")
    n_lo, n_hi = PRE_GRASP_NEAR_MID_ALPHA_RANGE
    f_lo, f_hi = PRE_GRASP_FAR_MID_ALPHA_RANGE
    train = PureRLPickPlace10HzEnv(
        eval_mode=False, curriculum_enabled=True, seed_offset=28500, dr_config=DRConfig.clean()
    )
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        hits = 0
        d_pockets: list[float] = []
        bands: list[str] = []
        for seed in seeds:
            obs, info = train.reset(seed=seed, options={"reset_stage": "pre_grasp"})
            assert obs.shape == (66,) and np.all(np.isfinite(obs))
            if info["reset_stage"] != "pre_grasp":
                continue  # fell back to ready
            hits += 1
            c = train.mon.contacts(train.data)
            assert not (c["robot_obstacle"] or c["robot_cube"] or c["fixed"] or c["moving"]), seed
            assert train._episode_max_steps == info["episode_max_steps"] == 90
            assert not train._has_lifted and not train._lift_milestone_paid
            alpha = float(train._pre_grasp_bridge_alpha)
            alpha_ori = float(train._pre_grasp_bridge_alpha_ori)
            band = str(train._pre_grasp_bridge_band)
            assert band in PRE_GRASP_BRIDGE_BANDS, (seed, band)
            if band == "tight":
                assert alpha == 0.0 and alpha_ori == 0.0, (seed, alpha, alpha_ori)
            elif band == "near_mid":
                assert n_lo <= alpha <= n_hi, (seed, alpha)
                assert alpha_ori == pytest.approx(PRE_GRASP_NEAR_MID_ORI_SCALE * alpha), (seed, alpha_ori)
            else:
                assert f_lo <= alpha <= f_hi and alpha_ori == alpha, (seed, alpha, alpha_ori)
            bands.append(band)
            d_pockets.append(float(np.linalg.norm(train._pocket_point() - train._cube_pos())))
            # Vision init follows the real latch rule (unlatched iff d_xy >= 90 mm or in the ready box).
            tcp_m = train.shield.fk_tcp(train.get_q_meas())
            d_xy = float(np.linalg.norm(tcp_m[:2] - train._cube_pos()[:2]))
            unlatched = d_xy >= UNLATCH_DXY_M or (
                tcp_m[0] <= READY_UNLATCH_X_MAX and tcp_m[2] >= READY_UNLATCH_Z_MIN
            )
            assert bool(info["is_latched"]) == (not unlatched), seed
            _, rew, term, trunc, step_info = train.step(np.zeros(6, dtype=np.float32))
            assert step_info["reward_terms"]["milestone"] <= 0.0, seed
            assert not step_info["has_lifted"]
            assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
            assert not term and not trunc
        assert hits >= 29, f"pre_grasp reset succeeded only {hits}/30 DEV seeds"
        d = np.asarray(d_pockets)
        diag = list(zip(bands, np.round(d, 4).tolist()))
        # Initial d_pocket covers ALL 3 bands (the near-mid overlap closes the 43-82 mm moat).
        assert np.any(d < 0.045), diag  # tight
        assert np.any((d >= 0.045) & (d < 0.080)), diag  # near-mid overlap
        assert np.any(d >= 0.080), diag  # far-mid bridge

        # eval_mode stays untouched: always ready with the full 300-step horizon.
        for seed in seeds[:3]:
            _, info = ev.reset(seed=seed)
            assert info["reset_stage"] == "ready"
            assert ev._episode_max_steps == info["episode_max_steps"] == 300
    finally:
        train.close()
        ev.close()


# =============================================================================
# Phase 2C: performance-gated 7-level chained reverse curriculum + env override
# =============================================================================
def _feed(cur: GatedCurriculum, stage: str, n_succ: int, n_fail: int, lift_succ: bool = True, lift_fail: bool = False) -> None:
    for _ in range(n_succ):
        assert cur.record_episode(stage, True, lift_succ, level_id=cur.level_id)
    for _ in range(n_fail):
        assert cur.record_episode(stage, False, lift_fail, level_id=cur.level_id)


def test_gated_curriculum_progression_and_override() -> None:
    cfg = load_config()["curriculum"]
    assert cfg["mode"] == "gated"

    # ---- env override API (picklable plain values; legacy set_curriculum_state intact)
    env = PureRLPickPlace10HzEnv(eval_mode=False, curriculum_enabled=True, seed_offset=27000)
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        dr_half = DRConfig.scaled_train(0.5)
        state = env.set_curriculum_override("phase_b", {"pre_grasp": 2.0, "ready": 2.0}, dr_half.to_dict(), 0.5, level_id=41)
        assert state["stage_probs"]["pre_grasp"] == pytest.approx(0.5) and state["ready_prob"] == pytest.approx(0.5)
        assert sum(state["stage_probs"].values()) == pytest.approx(1.0)
        assert env.dr_config == dr_half and env._curriculum_phase == "phase_b" and state["level_id"] == 41
        assert state["dr_scale"] == pytest.approx(0.5)
        state = env.set_curriculum_override("phase_a", {"grasp_closed": 3.0, "grasp_pocket": 1.0}, None, 0.0, level_id=10)
        assert set(state["stage_probs"]) == set(RESET_STAGES)
        assert state["stage_probs"]["grasp_closed"] == pytest.approx(0.75)
        assert state["stage_probs"]["grasp_pocket"] == pytest.approx(0.25)
        assert all(env._choose_reset_stage(None) in ("grasp_closed", "grasp_pocket") for _ in range(10))
        env.set_curriculum_override("phase_a", {"soft_drop_release": 1.0}, None, 0.0, level_id=0)
        assert not env.dr_config.enabled
        assert all(env._choose_reset_stage(None) == "soft_drop_release" for _ in range(5))
        obs, info = env.reset(seed=300)
        assert obs.shape == (66,) and info["reset_stage"] in ("soft_drop_release", "ready")
        assert info["curriculum_level_id"] == 0
        with pytest.raises(ValueError):
            env.set_curriculum_override("phase_a", {"bogus": 1.0})
        with pytest.raises(ValueError):
            env.set_curriculum_override("phase_a", {"ready": 0.0})
        assert env.set_curriculum_state(0.80)["phase"] == "PhaseC"  # legacy API still works
        # Eval envs ignore overrides: 100% ready.
        st_ev = ev.set_curriculum_override("phase_a", {"soft_drop_release": 1.0}, None, 0.0)
        assert st_ev["ready_prob"] == 1.0 and ev._choose_reset_stage(None) == "ready"
    finally:
        env.close()
        ev.close()

    assert (N_LEVELS, PHASE_B_LEVEL, PHASE_C_LEVEL) == (7, 5, 6)
    with pytest.raises(ValueError):
        GatedCurriculum(cfg, start_level=N_LEVELS)
    with pytest.raises(ValueError):
        GatedCurriculum(cfg, start_level=-1)
    assert entropy_floor(100, None, 800_000, 0.02, 0.005) == pytest.approx(0.02)
    assert entropy_floor(400_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.02)
    assert entropy_floor(600_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.0125)
    assert entropy_floor(900_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.005)

    # config.yaml levels == built-in defaults (L0..L4 static levels).
    assert GatedCurriculum(cfg).static_levels == GatedCurriculum({}).static_levels
    cur = GatedCurriculum(cfg, start_level=0)
    assert [lv.name for lv in cur.static_levels] == ["ReleaseDrop", "CarryLift", "GraspPocket", "PreGrasp", "ReadyClean"]
    END = 985_000

    def floor_now(n: int) -> float:
        return entropy_floor(n, cur.phase_c_start_step, END, 0.02, 0.005)

    cur.start(0)
    ov = pickle.loads(pickle.dumps(cur.override()))  # SubprocVecEnv.env_method payload
    assert ov == cur.override()
    assert cur.level == 0 and ov["phase"] == "phase_a" and ov["dr_scale"] == 0.0 and not cur.dr_config().enabled
    assert set(ov["stage_probs"]) == set(RESET_STAGES) and sum(ov["stage_probs"].values()) == pytest.approx(1.0)
    l0 = {"soft_drop_release": 0.30, "above_target": 0.40, "grasped_lifted": 0.20, "grasp_closed": 0.10}
    for st in RESET_STAGES:
        assert ov["stage_probs"][st] == pytest.approx(l0.get(st, 0.0)), st
    assert floor_now(5_000) == pytest.approx(0.02)

    # L0 ReleaseDrop: soft_drop_release >= .85 AND above_target >= .65 (>= 20 eps, >= 10k steps)
    _feed(cur, "soft_drop_release", 19, 0)
    _feed(cur, "above_target", 20, 0)
    assert not cur.maybe_advance(50_000)  # only 19 soft_drop_release episodes
    _feed(cur, "soft_drop_release", 1, 0)
    _feed(cur, "above_target", 0, 12)  # 20/32 = 0.625 < 0.65
    assert not cur.maybe_advance(50_000)
    _feed(cur, "above_target", 2, 0)  # 22/34 = 0.647 < 0.65
    assert not cur.maybe_advance(50_000)
    _feed(cur, "above_target", 1, 0)  # 23/35 = 0.657 >= 0.65
    assert not cur.maybe_advance(9_999)  # min_steps_per_level
    assert cur.maybe_advance(10_000) and cur.level == 1 and cur.level_start_step == 10_000
    assert all(s["n"] == 0.0 for s in cur.stage_stats().values())  # windows cleared
    assert not cur.record_episode("above_target", True, True, level_id=0)  # stale level ignored

    assert floor_now(10_000) == pytest.approx(0.02)

    # L1 CarryLift: grasped_lifted >= .70 AND grasp_closed >= .65
    ov = cur.override()
    assert ov["phase"] == "phase_a" and ov["level_id"] == 10 and ov["dr_scale"] == 0.0
    assert ov["stage_probs"]["grasp_closed"] == pytest.approx(0.30)
    assert ov["stage_probs"]["grasp_pocket"] == pytest.approx(0.10)
    assert ov["stage_probs"]["pre_grasp"] == 0.0 and ov["stage_probs"]["ready"] == 0.0
    _feed(cur, "grasped_lifted", 14, 6)  # 0.70
    _feed(cur, "grasp_closed", 12, 8)  # 0.60
    assert not cur.maybe_advance(30_000)
    _feed(cur, "grasp_closed", 2, 0)  # 14/22 = 0.636
    assert not cur.maybe_advance(30_000)
    _feed(cur, "grasp_closed", 1, 0)  # 15/23 = 0.652
    assert not cur.maybe_advance(19_999)  # min_steps_per_level from the L1 anchor (10_000)
    assert cur.maybe_advance(20_000) and cur.level == 2
    assert floor_now(20_000) == pytest.approx(0.02)
    l1 = GatedCurriculum(cfg, start_level=1)
    l1.start(0)
    _feed(l1, "grasp_closed", 20, 0)
    _feed(l1, "grasped_lifted", 16, 7)  # 16/23 = 0.696 < 0.70
    assert not l1.maybe_advance(1_000_000)
    _feed(l1, "grasped_lifted", 1, 0)  # 17/24 = 0.708
    assert l1.maybe_advance(1_000_000) and l1.level == 2

    # L2 GraspPocket: grasp_pocket >= .65 OR (grasp_pocket_lift >= .75 AND grasp_pocket >= .55)
    assert cur.stage_probs()["grasp_pocket"] == pytest.approx(0.35)
    assert cur.stage_probs()["pre_grasp"] == pytest.approx(0.10)
    neg = GatedCurriculum(cfg, start_level=2)
    neg.start(0)
    _feed(neg, "grasp_pocket", 12, 8, lift_fail=False)  # succ .60, lift .60
    _feed(neg, "pre_grasp", 20, 0)  # other stages never open the L2 gate
    assert not neg.maybe_advance(1_000_000)
    only_succ = GatedCurriculum(cfg, start_level=2)
    only_succ.start(0)
    _feed(only_succ, "grasp_pocket", 13, 7, lift_succ=False)  # succ .65 (clause 1)
    assert only_succ.maybe_advance(10_000) and only_succ.level == 3
    _feed(cur, "grasp_pocket", 12, 4, lift_fail=True)
    _feed(cur, "grasp_pocket", 0, 4, lift_fail=False)  # succ .60, lift .80 (clause 2)
    assert not cur.maybe_advance(29_999)
    assert cur.maybe_advance(30_000) and cur.level == 3
    assert floor_now(30_000) == pytest.approx(0.02)

    # L3 PreGrasp: pre_grasp >= .65 OR (pre_grasp_lift >= .75 AND pre_grasp >= .55)
    assert cur.stage_probs()["pre_grasp"] == pytest.approx(0.35) and cur.stage_probs()["ready"] == pytest.approx(0.15)
    _feed(cur, "grasp_pocket", 20, 0)  # the previous level's stage does not gate L3
    assert not cur.maybe_advance(1_000_000)
    _feed(cur, "pre_grasp", 12, 4, lift_fail=True)
    _feed(cur, "pre_grasp", 0, 4, lift_fail=False)  # succ .60, lift .80 (clause 2)
    assert cur.maybe_advance(40_000) and cur.level == 4
    assert floor_now(40_000) == pytest.approx(0.02)

    # L4 ReadyClean: ready >= .75
    assert cur.stage_probs()["ready"] == pytest.approx(0.60) and cur.phase == "phase_a"
    _feed(cur, "ready", 14, 6)  # 0.70
    assert not cur.maybe_advance(1_000_000)
    _feed(cur, "ready", 4, 0)  # 18/24 = 0.75
    assert cur.maybe_advance(50_000) and cur.level == PHASE_B_LEVEL == 5 and cur.substep == 0

    # L5 PhaseB_DR sub-steps: (>= 25k steps AND ready >= .70) OR >= 60k steps
    ov = cur.override()
    assert ov["phase"] == "phase_b" and ov["dr_scale"] == pytest.approx(0.25) and ov["level_id"] == 50
    assert ov["stage_probs"]["ready"] == pytest.approx(0.75)
    # The remaining 0.25 is split proportionally to ReadyClean's non-ready mix (total 0.40).
    rc = {"soft_drop_release": 0.03, "above_target": 0.04, "grasped_lifted": 0.08, "grasp_closed": 0.05, "grasp_pocket": 0.05, "pre_grasp": 0.15}
    for st, p in rc.items():
        assert ov["stage_probs"][st] == pytest.approx(0.25 * p / 0.40), st
    assert sum(ov["stage_probs"].values()) == pytest.approx(1.0)
    assert cur.dr_config() == DRConfig.scaled_train(0.25)
    _feed(cur, "ready", 14, 6)  # 0.70
    assert not cur.maybe_advance(50_000 + 24_999)
    assert cur.maybe_advance(75_000) and (cur.level, cur.substep) == (5, 1)
    assert cur.dr_scale() == pytest.approx(0.50) and cur.stage_probs()["ready"] == pytest.approx(0.85)
    assert cur.level_start_step == 50_000  # level anchor unchanged by sub-steps
    assert not cur.maybe_advance(75_000 + 59_999)  # no episodes, below the time-out
    assert cur.maybe_advance(135_000) and (cur.level, cur.substep) == (5, 2)  # time-out advance
    assert cur.dr_scale() == pytest.approx(0.75) and cur.stage_probs()["ready"] == pytest.approx(0.92)
    _feed(cur, "ready", 20, 0)
    assert cur.maybe_advance(160_000) and (cur.level, cur.substep) == (5, 3)
    assert cur.stage_probs()["ready"] == pytest.approx(1.0) and cur.dr_config() == DRConfig.phase_b_std()
    assert cur.phase_c_start_step is None and floor_now(184_999) == pytest.approx(0.02)  # L0..L5: 0.02
    _feed(cur, "ready", 20, 0)
    assert cur.maybe_advance(185_000) and cur.level == PHASE_C_LEVEL == 6

    # L6 PhaseC_ExtDR: ready 1.0 + extended DR, never advances; entropy floor anneals 0.02 -> 0.005
    ov = cur.override()
    assert ov["phase"] == "phase_c" and ov["stage_probs"]["ready"] == 1.0 and ov["dr_scale"] == 1.0
    assert all(ov["stage_probs"][st] == 0.0 for st in RESET_STAGES if st != "ready")
    assert cur.dr_config().empty_grip_prob > 0.0 and cur.phase_c_start_step == 185_000
    assert floor_now(185_000) == pytest.approx(0.02)
    assert floor_now(585_000) == pytest.approx(0.0125)
    assert floor_now(END) == pytest.approx(0.005) and floor_now(END + 50_000) == pytest.approx(0.005)
    _feed(cur, "ready", 40, 0)
    assert not cur.maybe_advance(10_000_000)
    assert [h[1:] for h in cur.history] == [
        (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2), (5, 3), (6, 0)
    ]

    # --start-level 5 (Phase B) keeps the 0.02 floor; --start-level 6 anchors Phase C annealing.
    c5 = GatedCurriculum(cfg, start_level=PHASE_B_LEVEL)
    c5.start(0)
    assert c5.phase == "phase_b" and c5.phase_c_start_step is None
    c6 = GatedCurriculum(cfg, start_level=PHASE_C_LEVEL)
    c6.start(0)
    assert c6.phase_c_start_step == 0 and c6.phase == "phase_c"


def test_train_gradient_steps_and_delta_interval_triggers() -> None:
    # resolve_gradient_steps(n_envs, cli_n_envs, cli_gradient_steps, cfg_gradient_steps)
    assert resolve_gradient_steps(48, None, None, 24) == 24  # config default (n_envs=48 -> 24)
    assert resolve_gradient_steps(1, 1, None, 24) == 1  # --n-envs 1 (CPU)
    assert resolve_gradient_steps(28, 28, None, 24) == 21  # --n-envs 28 -> round(0.75 * 28)
    assert resolve_gradient_steps(48, 48, None, 24) == 36  # --n-envs 48 explicitly -> 0.75 rule
    assert resolve_gradient_steps(28, 28, 8, 24) == 8  # explicit --gradient-steps wins
    assert resolve_gradient_steps(48, None, 5, 24) == 5
    # num_timesteps advances by n_envs per callback call: periodic triggers must be delta-based.
    src = (Path(__file__).resolve().parents[1] / "pure_rl" / "train.py").read_text(encoding="utf-8")
    assert "num_timesteps %" not in src and "n_calls %" not in src
    assert "CheckpointCallback(" not in src.replace("PeriodicCheckpointCallback(", "")
    assert "class SAC(" not in src and "(SAC)" not in src and "(SACPolicy)" not in src  # no subclasses


def _actor_params(model: SAC) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.policy.actor.parameters()]


def test_actor_freeze_callback_window_and_real_sac_train() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=8,
            batch_size=8,
            buffer_size=200,
            gradient_steps=1,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20123,  # SAC(seed=s) seeds the VecEnv reset with s: never a sealed Seed 0..9
            verbose=0,
        )
        actor = model.policy.actor
        lrs0 = [float(g["lr"]) for g in actor.optimizer.param_groups]

        # (1) Real SB3 SAC.train() with the actor frozen for the whole run: actor_loss.backward()
        #     must succeed (critic keeps requires_grad), actor weights must NOT move, critic must.
        actor_before = _actor_params(model)
        critic_before = [p.detach().clone() for p in model.policy.critic.parameters()]
        cb = ActorFreezeCallback(10_000)
        model.learn(total_timesteps=24, callback=cb)
        assert model._n_updates > 0
        assert all(torch.equal(a, b) for a, b in zip(actor_before, _actor_params(model)))
        assert any(not torch.equal(a, b.detach()) for a, b in zip(critic_before, model.policy.critic.parameters()))
        # _on_training_end restored a clean, trainable actor for saving.
        assert not cb.frozen and all(p.requires_grad for p in actor.parameters())

        # (2) Window semantics: frozen during [start, start + F), unfrozen at start + F.
        model.set_logger(Logger(folder=None, output_formats=[]))
        F = 50
        cb2 = ActorFreezeCallback(F)
        cb2.init_callback(model)
        model.num_timesteps = 1000
        lr_before = [float(g["lr"]) for g in actor.optimizer.param_groups]
        cb2.on_training_start({}, {})
        assert cb2.start_timesteps == 1000 and cb2.frozen
        for t in (1000, 1010, 1000 + F - 1):
            model.num_timesteps = t
            assert cb2.on_step() is True
            assert cb2.frozen
            assert all(not p.requires_grad for p in actor.parameters())
            assert all(p.grad is None for p in actor.parameters())
            assert all(float(g["lr"]) == 0.0 for g in actor.optimizer.param_groups)
            assert all(p.requires_grad for p in model.policy.critic.parameters())
        model.num_timesteps = 1000 + F
        cb2.on_step()
        assert not cb2.frozen and cb2.unfrozen_at == 1000 + F
        assert all(p.requires_grad for p in actor.parameters())
        assert [float(g["lr"]) for g in actor.optimizer.param_groups] == lr_before
        cb2.on_training_end()  # idempotent
        assert all(p.requires_grad for p in actor.parameters())

        # F = 0 never freezes.
        cb0 = ActorFreezeCallback(0)
        cb0.init_callback(model)
        cb0.on_training_start({}, {})
        assert not cb0.frozen and all(p.requires_grad for p in actor.parameters())
        assert len(lrs0) == len(lr_before)
    finally:
        env.close()


# =============================================================================
# Phase 2B: parallel [VAL] / gate evaluation is bit-identical to the sequential path
# =============================================================================
def test_parallel_eval_bit_identical(tmp_path: Path) -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # same BLAS threading as the 1-thread workers
    try:
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=3,
            verbose=0,
        )
        model.environment_version = env.environment_version
        model.save(str(tmp_path / "tiny"))
        zip_path = tmp_path / "tiny.zip"
        loaded = load_policy_cpu(zip_path, env)
        seeds = DEV_SEEDS[:4]
        for mode, drc in (("clean", DRConfig.clean()), ("std_stress", DRConfig.eval_standard_stress())):
            s_seq, r_seq = evaluate_policy_on_seeds(
                model=loaded, environment=env, seeds=seeds, mode_name=mode, dr_config=drc, eval_workers=1
            )
            s_par, r_par = evaluate_policy_on_seeds(
                model=loaded,
                environment=env,
                seeds=seeds,
                mode_name=mode,
                dr_config=drc,
                eval_workers=2,
                policy_path=zip_path,
            )
            assert [r["seed"] for r in r_par] == list(seeds)
            assert r_par == r_seq, mode
            assert s_par == s_seq, mode

        # A shared pool is reusable across modes and also runs ZeroAction (model=None) in workers.
        with evaluate_mod.EvalWorkerPool(n_workers=2) as pool:
            s0_seq, r0_seq = evaluate_policy_on_seeds(
                model=None, environment=env, seeds=seeds[:2], mode_name="zero", dr_config=DRConfig.clean()
            )
            s0_par, r0_par = evaluate_policy_on_seeds(
                model=None,
                environment=env,
                seeds=seeds[:2],
                mode_name="zero",
                dr_config=DRConfig.clean(),
                eval_pool=pool,
            )
            assert r0_par == r0_seq and s0_par == s0_seq
            assert all(r["max_abs_dq_cmd"] < 1e-9 for r in r0_par)
            # Sealed seeds stay sealed inside workers too.
            with pytest.raises(ValueError):
                evaluate_policy_on_seeds(
                    model=None, environment=env, seeds=[0, 1], mode_name="x", dr_config=DRConfig.clean(), eval_pool=pool
                )
    finally:
        torch.set_num_threads(n_threads)
        env.close()


# =============================================================================
# Phase 2B Plan B: privileged 91D teacher obs + strict version isolation
# =============================================================================
def test_privileged_obs_91d_and_version_isolation(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError):
        PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="bogus")
    env = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        assert env.observation_space.shape == (PRIVILEGED_OBS_SIZE,) == (91,)
        assert env.observation_space.dtype == np.float32
        assert env.environment_version == TEACHER_ENV_VERSION == "pure_rl_6dof_10hz_obs91_teacher_v1"
        # Default actor_66d stays exactly as before.
        assert env66.observation_space.shape == (66,) and env66.environment_version == ENV_VERSION
        check_env(env, skip_render_check=True)

        obs, _ = env.reset(seed=101)
        obs66, _ = env66.reset(seed=101)
        assert obs.shape == (91,) and obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert np.array_equal(obs[:66], env.get_last_actor_obs_66d())
        assert np.array_equal(obs[:66], obs66)  # bit-identical to the actor_66d env
        assert np.array_equal(obs66, env66.get_last_actor_obs_66d())
        rng = np.random.default_rng(11)
        for _ in range(12):
            a = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            obs, rew, term, trunc, info = env.step(a)
            obs66, rew66, term66, trunc66, _ = env66.step(a)
            assert obs.shape == (91,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs)) and np.all(obs >= -1.0) and np.all(obs <= 1.0)
            assert np.array_equal(obs[:66], env.get_last_actor_obs_66d())
            assert np.array_equal(obs[:66], obs66)
            assert rew == rew66 and term == term66 and trunc == trunc66
            if term or trunc:
                break
        # The returned copy cannot alias env state.
        snap = env.get_last_actor_obs_66d()
        snap[:] = 5.0
        assert np.all(env.get_last_actor_obs_66d() <= 1.0)

        # A 91D teacher zip is NEVER accepted as the 66D deploy policy.
        teacher = SAC(
            "MlpPolicy",
            env,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=0,
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "teacher"))
        t_zip = tmp_path / "teacher.zip"
        assert load_policy_cpu(t_zip, env).environment_version == TEACHER_ENV_VERSION  # teacher-only eval OK
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env, expected_version=ENV_VERSION)
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env66)
        assert G.gate1_portability(t_zip, env66).passed is False
    finally:
        env.close()
        env66.close()

    # evaluate.py CLI: the privileged teacher may never touch Gates or the sealed Seed 0..9.
    class _Forbidden:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("must not be constructed on a refused command line")

    def _forbidden_eval(**_kw: Any):
        raise AssertionError("no evaluation may run on a refused command line")

    dummy = tmp_path / "policy_best.zip"
    dummy.write_bytes(b"")
    monkeypatch.setattr(evaluate_mod, "PureRLPickPlace10HzEnv", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "load_policy_cpu", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "evaluate_policy_on_seeds", _forbidden_eval)
    for extra in (["--official-seeds"], ["--gates", "2"], ["--gates", "0,1"], ["--official-seeds", "--gates", "5"]):
        monkeypatch.setattr(sys, "argv", ["evaluate", "--policy", str(dummy), "--obs-mode", "privileged", *extra])
        with pytest.raises(SystemExit) as exc:
            evaluate_mod.main()
        assert exc.value.code == 2, extra


# =============================================================================
# Phase 2B Plan B: online DAgger 91D teacher -> standard 66D SB3 SAC student
# =============================================================================
def test_dagger_distill_smoke_gate1_compatible(tmp_path: Path) -> None:
    from pure_rl.distill import dagger_beta, run_distillation

    assert dagger_beta(0, 8, 0.8, 0.0) == pytest.approx(0.8)
    assert dagger_beta(7, 8, 0.8, 0.0) == pytest.approx(0.0)
    assert dagger_beta(0, 1, 0.8, 0.0) == pytest.approx(0.8)

    tenv = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    try:
        teacher = SAC(
            "MlpPolicy",
            tenv,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=0,
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "teacher_best"))
    finally:
        tenv.close()
    teacher_zip = tmp_path / "teacher_best.zip"

    common = dict(
        iterations=1,
        episodes_per_iter=2,
        epochs_per_iter=2,
        batch_size=64,
        eval_episodes=2,
        n_envs=1,
        eval_workers=1,
        max_steps=15,
        net_arch=[32, 32],
        device="cpu",
        seed=7,
        output_root=tmp_path,
        verbose=False,
    )
    metrics = run_distillation(teacher_path=teacher_zip, run_name="dagger_smoke", **common)
    out = tmp_path / "dagger_smoke"
    for name in ("policy_best.zip", "policy_final.zip", "distill_history.csv", "metrics.json", "run_config.yaml"):
        assert (out / name).is_file(), name
    assert 0 < metrics["dataset_size"] <= 2 * 15
    assert metrics["environment_version"] == ENV_VERSION and metrics["best_iteration"] == 0
    assert len((out / "distill_history.csv").read_text(encoding="utf-8").strip().splitlines()) == 2

    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        for name in ("policy_best.zip", "policy_final.zip"):
            student = SAC.load(str(out / name), env=env66, device="cpu", custom_objects=None)
            assert type(student) is SAC
            assert student.environment_version == ENV_VERSION
            assert student.observation_space.shape == (66,)
            assert type(student.policy).__module__.startswith("stable_baselines3.")
            obs, _ = env66.reset(seed=105)
            for _ in range(3):
                a, _ = student.predict(obs, deterministic=True)
                assert a.shape == (6,) and np.all(np.isfinite(a))
                assert np.all(a >= -1.0) and np.all(a <= 1.0)
                obs, _, _, _, _ = env66.step(a)
            load_policy_cpu(out / name, env66)  # version-checked deploy loader accepts the student
        assert G.gate1_portability(out / "policy_final.zip", env66).criteria[1].passed is True
    finally:
        env66.close()

    # A 66D student (or any non-teacher zip) is refused as a teacher, before any output is written.
    with pytest.raises(ValueError):
        run_distillation(teacher_path=out / "policy_final.zip", run_name="dagger_bad", **common)
    assert not (tmp_path / "dagger_bad").exists()


# =============================================================================
# Stage B-3 polish: config_polish.yaml, configurable Phase C DR, --resume overrides
# =============================================================================
def _opt_lrs(model: SAC) -> list[float]:
    opts = [model.policy.actor.optimizer, model.policy.critic.optimizer]
    if model.ent_coef_optimizer is not None:
        opts.append(model.ent_coef_optimizer)
    return [float(g["lr"]) for opt in opts for g in opt.param_groups]


def test_config_polish_dr_and_resume_overrides(tmp_path: Path) -> None:
    base = load_config()
    polish = load_config(POLISH_CONFIG_PATH)

    # ---- (0) config_polish.yaml == config.yaml except EXACTLY the requested overrides.
    assert polish["environment_version"] == base["environment_version"] == ENV_VERSION
    assert polish["task"] == base["task"] and polish["evaluation"] == base["evaluation"]

    def changed(sec: str) -> dict[str, Any]:
        b, p = base[sec], polish[sec]
        return {k: p[k] for k in p if k not in b or b[k] != p[k]}

    assert set(polish["reward"]) == set(base["reward"])
    assert changed("reward") == {
        "smooth_diff_coef": 0.10,
        "smooth_mag_coef": 0.005,
        "floor_collision_penalty": -0.50,
        "quality_margin_coef": 0.30,
    }
    assert set(base["curriculum"]) <= set(polish["curriculum"])
    assert changed("curriculum") == {
        "phase_c_xy_bias_max_m": 0.0075,
        "phase_c_xy_jitter_std_m": 0.0015,
        "phase_c_yaw_bias_max_deg": 15.0,
        "phase_c_friction_scale_range": [0.60, 1.40],
        "phase_c_mass_scale_range": [0.85, 1.15],
        "phase_c_latency_ms_range": [0.0, 100.0],
        "phase_c_vel_scale_range": [0.60, 1.00],
        "phase_c_zero_bias_deg": 1.0,
        "phase_c_empty_grip_prob": 0.30,
    }
    assert float(polish["curriculum"]["phase_c_rigid_q5_aug_prob"]) == 0.50
    assert set(polish["training"]) == set(base["training"]) | {"max_ent_coef"}
    assert "max_ent_coef" not in base["training"]  # default config.yaml: no ceiling key (-> None)
    assert changed("training") == {
        "total_timesteps": 300000,
        "learning_rate": 0.00003,
        "target_entropy": -8.0,
        "min_ent_coef": 0.008,
        "min_ent_coef_final": 0.003,
        "max_ent_coef": 0.05,
    }
    assert float(polish["training"]["max_ent_coef"]) >= float(polish["training"]["min_ent_coef"])
    pt = polish["training"]
    assert isinstance(pt["learning_rate"], float) and pt["learning_rate"] == pytest.approx(3e-5)
    assert (pt["n_envs"], pt["gradient_steps"], pt["batch_size"], pt["eval_workers"]) == (48, 24, 1024, 15)
    assert (pt["validation_interval"], pt["checkpoint_frequency"], pt["buffer_size"]) == (25000, 50000, 1000000)
    assert (pt["n_critics"], pt["network_architecture"], pt["ent_coef"]) == (3, [256, 256], "auto_0.2")
    assert (float(pt["target_entropy"]), float(pt["tau"]), float(pt["gamma"]), int(pt["learning_starts"])) == (
        -8.0,
        0.005,
        0.99,
        5000,
    )
    assert float(base["training"]["target_entropy"]) == -3.0  # default config.yaml untouched

    # ---- (1) polish Phase C DR via GatedCurriculum (Level 6) and the legacy schedule.
    cur6 = GatedCurriculum(polish["curriculum"], start_level=PHASE_C_LEVEL)
    dr = cur6.dr_config()
    assert dr.enabled
    assert dr.vel_scale_range == (0.60, 1.00)
    assert dr.joint_zero_bias_deg == 1.0
    assert dr.empty_grip_prob == 0.30
    assert dr.rigid_q5_aug_prob == 0.50
    assert dr.xy_bias_max_m == 0.0075
    assert dr.xy_jitter_std_m == 0.0015
    assert dr.yaw_bias_max_deg == 15.0
    assert dr.friction_scale_range == (0.60, 1.40)
    assert dr.mass_scale_range == (0.85, 1.15)
    assert dr.latency_ms_range == (0.0, 100.0)
    assert all(type(v) is float for r in (dr.vel_scale_range, dr.friction_scale_range) for v in r)
    ov = pickle.loads(pickle.dumps(cur6.override()))
    assert DRConfig.from_any(ov["dr_cfg"]) == dr and ov["phase"] == "phase_c"
    assert cur6.dr_config() is not cur6.dr_config()  # fresh instance per call (no aliasing)
    ph, probs, dr_legacy, _ = compute_curriculum_schedule(0.80, polish["curriculum"])
    assert ph == "PhaseC" and probs["ready"] == 1.0 and dr_legacy == dr
    # Levels below Phase C are untouched by the phase_c_* keys.
    assert GatedCurriculum(polish["curriculum"], start_level=PHASE_B_LEVEL).dr_config() == DRConfig.scaled_train(0.25)

    # ---- (2) default config.yaml (and an empty config) keep the original Phase C defaults.
    for cfg_cur in (base["curriculum"], {}):
        d6 = GatedCurriculum(cfg_cur, start_level=PHASE_C_LEVEL).dr_config()
        assert d6 == DRConfig.phase_c_ext()
        assert compute_curriculum_schedule(0.80, cfg_cur)[2] == d6
        assert d6.vel_scale_range == (0.70, 1.00)
        assert d6.joint_zero_bias_deg == 0.75
        assert d6.empty_grip_prob == 0.15
        assert d6.rigid_q5_aug_prob == 0.50
        assert d6.xy_bias_max_m == 0.006 and d6.yaw_bias_max_deg == 12.0
        assert d6.friction_scale_range == (0.65, 1.35) and d6.latency_ms_range == (0.0, 100.0)
    assert DRConfig.phase_c_ext(vel_scale_range=[0.6, 1]).vel_scale_range == (0.6, 1.0)
    with pytest.raises(ValueError):
        DRConfig.phase_c_ext(vel_scale_range=(1.0, 0.5))
    with pytest.raises(ValueError):
        GatedCurriculum({"phase_c_friction_scale_range": [0.6]}, start_level=0)

    # ---- (3) reward weights + return-ordering invariant under config_polish.yaml.
    wp = RewardWeights.from_config(polish["reward"])
    assert (wp.smooth_diff_coef, wp.smooth_mag_coef, wp.floor_collision_penalty, wp.quality_margin_coef) == (
        0.10,
        0.005,
        -0.50,
        0.30,
    )
    assert (wp.prog_gamma, wp.prog_scale, wp.monitor_collision_penalty, wp.obstacle_collision_penalty) == (
        1.0,
        4.0,
        -1.5,
        -1.5,
    )
    rsi = _rsi(0.5, 0.5)
    rsi.action = np.ones(6)
    _, terms_s, _ = compute_step_reward(rsi, wp)
    assert terms_s["smooth_diff"] == pytest.approx(-0.10 * 6.0)
    assert terms_s["smooth_mag"] == pytest.approx(-0.005 * 6.0)
    _, terms_f, _ = compute_step_reward(_rsi(0.5, 0.5, floor=True), wp)
    assert terms_f["collision"] == pytest.approx(-0.50)

    phi_ready = _phi()
    phi_approach = _phi(d3_eef_cube=0.03, psi_ee=0.0)
    phi_grasp = _phi(both_jaws=True, h_bottom=0.005, d3_eef_cube=0.015, q_grip=0.10, psi_ee=0.0)
    phi_lift = _phi(has_lifted=True, both_jaws=True, h_bottom=0.04, psi_ee=0.0, psi_cube=0.1)
    phi_place = _phi(has_lifted=True, bottom_xy_inside=True, h_bottom=0.005, margin_mm=8.0, dxy_cube_tgt=0.0)
    phi_rest = _phi(
        has_lifted=True, resting_inside=True, bottom_xy_inside=True, q_grip=0.30, d3_eef_cube=0.04, margin_mm=8.0
    )
    holds = [
        _phi(
            has_lifted=True,
            resting_inside=True,
            fully_released=True,
            bottom_xy_inside=True,
            q_grip=0.40,
            dxy_eef_cube=0.09,
            hold_steps=k,
            margin_mm=8.0,
        )
        for k in range(1, 22)
    ]
    A = {"phi": phi_approach}
    Gs = {"phi": phi_grasp, "jaws": True}
    L = {"phi": phi_lift, "lifted": True, "jaws": True}
    P = {"phi": phi_place, "lifted": True, "jaws": True}
    R = {"phi": phi_rest, "lifted": True}
    H = [{"phi": holds[k - 1], "lifted": True, "success": k == 21, "margin": 8.0} for k in range(1, 22)]
    episodes = {
        "success": [A] * 10 + [Gs] * 5 + [L] * 15 + [P] * 10 + [R] * 5 + H,
        "lifted_fail": [A] * 10 + [Gs] * 5 + [L],
        "grasp_no_lift": [A] * 10 + [Gs],
        "approach": [A],
        "idle": [{"phi": phi_ready}],
        "out_of_ws": [A] * 10 + [{"phi": phi_ready, "oow": True}],
    }
    for horizon, gamma in ((150, 1.0), (180, 1.0), (300, 0.99)):
        r = {k: _episode_return(v, phi_ready, horizon, gamma, weights=wp) for k, v in episodes.items()}
        assert r["success"] > 2.0 * r["lifted_fail"] and r["success"] - r["lifted_fail"] > 10.0, r
        assert r["lifted_fail"] > r["grasp_no_lift"] > r["approach"] > r["idle"] > r["out_of_ws"], r

    # ---- (4) --resume overrides on a plain SB3 SAC .zip (e.g. a distill.py student, buffer_size=1000).
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        src = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=256,
            buffer_size=1000,
            learning_starts=10,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20321,  # never a sealed Seed 0..9
            verbose=0,
        )
        src.environment_version = ENV_VERSION
        src.save(str(tmp_path / "student_like"))

        resumed = SAC.load(str(tmp_path / "student_like.zip"), env=env, device="cpu")
        # Plain SAC.load keeps the checkpoint's lr / batch / tiny buffer (the bug being fixed).
        assert float(resumed.learning_rate) == pytest.approx(3e-4)
        assert resumed.batch_size == 256 and resumed.buffer_size == 1000
        assert resumed.replay_buffer.buffer_size == 1000
        assert all(lr == pytest.approx(3e-4) for lr in _opt_lrs(resumed))
        assert resumed.ent_coef_optimizer is not None

        summary = apply_resume_overrides(
            resumed, learning_rate=1e-4, batch_size=512, gradient_steps=8, buffer_size=50000
        )
        assert summary["prev_learning_rate"] == pytest.approx(3e-4) and summary["prev_buffer_size"] == 1000
        assert summary["replay_buffer_reallocated"] is True
        assert float(resumed.learning_rate) == pytest.approx(1e-4)
        assert float(resumed.lr_schedule(1.0)) == pytest.approx(1e-4)
        assert float(resumed.lr_schedule(0.0)) == pytest.approx(1e-4)  # constant schedule
        lrs = _opt_lrs(resumed)
        assert len(lrs) >= 3 and all(lr == pytest.approx(1e-4) for lr in lrs)
        assert resumed.batch_size == 512 and resumed.gradient_steps == 8
        assert resumed.buffer_size == 50000
        assert resumed.replay_buffer.buffer_size == 50000 and resumed.replay_buffer.size() == 0
        # Idempotent: same sizes -> no re-allocation.
        rb = resumed.replay_buffer
        again = apply_resume_overrides(resumed, learning_rate=1e-4, batch_size=512, gradient_steps=8, buffer_size=50000)
        assert again["replay_buffer_reallocated"] is False and resumed.replay_buffer is rb
        with pytest.raises(ValueError):
            apply_resume_overrides(resumed, learning_rate=0.0, batch_size=512, gradient_steps=8, buffer_size=50000)

        # ActorFreezeCallback captures (and restores) the UPDATED lr, not the checkpoint's 3e-4.
        resumed.set_logger(Logger(folder=None, output_formats=[]))
        cb = ActorFreezeCallback(10)
        cb.init_callback(resumed)
        cb.on_training_start({}, {})
        assert cb.frozen and cb._saved_lrs == pytest.approx([1e-4] * len(cb._saved_lrs))
        cb.on_training_end()
        assert not cb.frozen and all(lr == pytest.approx(1e-4) for lr in _opt_lrs(resumed))

        # A short real SAC.learn() keeps the overridden lr on every optimizer.
        resumed.learn(total_timesteps=12, reset_num_timesteps=True)
        assert resumed._n_updates > 0
        assert all(lr == pytest.approx(1e-4) for lr in _opt_lrs(resumed))

        # Saved artifact: plain SAC .zip, CPU load with custom_objects=None, lr preserved.
        resumed.save(str(tmp_path / "polished"))
        reloaded = SAC.load(str(tmp_path / "polished.zip"), env=env, device="cpu", custom_objects=None)
        assert type(reloaded) is SAC and type(reloaded.policy).__module__.startswith("stable_baselines3.")
        assert reloaded.environment_version == ENV_VERSION
        assert float(reloaded.learning_rate) == pytest.approx(1e-4)
        assert float(reloaded.lr_schedule(1.0)) == pytest.approx(1e-4)
        assert all(lr == pytest.approx(1e-4) for lr in _opt_lrs(reloaded))
        assert reloaded.batch_size == 512 and reloaded.gradient_steps == 8 and reloaded.buffer_size == 50000
        loaded_v = load_policy_cpu(tmp_path / "polished.zip", env)  # version-checked deploy loader
        obs, _ = env.reset(seed=111)
        a1, _ = resumed.predict(obs, deterministic=True)
        a2, _ = reloaded.predict(obs, deterministic=True)
        a3, _ = loaded_v.predict(obs, deterministic=True)
        assert np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
    finally:
        env.close()


# =============================================================================
# DAgger v2: polish_mix DR, keep-failed-steps truncation, cosine lr, robust loss
# =============================================================================
class _FakeDAggerVecEnv:
    """Minimal VecEnv stand-in for ``collect_dagger_episodes``.

    Episode ``e = seed - seed_start`` lasts ``lengths[e]`` steps and ends with ``is_success =
    successes[e]``. Observations encode ``obs[0] = e`` and ``obs[1] = step``; idle / auto-reset
    observations are ``-1`` so any cross-episode bleed is visible in the dataset.
    """

    def __init__(self, n_envs: int, seed_start: int, lengths: list[int], successes: list[bool]) -> None:
        self.num_envs = int(n_envs)
        self.seed_start = int(seed_start)
        self.lengths = list(lengths)
        self.successes = list(successes)
        self.ep = [-1] * self.num_envs
        self.t = [0] * self.num_envs
        self.running = [False] * self.num_envs
        self.dr_configs: list[DRConfig] = []

    def _obs(self, i: int) -> np.ndarray:
        o = np.zeros(PRIVILEGED_OBS_SIZE, dtype=np.float32)
        o[0], o[1] = float(self.ep[i]), float(self.t[i])
        return o

    def env_method(self, name: str, *args: Any, indices: Any = None, **kwargs: Any) -> list[Any]:
        (i,) = indices
        if name == "set_dr_config":
            self.dr_configs.append(args[0])
            return [None]
        assert name == "reset" and kwargs["options"] == {"reset_stage": "ready"}
        self.ep[i] = int(kwargs["seed"]) - self.seed_start
        self.t[i] = 0
        self.running[i] = True
        return [(self._obs(i), {})]

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        assert np.asarray(actions).shape == (self.num_envs, 6)
        obs = np.full((self.num_envs, PRIVILEGED_OBS_SIZE), -1.0, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for i in range(self.num_envs):
            if not self.running[i]:
                continue
            self.t[i] += 1
            if self.t[i] >= self.lengths[self.ep[i]]:
                dones[i] = True
                infos[i] = {"is_success": bool(self.successes[self.ep[i]])}
                self.running[i] = False
            else:
                obs[i] = self._obs(i)
        return obs, np.zeros(self.num_envs, dtype=np.float32), dones, infos


class _ZeroPolicy:
    """Teacher / student stand-in: zero actions, identity ``policy.scale_action``."""

    def __init__(self) -> None:
        self.policy = self

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return np.zeros((np.asarray(obs).shape[0], 6), dtype=np.float32), None

    @staticmethod
    def scale_action(action: np.ndarray) -> np.ndarray:
        return np.asarray(action, dtype=np.float32)


def test_dagger_v2_polish_mix_keep_failed_and_cosine_lr(tmp_path: Path) -> None:
    import csv

    import torch.nn.functional as TF
    import yaml

    from pure_rl.distill import (
        DR_MIX_PROBS,
        DR_MODES,
        ROLLOUT_SEED_BASE,
        STD_ANCHOR_COEF,
        STD_ANCHOR_LOG_STD,
        DAggerDataset,
        clean_empty_grip_dr,
        collect_dagger_episodes,
        cosine_lr,
        phase_c_dr_for_config,
        run_distillation,
        sample_dr_config,
        train_student_actor,
    )

    assert DR_MODES == ("clean", "train_mix", "phase_c", "polish_mix")
    assert STD_ANCHOR_LOG_STD == -2.2

    # ---- (1) --config Phase C DR (config_polish.yaml) inside every DR mode.
    polish_dr = phase_c_dr_for_config(POLISH_CONFIG_PATH)
    assert polish_dr.vel_scale_range == (0.60, 1.00)
    assert polish_dr.joint_zero_bias_deg == 1.0
    assert polish_dr.empty_grip_prob == 0.30
    assert polish_dr.xy_bias_max_m == 0.0075 and polish_dr.friction_scale_range == (0.60, 1.40)
    assert phase_c_dr_for_config(None) == DRConfig.phase_c_ext()  # default config.yaml -> stock Phase C

    # Clean-EmptyGrip: nominal physics / sensing, empty-grip perturbation armed on every episode.
    ceg = clean_empty_grip_dr()
    assert ceg == DRConfig(enabled=True, empty_grip_prob=1.0) and ceg is not clean_empty_grip_dr()
    assert ceg.enabled and ceg.empty_grip_prob == 1.0
    assert (ceg.xy_bias_max_m, ceg.xy_jitter_std_m, ceg.yaw_bias_max_deg, ceg.joint_zero_bias_deg) == (0.0,) * 4
    assert ceg.friction_scale_range == ceg.mass_scale_range == ceg.vel_scale_range == (1.0, 1.0)
    assert ceg.latency_ms_range == (0.0, 0.0) and ceg.rigid_q5_aug_prob == 0.0

    expected_mix = {
        "polish_mix": {"clean": 0.25, "phase_b_std": 0.25, "phase_c_ext": 0.35, "clean_empty_grip": 0.15},
        "train_mix": {"clean": 0.40, "phase_b_std": 0.40, "phase_c_ext": 0.20, "clean_empty_grip": 0.0},
    }
    for mode, fracs in expected_mix.items():
        assert {k: v for k, v in DR_MIX_PROBS[mode]} == {k: v for k, v in fracs.items() if v > 0.0}
        assert sum(fracs.values()) == pytest.approx(1.0)
    n = 4000
    for mode, fracs in expected_mix.items():
        rng = np.random.default_rng(123)
        counts = {k: 0 for k in fracs}
        for _ in range(n):
            name, dr = sample_dr_config(rng, mode, polish_dr)
            counts[name] += 1
            if name == "phase_c_ext":
                assert dr == polish_dr and dr is not polish_dr  # fresh copy, no aliasing
                assert dr.vel_scale_range == (0.60, 1.00)
                assert dr.joint_zero_bias_deg == 1.0
                assert dr.empty_grip_prob == 0.30
            elif name == "phase_b_std":
                assert dr == DRConfig.phase_b_std()
            elif name == "clean_empty_grip":
                assert dr == DRConfig(enabled=True, empty_grip_prob=1.0)
            else:
                assert name == "clean" and not dr.enabled
        for k, p in fracs.items():
            assert abs(counts[k] / n - p) < 0.03, (mode, k, counts)
        if fracs["clean_empty_grip"] == 0.0:
            assert counts["clean_empty_grip"] == 0  # train_mix unchanged (no Clean-EmptyGrip)
    rng = np.random.default_rng(0)
    name, dr = sample_dr_config(rng, "phase_c", polish_dr)
    assert name == "phase_c_ext" and dr == polish_dr
    assert sample_dr_config(rng, "phase_c")[1] == DRConfig.phase_c_ext()  # no config -> stock Phase C
    assert not sample_dr_config(rng, "clean", polish_dr)[1].enabled
    with pytest.raises(ValueError):
        sample_dr_config(rng, "bogus", polish_dr)

    # ---- (2) keep_failed_steps: per-episode buffering, failed episodes truncated, no bleed.
    lengths = [8, 12, 3, 9]
    succ = [False, True, False, False]
    seed_start = ROLLOUT_SEED_BASE + 500
    for keep, expected_keep in ((5, [5, 12, 3, 5]), (0, [8, 12, 3, 9])):
        fake = _FakeDAggerVecEnv(2, seed_start, lengths, succ)
        ds = DAggerDataset(1000)
        roll = collect_dagger_episodes(
            vec_env=fake,
            teacher=_ZeroPolicy(),
            student=_ZeroPolicy(),
            n_episodes=4,
            beta=0.5,
            rng=np.random.default_rng(1),
            dr_mode="polish_mix",
            seed_start=seed_start,
            dataset=ds,
            keep_failed_steps=keep,
            phase_c_dr=polish_dr,
        )
        assert roll["episodes"] == 4 and roll["steps"] == sum(lengths)
        assert roll["success_episodes"] == 1 and roll["failed_episodes"] == 3
        assert sorted(roll["episode_lengths"]) == sorted(lengths)
        assert roll["steps_kept"] == sum(expected_keep) == ds.size
        assert roll["steps_dropped"] == sum(lengths) - sum(expected_keep)
        assert roll["steps_kept"] + roll["steps_dropped"] == roll["steps"]
        pairs = sorted((int(o[0]), int(o[1])) for o in ds.obs[: ds.size])
        expected = sorted((e, t) for e, k in enumerate(expected_keep) for t in range(k))
        assert pairs == expected  # FIRST k steps of each failed episode; every step of the success
        assert all(isinstance(d, DRConfig) for d in fake.dr_configs) and len(fake.dr_configs) == 4
        for d in fake.dr_configs:
            if d.empty_grip_prob > 0.0:
                assert d == polish_dr or d == DRConfig(enabled=True, empty_grip_prob=1.0)
    with pytest.raises(ValueError):  # sealed Seed 0..9 / non-rollout seeds refused
        collect_dagger_episodes(
            vec_env=_FakeDAggerVecEnv(1, 0, [3], [False]),
            teacher=_ZeroPolicy(),
            student=_ZeroPolicy(),
            n_episodes=1,
            beta=1.0,
            rng=np.random.default_rng(0),
            dr_mode="clean",
            seed_start=0,
            dataset=DAggerDataset(10),
        )

    # ---- (3) cosine lr schedule.
    lrs = [cosine_lr(k, 6, 3e-4, 3e-5) for k in range(6)]
    assert lrs[0] == pytest.approx(3e-4) and lrs[-1] == pytest.approx(3e-5)
    assert all(a > b for a, b in zip(lrs, lrs[1:]))  # strictly monotone anneal
    assert cosine_lr(1, 3, 3e-4, 3e-5) == pytest.approx(0.5 * (3e-4 + 3e-5))
    assert cosine_lr(0, 1, 3e-4, 3e-5) == 3e-4  # single iteration -> lr

    # ---- (4) actor loss == 0.5 MSE + 0.5 SmoothL1(beta=0.1) + log_std anchor (-2.2).
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    tenv = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    try:
        student = SAC(
            "MlpPolicy",
            env66,
            buffer_size=1000,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20901,
            verbose=0,
        )
        ds = DAggerDataset(64)  # stores the FULL 91D obs; the actor sees obs_91d[:, :66]
        assert ds.obs_91d.shape == (64, PRIVILEGED_OBS_SIZE) and ds.target_actions.shape == (64, 6)
        assert ds.obs is ds.obs_91d and ds.act is ds.target_actions  # zero-copy aliases
        rng_np = np.random.default_rng(3)
        obs91_np = rng_np.uniform(-1.0, 1.0, (16, PRIVILEGED_OBS_SIZE)).astype(np.float32)
        ds.add_batch(obs91_np, rng_np.uniform(-0.9, 0.9, (16, 6)).astype(np.float32))
        assert np.array_equal(ds.obs_66d[: ds.size], obs91_np[:, :OBSERVATION_SIZE])
        assert np.shares_memory(ds.obs_66d, ds.obs_91d)  # no duplicate 66D storage
        with pytest.raises(ValueError):  # a 66D batch is refused (no silent reshape)
            ds.add_batch(obs91_np[:, :OBSERVATION_SIZE], np.zeros((16, 6), dtype=np.float32))
        with torch.no_grad():
            obs_t = torch.as_tensor(ds.obs[: ds.size, :OBSERVATION_SIZE])
            act_t = torch.as_tensor(ds.act[: ds.size])
            mean, log_std, _ = student.policy.actor.get_action_dist_params(obs_t)
            pred = torch.tanh(mean)
            expected_loss = float(
                (
                    0.5 * TF.mse_loss(pred, act_t)
                    + 0.5 * TF.smooth_l1_loss(pred, act_t, beta=0.1)
                    + STD_ANCHOR_COEF * TF.mse_loss(log_std, torch.full_like(log_std, -2.2))
                ).item()
            )
        opt = torch.optim.Adam(student.policy.actor.parameters(), lr=1e-3)
        got = train_student_actor(
            student=student, optimizer=opt, dataset=ds, epochs=1, batch_size=64, generator_seed=0
        )
        assert got == pytest.approx(expected_loss, rel=1e-5)

        teacher = SAC(
            "MlpPolicy",
            tenv,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20902,
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "teacher_v2"))
        teacher_zip = tmp_path / "teacher_v2.zip"

        # ---- (5) end-to-end run_distillation: polish_mix + keep_failed_steps=5 + cosine lr.
        common: dict[str, Any] = dict(
            config_path=POLISH_CONFIG_PATH,
            iterations=3,
            episodes_per_iter=2,
            epochs_per_iter=1,
            batch_size=64,
            lr=3e-4,
            lr_end=3e-5,
            keep_failed_steps=5,
            dr_mode="polish_mix",
            eval_episodes=1,
            n_envs=1,
            eval_workers=1,
            max_steps=15,
            net_arch=[32, 32],
            device="cpu",
            seed=11,
            output_root=tmp_path,
            verbose=False,
        )
        for bad in ({"keep_failed_steps": -1}, {"lr_end": -1.0}, {"lr_end": float("nan")}, {"dr_mode": "bogus"}):
            with pytest.raises(ValueError):
                run_distillation(teacher_path=teacher_zip, run_name="dagger_v2_bad", **{**common, **bad})
            assert not (tmp_path / "dagger_v2_bad").exists()

        metrics = run_distillation(teacher_path=teacher_zip, run_name="dagger_v2", **common)
        out = tmp_path / "dagger_v2"
        with (out / "distill_history.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3
        for col in ("lr", "clean_rms_da", "stress_rms_da", "steps_kept", "steps_dropped"):
            assert col in rows[0], col
        assert [float(r["lr"]) for r in rows] == pytest.approx([3e-4, 0.5 * (3e-4 + 3e-5), 3e-5])
        for r in rows:
            float(r["clean_rms_da"]), float(r["stress_rms_da"])  # parseable floats
            kept, dropped, steps = int(r["steps_kept"]), int(r["steps_dropped"]), int(r["rollout_steps"])
            assert kept + dropped == steps and 0 < steps <= 2 * 15
            # 15 steps < the 21-step hold requirement: every rollout episode fails -> <= 5 kept each.
            assert float(r["rollout_success_rate"]) == 0.0
            assert 0 < kept <= 5 * int(r["episodes"])
        assert metrics["steps_kept_total"] == sum(int(r["steps_kept"]) for r in rows)
        assert metrics["steps_dropped_total"] == sum(int(r["steps_dropped"]) for r in rows)
        assert metrics["dataset_size"] == metrics["steps_kept_total"] and 0 < metrics["dataset_size"] <= 3 * 2 * 5
        run_cfg = yaml.safe_load((out / "run_config.yaml").read_text(encoding="utf-8"))["distillation"]
        assert run_cfg["keep_failed_steps"] == 5 and run_cfg["dr_mode"] == "polish_mix"
        assert run_cfg["lr_end"] == pytest.approx(3e-5) and run_cfg["max_steps"] == 15
        assert run_cfg["phase_c_dr"]["vel_scale_range"] == [0.60, 1.00]
        assert run_cfg["phase_c_dr"]["joint_zero_bias_deg"] == 1.0
        assert run_cfg["phase_c_dr"]["empty_grip_prob"] == 0.30
        assert run_cfg["teacher_obs_mode"] == "privileged" and run_cfg["teacher_obs_dim"] == 91
        assert metrics["teacher_obs_mode"] == "privileged" and metrics["teacher_obs_dim"] == 91

        # The 66D Student stays a plain SB3 SAC zip: SAC.load(..., env=env_66d, device="cpu").
        for name in ("policy_best.zip", "policy_final.zip"):
            loaded = SAC.load(str(out / name), env=env66, device="cpu", custom_objects=None)
            assert type(loaded) is SAC and type(loaded.policy).__module__.startswith("stable_baselines3.")
            assert loaded.environment_version == ENV_VERSION
            assert loaded.observation_space.shape == (OBSERVATION_SIZE,)
            obs, _ = env66.reset(seed=107)
            a, _ = loaded.predict(obs, deterministic=True)
            assert a.shape == (6,) and np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1.0)
            load_policy_cpu(out / name, env66)
    finally:
        env66.close()
        tenv.close()


# =============================================================================
# Joint Actor + 3-Critic distillation (91D teacher critic -> 66D student critic)
# =============================================================================
def _joint_sd_clone(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _joint_sd_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_dagger_joint_actor_and_critic_distill_gate1_compatible(tmp_path: Path) -> None:
    import json
    import math

    import yaml

    import pure_rl.distill as distill_mod
    from pure_rl.distill import CRITIC_METRIC_KEYS, DAggerDataset, distill_student_critic, run_distillation

    # ---- tiny 91D teacher: 3 critics, gamma=0.99, training seed >= 20000 (never Seed 0..9).
    tenv = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    try:
        teacher = SAC(
            "MlpPolicy",
            tenv,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            gamma=0.99,
            policy_kwargs={"net_arch": [32, 32], "n_critics": 3},
            device="cpu",
            seed=20951,
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "teacher_joint"))
    finally:
        tenv.close()
    teacher_zip = tmp_path / "teacher_joint.zip"
    teacher_gamma = float(teacher.gamma)
    assert teacher_gamma == pytest.approx(0.99)

    common: dict[str, Any] = dict(
        iterations=2,
        episodes_per_iter=2,
        epochs_per_iter=2,
        critic_epochs=2,
        batch_size=64,
        max_steps=15,
        eval_episodes=2,
        n_envs=1,
        eval_workers=1,
        net_arch=[32, 32],
        device="cpu",
        seed=20953,
        output_root=tmp_path,
        verbose=False,
    )
    for bad in ({"critic_epochs": -1}, {"critic_lr": 0.0}, {"critic_lr": float("nan")}, {"critic_lr_end": -1.0}):
        with pytest.raises(ValueError):
            run_distillation(teacher_path=teacher_zip, run_name="dagger_joint_bad", **{**common, **bad})
        assert not (tmp_path / "dagger_joint_bad").exists()

    run_name = "dagger_joint"
    out = tmp_path / run_name
    probe_obs = np.random.default_rng(20952).uniform(-1.0, 1.0, (8, OBSERVATION_SIZE)).astype(np.float32)
    snap: dict[str, Any] = {}
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        orig_distill = distill_mod.distill_student_critic

        def _snapshot_then_distill(*args: Any, **kwargs: Any) -> dict[str, float]:
            # policy_best.zip exactly as the DAgger loop saved it, BEFORE critic distillation.
            best_pre = SAC.load(str(out / "policy_best.zip"), env=env66, device="cpu")
            snap["best_actor"] = _joint_sd_clone(best_pre.policy.actor)
            snap["best_critic"] = _joint_sd_clone(best_pre.policy.critic)
            snap["best_pred"] = np.array(best_pre.predict(probe_obs, deterministic=True)[0], copy=True)
            student = kwargs["student"]
            snap["student_actor_before"] = _joint_sd_clone(student.policy.actor)
            res = orig_distill(*args, **kwargs)
            snap["student_actor_after"] = _joint_sd_clone(student.policy.actor)
            snap["student_critic_after"] = _joint_sd_clone(student.policy.critic)
            snap["result"] = dict(res)
            return res

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(distill_mod, "distill_student_critic", _snapshot_then_distill)
            metrics = run_distillation(teacher_path=teacher_zip, run_name=run_name, **common)
        assert "result" in snap  # critic distillation ran exactly through the public function

        # ---- metrics: finite critic summary (metrics dict, metrics.json, run_config.yaml).
        assert metrics["critic_epochs"] == 2
        for key in CRITIC_METRIC_KEYS:
            assert isinstance(metrics[key], float) and math.isfinite(metrics[key]), key
            assert metrics[key] == snap["result"][key], key
        assert metrics["critic_distill_loss"] >= 0.0 and metrics["critic_rmse"] >= 0.0
        assert metrics["critic_q_gap_rand"] == pytest.approx(
            metrics["critic_q_mean_teacher"] - metrics["critic_q_mean_rand"]
        )
        assert sorted(metrics["critic_applied_to"]) == ["policy_best.zip", "policy_final.zip"]
        mjson = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        run_cfg = yaml.safe_load((out / "run_config.yaml").read_text(encoding="utf-8"))["distillation"]
        for blob in (mjson, run_cfg):
            assert blob["critic_epochs"] == 2
            for key in CRITIC_METRIC_KEYS:
                assert blob[key] == pytest.approx(metrics[key]), key
        assert run_cfg["critic_lr"] == pytest.approx(3e-4) and run_cfg["critic_lr_end"] == pytest.approx(3e-5)

        # ---- the critic distillation never touched the in-memory (final) actor.
        assert _joint_sd_equal(snap["student_actor_before"], snap["student_actor_after"])

        # ---- both zips: plain SAC, CPU load (custom_objects=None), distilled critic == critic_target.
        loaded: dict[str, SAC] = {}
        for name in ("policy_best.zip", "policy_final.zip"):
            model = SAC.load(str(out / name), env=env66, device="cpu", custom_objects=None)
            assert type(model) is SAC and type(model.policy).__module__.startswith("stable_baselines3.")
            assert model.environment_version == ENV_VERSION
            assert model.observation_space.shape == (OBSERVATION_SIZE,)
            assert model.gamma == pytest.approx(teacher_gamma)
            assert model.policy.critic.n_critics == 3
            crit = list(model.policy.critic.parameters())
            crit_t = list(model.policy.critic_target.parameters())
            assert len(crit) == len(crit_t) > 0
            assert all(torch.equal(a, b) for a, b in zip(crit, crit_t)), name
            assert _joint_sd_equal(_joint_sd_clone(model.policy.critic), snap["student_critic_after"]), name
            a, _ = model.predict(probe_obs[0], deterministic=True)
            assert a.shape == (6,) and np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1.0)
            load_policy_cpu(out / name, env66)  # version-checked deploy loader
            loaded[name] = model
        assert G.gate1_portability(out / "policy_final.zip", env66).criteria[1].passed is True

        # policy_final.zip carries the final in-memory actor.
        assert _joint_sd_equal(_joint_sd_clone(loaded["policy_final.zip"].policy.actor), snap["student_actor_after"])
        # policy_best.zip keeps its WINNING-iteration actor 100% bit-identically (only critic changed).
        best = loaded["policy_best.zip"]
        assert _joint_sd_equal(_joint_sd_clone(best.policy.actor), snap["best_actor"])
        assert np.array_equal(best.predict(probe_obs, deterministic=True)[0], snap["best_pred"])
        assert not _joint_sd_equal(_joint_sd_clone(best.policy.critic), snap["best_critic"])

        # ---- direct distill_student_critic on a loaded policy_best.zip: actor bit-identical,
        #      critic trained, critic_target synced, gamma copied from the teacher.
        teacher2, t2_mode, t2_dim = distill_mod.load_teacher(teacher_zip, "cpu")
        assert (t2_mode, t2_dim) == ("privileged", PRIVILEGED_OBS_SIZE)
        teacher2.gamma = 0.985
        best2 = SAC.load(str(out / "policy_best.zip"), env=env66, device="cpu")
        actor_before = _joint_sd_clone(best2.policy.actor)
        critic_before = _joint_sd_clone(best2.policy.critic)
        pred_before = np.array(best2.predict(probe_obs, deterministic=True)[0], copy=True)
        rng = np.random.default_rng(20954)
        ds = DAggerDataset(256)
        obs91 = rng.uniform(-1.0, 1.0, (40, PRIVILEGED_OBS_SIZE)).astype(np.float32)
        acts = np.asarray(teacher2.policy.scale_action(teacher2.predict(obs91, deterministic=True)[0]), np.float32)
        ds.add_batch(obs91, acts)
        assert ds.size == 40 and np.array_equal(ds.obs_66d[: ds.size], obs91[:, :OBSERVATION_SIZE])
        res = distill_student_critic(best2, teacher2, ds, 3, 16, lr=3e-4, lr_end=3e-5, seed=20955)
        for key in CRITIC_METRIC_KEYS:
            assert isinstance(res[key], float) and math.isfinite(res[key]), key
        assert res["critic_distill_loss"] >= 0.0 and res["critic_rmse"] >= 0.0
        assert res["critic_eval_rows"] == 40
        assert _joint_sd_equal(_joint_sd_clone(best2.policy.actor), actor_before)
        assert np.array_equal(best2.predict(probe_obs, deterministic=True)[0], pred_before)
        assert not _joint_sd_equal(_joint_sd_clone(best2.policy.critic), critic_before)
        assert all(
            torch.equal(a, b)
            for a, b in zip(best2.policy.critic.parameters(), best2.policy.critic_target.parameters())
        )
        assert best2.gamma == pytest.approx(0.985) and not best2.policy.critic.training
        # Deterministic for a fixed seed.
        best3 = SAC.load(str(out / "policy_best.zip"), env=env66, device="cpu")
        res3 = distill_student_critic(best3, teacher2, ds, 3, 16, lr=3e-4, lr_end=3e-5, seed=20955)
        assert all(res3[k] == res[k] for k in CRITIC_METRIC_KEYS)
        assert _joint_sd_equal(_joint_sd_clone(best3.policy.critic), _joint_sd_clone(best2.policy.critic))
        for bad_kwargs in ({"epochs": 0}, {"lr": 0.0}, {"lr_end": -1.0}):
            with pytest.raises(ValueError):
                distill_student_critic(best3, teacher2, ds, **{"epochs": 1, "batch_size": 16, **bad_kwargs})
        with pytest.raises(ValueError):  # empty dataset
            distill_student_critic(best3, teacher2, DAggerDataset(8), 1, 16)
    finally:
        env66.close()


# =============================================================================
# Stage B-3 zero-forgetting resume: init ent coef / target entropy / critic-freeze lr / warm-up
# =============================================================================
def test_resume_zero_forgetting_ent_target_critic_freeze_lr_and_warmup(tmp_path: Path) -> None:
    import math
    import warnings

    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv

    from pure_rl.train import _make_constant_lr_schedule, collect_policy_warmup, warmup_det_count

    # ---- (0) standard, non-deprecated SB3 constant schedule + det/stoch env split.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        sched = _make_constant_lr_schedule(3e-4)
    assert float(sched(1.0)) == pytest.approx(3e-4) and float(sched(0.0)) == pytest.approx(3e-4)
    assert warmup_det_count(2, 0.5) == 1 and warmup_det_count(48, 0.5) == 24
    assert warmup_det_count(2, 0.01) == 1 and warmup_det_count(2, 0.99) == 1  # both groups non-empty
    assert warmup_det_count(4, 0.0) == 0 and warmup_det_count(4, 1.0) == 4
    assert warmup_det_count(4, 7.0) == 4 and warmup_det_count(4, -1.0) == 0  # clamped to [0, 1]
    with pytest.raises(ValueError):
        ActorFreezeCallback(5, critic_freeze_lr=0.0)

    env = PureRLPickPlace10HzEnv(eval_mode=True)
    vec = DummyVecEnv([lambda: PureRLPickPlace10HzEnv(eval_mode=True), lambda: PureRLPickPlace10HzEnv(eval_mode=True)])
    try:
        src = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=8,
            buffer_size=1000,
            learning_starts=10,
            ent_coef="auto_0.2",  # DAgger-like 0.2 init so the 0.01 reset is actually exercised
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20411,  # never a sealed Seed 0..9
            verbose=0,
        )
        src.environment_version = ENV_VERSION
        src.save(str(tmp_path / "b2_like"))

        resumed = SAC.load(str(tmp_path / "b2_like.zip"), env=vec, device="cpu")
        assert resumed.n_envs == 2
        resumed.set_random_seed(20555)  # DEV/training-range reset seeds only
        assert float(torch.exp(resumed.log_ent_coef.detach()).item()) == pytest.approx(0.2, abs=1e-6)
        # Stale Adam momentum on the ent-coef optimizer (as in a long-trained checkpoint).
        resumed.ent_coef_optimizer.zero_grad()
        resumed.log_ent_coef.sum().backward()
        resumed.ent_coef_optimizer.step()
        assert len(resumed.ent_coef_optimizer.state) > 0

        # ---- (1) init_ent_coef / target_entropy overrides.
        for bad in ({"init_ent_coef": 0.0}, {"init_ent_coef": -1.0}, {"target_entropy": float("nan")}):
            with pytest.raises(ValueError):
                apply_resume_overrides(resumed, learning_rate=3e-5, batch_size=8, gradient_steps=1, buffer_size=2000, **bad)
        summary = apply_resume_overrides(
            resumed,
            learning_rate=3e-5,
            batch_size=8,
            gradient_steps=1,
            buffer_size=2000,
            train_freq=1,
            learning_starts=0,
            init_ent_coef=0.01,
            target_entropy=-5.0,
        )
        assert float(torch.exp(resumed.log_ent_coef.detach()).item()) == pytest.approx(0.01, rel=1e-6)
        assert float(resumed.log_ent_coef.detach().item()) == pytest.approx(math.log(0.01))
        assert len(resumed.ent_coef_optimizer.state) == 0  # stale Adam state cleared
        assert resumed.target_entropy == -5.0 and isinstance(resumed.target_entropy, float)
        assert summary["init_ent_coef_applied"] is True
        assert summary["prev_ent_coef"] == pytest.approx(0.2, rel=1e-2)
        assert summary["ent_coef"] == pytest.approx(0.01, rel=1e-6)
        assert summary["prev_target_entropy"] == pytest.approx(-6.0)  # SB3 "auto" = -dim(A)
        assert summary["target_entropy"] == -5.0
        assert all(lr == pytest.approx(3e-5) for lr in _opt_lrs(resumed))
        assert resumed.learning_starts == 0

        # ---- (2) mixed deterministic / stochastic warm-up on a 2-env VecEnv.
        calls: list[tuple[int, bool]] = []
        orig_predict = resumed.predict

        def _recording_predict(observation, state=None, episode_start=None, deterministic=False):
            calls.append((int(np.asarray(observation).shape[0]), bool(deterministic)))
            return orig_predict(observation, state=state, episode_start=episode_start, deterministic=deterministic)

        resumed.learning_starts = 5000
        resumed.predict = _recording_predict  # instance attribute shadows SAC.predict (removed below)
        try:
            collected = collect_policy_warmup(resumed, 20, det_frac=0.5)
        finally:
            del resumed.predict
        assert "predict" not in vars(resumed)
        assert collected == 20
        assert resumed.replay_buffer.size() * resumed.n_envs == 20
        assert resumed.learning_starts == 0
        assert calls == [(1, True), (1, False)] * 10  # env 0 deterministic, env 1 stochastic

        # ---- (3) real learn(): actor bit-frozen while critics train at critic_freeze_lr = 3e-4.
        actor_before = _actor_params(resumed)
        critic_before = [p.detach().clone() for p in resumed.policy.critic.parameters()]
        F = 12
        fcb = ActorFreezeCallback(F, critic_freeze_lr=3e-4)

        class _ProbeBeforeFreezeCb(BaseCallback):
            """Runs BEFORE ``fcb`` each step: sees exactly what the previous ``SAC.train()`` left."""

            def __init__(self) -> None:
                super().__init__()
                self.records: list[dict[str, Any]] = []

            def _on_step(self) -> bool:
                m = self.model
                self.records.append(
                    {
                        "t": int(self.num_timesteps),
                        "frozen": bool(fcb.frozen),  # state during the previous train() call
                        "n_updates": int(m._n_updates),
                        "model_lr": float(m.learning_rate),
                        "sched_lr": float(m.lr_schedule(m._current_progress_remaining)),
                        "critic_lr": float(m.policy.critic.optimizer.param_groups[0]["lr"]),
                        "ent_lr": float(m.ent_coef_optimizer.param_groups[0]["lr"]),
                        "actor_same": all(
                            torch.equal(a, b.detach()) for a, b in zip(actor_before, m.policy.actor.parameters())
                        ),
                        "critic_same": all(
                            torch.equal(a, b.detach()) for a, b in zip(critic_before, m.policy.critic.parameters())
                        ),
                    }
                )
                return True

        probe = _ProbeBeforeFreezeCb()
        resumed.learn(total_timesteps=24, callback=CallbackList([probe, fcb]), reset_num_timesteps=True)

        frozen = [r for r in probe.records if r["frozen"]]
        thawed = [r for r in probe.records if not r["frozen"]]
        assert [r["t"] for r in frozen] == [2, 4, 6, 8, 10, 12]
        assert thawed and thawed[0]["t"] == F + 2
        assert fcb.unfrozen_at == F and not fcb.frozen
        trained_frozen = [r for r in frozen if r["n_updates"] > 0]
        assert len(trained_frozen) >= 3
        for r in frozen:
            assert r["actor_same"], r["t"]  # 100% bit-identical actor while frozen
        for r in trained_frozen:
            # AFTER real SAC.train() (which re-applies lr_schedule to every optimizer):
            assert r["critic_lr"] == pytest.approx(3e-4)
            assert r["ent_lr"] == pytest.approx(3e-4)
            assert r["model_lr"] == pytest.approx(3e-4) and r["sched_lr"] == pytest.approx(3e-4)
        assert any(not r["critic_same"] for r in trained_frozen)  # critics DO train while frozen
        for r in thawed:
            assert r["model_lr"] == pytest.approx(3e-5) and r["sched_lr"] == pytest.approx(3e-5)
            assert r["critic_lr"] == pytest.approx(3e-5)
        assert resumed._n_updates > max(r["n_updates"] for r in frozen)
        # After unfreezing the actor trains again at the base lr.
        assert not all(torch.equal(a, b.detach()) for a, b in zip(actor_before, resumed.policy.actor.parameters()))
        assert all(p.requires_grad for p in resumed.policy.actor.parameters())
        assert float(resumed.learning_rate) == pytest.approx(3e-5)
        assert float(resumed.lr_schedule(1.0)) == pytest.approx(3e-5)
        assert float(resumed.lr_schedule(0.0)) == pytest.approx(3e-5)
        assert all(float(g["lr"]) == pytest.approx(3e-5) for g in resumed.policy.actor.optimizer.param_groups)
        assert all(float(g["lr"]) == pytest.approx(3e-5) for g in resumed.policy.critic.optimizer.param_groups)
        assert all(lr == pytest.approx(3e-5) for lr in _opt_lrs(resumed))
        assert resumed.target_entropy == -5.0

        # ---- (4) saved artifact: plain SAC zip, CPU load with custom_objects=None.
        resumed.save(str(tmp_path / "b3_polished"))
        zip_path = tmp_path / "b3_polished.zip"
        reloaded = SAC.load(str(zip_path), env=vec, device="cpu", custom_objects=None)
        assert type(reloaded) is SAC and type(reloaded.policy).__module__.startswith("stable_baselines3.")
        assert reloaded.environment_version == ENV_VERSION
        assert float(reloaded.learning_rate) == pytest.approx(3e-5)
        assert float(reloaded.lr_schedule(0.5)) == pytest.approx(3e-5)
        assert float(reloaded.target_entropy) == -5.0
        assert all(lr == pytest.approx(3e-5) for lr in _opt_lrs(reloaded))
        assert float(torch.exp(reloaded.log_ent_coef.detach()).item()) == pytest.approx(
            float(torch.exp(resumed.log_ent_coef.detach()).item())
        )
        loaded_v = load_policy_cpu(zip_path, env)  # version-checked single-env deploy loader
        obs, _ = env.reset(seed=112)
        a1, _ = resumed.predict(obs, deterministic=True)
        a2, _ = reloaded.predict(obs, deterministic=True)
        a3, _ = loaded_v.predict(obs, deterministic=True)
        assert np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
    finally:
        vec.close()
        env.close()


# =============================================================================
# Urgent fix: ActorFreezeCallback locks log_ent_coef (exact 0.0 drift) + EntropyFloorCallback ceiling
# =============================================================================
def test_actor_freeze_locks_ent_coef_and_max_ent_coef_clamp(tmp_path: Path) -> None:
    import math
    import warnings

    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv

    from pure_rl.train import EntropyFloorCallback, collect_policy_warmup

    # ---- (0) max_ent_coef validation (None = floor only, the default config.yaml behaviour).
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            EntropyFloorCallback(min_ent_coef=0.008, min_ent_coef_final=0.003, max_ent_coef=bad)
    with pytest.raises(ValueError):  # ceiling below the floor
        EntropyFloorCallback(min_ent_coef=0.008, min_ent_coef_final=0.003, max_ent_coef=0.005)
    assert EntropyFloorCallback(min_ent_coef=0.008, min_ent_coef_final=0.003).max_ent_coef is None
    assert EntropyFloorCallback(min_ent_coef=0.008, min_ent_coef_final=0.003, max_ent_coef=0.05).max_ent_coef == 0.05

    env = PureRLPickPlace10HzEnv(eval_mode=True)
    vec = DummyVecEnv([lambda: PureRLPickPlace10HzEnv(eval_mode=True), lambda: PureRLPickPlace10HzEnv(eval_mode=True)])
    try:
        src = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=8,
            buffer_size=1000,
            learning_starts=10,
            ent_coef="auto_0.2",
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20611,  # never a sealed Seed 0..9
            verbose=0,
        )
        # DAgger-like low-entropy actor: state-independent log_std = -2.2.
        with torch.no_grad():
            src.policy.actor.log_std.weight.zero_()
            src.policy.actor.log_std.bias.fill_(-2.2)
        src.environment_version = ENV_VERSION
        src.save(str(tmp_path / "dagger_like"))

        model = SAC.load(str(tmp_path / "dagger_like.zip"), env=vec, device="cpu")
        model.set_random_seed(20655)  # DEV/training-range reset seeds only
        apply_resume_overrides(
            model,
            learning_rate=1e-3,  # base lr after unfreeze: ent_coef visibly moves within a few updates
            batch_size=8,
            gradient_steps=4,
            buffer_size=2000,
            train_freq=1,
            learning_starts=0,
            init_ent_coef=0.01,
            target_entropy=-2.0,
        )
        assert model.gradient_steps == 4 and model.target_entropy == -2.0
        log0 = float(model.log_ent_coef.detach().item())
        assert math.exp(log0) == pytest.approx(0.01, rel=1e-6)
        collect_policy_warmup(model, 16, det_frac=0.5)

        # The squashed policy entropy is far below target_entropy = -2.0, so SAC's ent-coef loss
        # strongly pushes ent_coef UP on every unfrozen gradient step.
        with torch.no_grad():
            _, log_prob = model.policy.actor.action_log_prob(model.replay_buffer.sample(64).observations)
        assert float((-log_prob).mean().item()) < -2.0 - 1.0

        actor_before = [p.detach().clone() for p in model.policy.actor.parameters()]
        critic_before = [p.detach().clone() for p in model.policy.critic.parameters()]
        F = 12
        fcb = ActorFreezeCallback(F, critic_freeze_lr=3e-4)
        floor_cb = EntropyFloorCallback(
            min_ent_coef=0.005, min_ent_coef_final=0.005, max_ent_coef=0.05, log_interval_steps=1
        )

        class _Probe(BaseCallback):
            def __init__(self) -> None:
                super().__init__()
                self.records: list[dict[str, Any]] = []

            def _on_step(self) -> bool:
                m = self.model
                opt = m.ent_coef_optimizer
                self.records.append(
                    {
                        "t": int(self.num_timesteps),
                        "frozen": bool(fcb.frozen),
                        "hooked": fcb._ent_grad_hook is not None,
                        "n_updates": int(m._n_updates),
                        "log_ent": float(m.log_ent_coef.detach().item()),
                        "requires_grad": bool(m.log_ent_coef.requires_grad),
                        "adam_m_zero": all(
                            int(torch.count_nonzero(s["exp_avg"]).item()) == 0
                            for s in opt.state.values()
                            if "exp_avg" in s
                        ),
                        "critic_lr": float(m.policy.critic.optimizer.param_groups[0]["lr"]),
                        "actor_same": all(
                            torch.equal(a, b.detach()) for a, b in zip(actor_before, m.policy.actor.parameters())
                        ),
                        "critic_same": all(
                            torch.equal(a, b.detach()) for a, b in zip(critic_before, m.policy.critic.parameters())
                        ),
                    }
                )
                return True

        class _MidFreezeSaveCb(BaseCallback):
            """Checkpoint while the zero-grad hook is installed (as PeriodicCheckpointCallback would)."""

            def __init__(self) -> None:
                super().__init__()
                self.saved = False
                self.hook_warnings: list[str] = []

            def _on_step(self) -> bool:
                if not self.saved and fcb.frozen and self.num_timesteps >= 6:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        self.model.save(str(tmp_path / "mid_freeze"))
                    self.hook_warnings = [str(w.message) for w in caught if "hook" in str(w.message).lower()]
                    self.saved = True
                return True

        before = _Probe()  # sees exactly what the previous real SAC.train() left
        after = _Probe()  # sees the state after the freeze hold + floor / ceiling clamp
        mid_save = _MidFreezeSaveCb()
        # A RuntimeError from ent_coef_loss.backward() (e.g. requires_grad=False) would fail learn() here.
        model.learn(
            total_timesteps=24,
            callback=CallbackList([before, fcb, mid_save, floor_cb, after]),
            reset_num_timesteps=True,
        )

        # ---- (1) freeze window: exact 0.0 ent-coef drift after every real SAC.train() (4 grad steps each).
        frozen_before = [r for r in before.records if r["frozen"]]
        assert [r["t"] for r in frozen_before] == [2, 4, 6, 8, 10, 12]
        trained_frozen = [r for r in frozen_before if r["n_updates"] > 0]
        assert len(trained_frozen) >= 3
        assert max(r["n_updates"] for r in trained_frozen) >= 4 * len(trained_frozen)
        for r in frozen_before + [r for r in after.records if r["frozen"]]:
            assert r["log_ent"] == log0, r  # bit-identical, not merely close
            assert math.exp(r["log_ent"]) == pytest.approx(0.01, abs=1e-9)
            assert r["hooked"] and r["requires_grad"], r
            assert r["actor_same"], r["t"]  # actor bit-frozen
        for r in trained_frozen:
            assert r["adam_m_zero"], r  # zero-grad hook -> Adam first moment stays exactly 0
            assert r["critic_lr"] == pytest.approx(3e-4)
        assert any(not r["critic_same"] for r in trained_frozen)  # critics DO train at critic_freeze_lr

        # ---- (2) after unfreeze: hook gone, ent_coef moves again (UP) but never above max_ent_coef.
        assert fcb.unfrozen_at == F and not fcb.frozen
        assert fcb._ent_grad_hook is None and fcb._frozen_log_ent_coef is None
        assert not model.log_ent_coef._backward_hooks  # no leftover hook on the live tensor
        assert model.log_ent_coef.requires_grad
        thawed_before = [r for r in before.records if not r["frozen"]]
        assert thawed_before and thawed_before[0]["t"] == F + 2
        assert all(not r["hooked"] for r in thawed_before)
        assert thawed_before[-1]["log_ent"] > log0  # ent_coef is allowed to move again
        assert float(model.log_ent_coef.detach().item()) > math.log(0.01)
        for r in after.records:
            assert math.exp(r["log_ent"]) <= 0.05 + 1e-6, r
        assert math.exp(float(model.log_ent_coef.detach().item())) <= 0.05 + 1e-6
        assert not all(torch.equal(a, b.detach()) for a, b in zip(actor_before, model.policy.actor.parameters()))
        assert all(float(g["lr"]) == pytest.approx(1e-3) for g in model.ent_coef_optimizer.param_groups)

        # ---- (3) the ceiling actually binds: ent_coef 0.2 (> 0.05) and still pushed UP by target -2.0.
        with torch.no_grad():
            model.log_ent_coef.fill_(math.log(0.2))
        model.ent_coef_optimizer.state.clear()
        ceil_cb = EntropyFloorCallback(
            min_ent_coef=0.005, min_ent_coef_final=0.005, max_ent_coef=0.05, log_interval_steps=1
        )
        ceil_probe = _Probe()
        model.learn(total_timesteps=8, callback=CallbackList([ceil_cb, ceil_probe]), reset_num_timesteps=True)
        assert ceil_probe.records and model._n_updates > 0
        for r in ceil_probe.records:
            assert math.exp(r["log_ent"]) <= 0.05 + 1e-6, r
            assert math.exp(r["log_ent"]) == pytest.approx(0.05, rel=1e-5), r
        final_ent = math.exp(float(model.log_ent_coef.detach().item()))
        assert final_ent <= 0.05 + 1e-6 and final_ent == pytest.approx(0.05, rel=1e-5)  # _on_training_end clamp

        # Logged ceiling (train/ent_coef_ceil) on a manual callback step.
        model.set_logger(Logger(folder=None, output_formats=[]))
        log_cb = EntropyFloorCallback(
            min_ent_coef=0.005, min_ent_coef_final=0.005, max_ent_coef=0.05, log_interval_steps=1
        )
        log_cb.init_callback(model)
        with torch.no_grad():
            model.log_ent_coef.fill_(math.log(0.3))
        log_cb.on_step()
        assert model.logger.name_to_value["train/ent_coef_ceil"] == pytest.approx(0.05)
        assert model.logger.name_to_value["train/ent_coef_floor"] == pytest.approx(0.005)
        assert model.logger.name_to_value["train/ent_coef_current"] == pytest.approx(0.05, rel=1e-5)

        # ---- (4) saved artifacts: plain SAC zip, CPU load with custom_objects=None, no hooks.
        assert mid_save.saved and mid_save.hook_warnings == []
        mid = SAC.load(str(tmp_path / "mid_freeze.zip"), env=env, device="cpu", custom_objects=None)
        assert type(mid) is SAC and math.exp(float(mid.log_ent_coef.detach().item())) == pytest.approx(0.01, rel=1e-6)
        assert not mid.log_ent_coef._backward_hooks

        model.save(str(tmp_path / "ent_locked"))
        zip_path = tmp_path / "ent_locked.zip"
        reloaded = SAC.load(str(zip_path), env=env, device="cpu", custom_objects=None)
        assert type(reloaded) is SAC and type(reloaded.policy).__module__.startswith("stable_baselines3.")
        assert reloaded.environment_version == ENV_VERSION
        assert float(reloaded.target_entropy) == -2.0
        assert not reloaded.log_ent_coef._backward_hooks
        assert float(torch.exp(reloaded.log_ent_coef.detach()).item()) == pytest.approx(
            float(torch.exp(model.log_ent_coef.detach()).item())
        )
        loaded_v = load_policy_cpu(zip_path, env)  # version-checked single-env deploy loader
        obs, _ = env.reset(seed=113)
        a1, _ = model.predict(obs, deterministic=True)
        a2, _ = reloaded.predict(obs, deterministic=True)
        a3, _ = loaded_v.predict(obs, deterministic=True)
        assert np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
    finally:
        vec.close()
        env.close()


# =============================================================================
# ActorAnchorCallback (decaying anchor to the start-of-learn actor) + --gamma resume override
# =============================================================================
def test_actor_anchor_callback_and_gamma_override(tmp_path: Path) -> None:
    import copy
    import math
    import zipfile

    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv

    from pure_rl.train import collect_policy_warmup

    # ---- (0) constructor validation.
    for bad in (
        {"anchor_steps": -1},
        {"anchor_steps": 8, "anchor_lr": 0.0},
        {"anchor_steps": 8, "anchor_lr": float("nan")},
        {"anchor_steps": 8, "anchor_updates": 0},
        {"anchor_steps": 8, "log_std_coef": -0.1},
        {"anchor_steps": 8, "batch_size": 0},
    ):
        with pytest.raises(ValueError):
            ActorAnchorCallback(**bad)
    assert ActorAnchorCallback(0).ref_actor is None  # anchor_steps=0 -> disabled no-op

    def _make_vec() -> DummyVecEnv:
        return DummyVecEnv(
            [lambda: PureRLPickPlace10HzEnv(eval_mode=True), lambda: PureRLPickPlace10HzEnv(eval_mode=True)]
        )

    def _snapshot(module: Any) -> list[torch.Tensor]:
        return [p.detach().clone() for p in module.parameters()]

    def _same(snap: list[torch.Tensor], module: Any) -> bool:
        params = list(module.parameters())
        return len(snap) == len(params) and all(torch.equal(a, b.detach()) for a, b in zip(snap, params))

    def _drift(actor: Any, ref: Any, obs: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            mean, _, _ = actor.get_action_dist_params(obs)
            ref_mean, _, _ = ref.get_action_dist_params(obs)
            d = (torch.tanh(mean) - torch.tanh(ref_mean)).abs()
        return float(d.mean().item()), float(d.max().item())

    def _no_anchor_attrs(m: SAC) -> None:
        for name in ("ref_actor", "anchor_opt"):
            assert not hasattr(m, name) and name not in vars(m), name
            assert not hasattr(m.policy, name) and name not in vars(m.policy), name
        children = {n for n, _ in m.policy.named_children()}
        assert not any("ref" in n or "anchor" in n for n in children), children
        assert not any("ref_actor" in k or "anchor" in k for k in m.policy.state_dict()), "extra policy state"

    env = PureRLPickPlace10HzEnv(eval_mode=True)
    vecs: list[DummyVecEnv] = []
    try:
        src = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=8,
            buffer_size=1000,
            learning_starts=10,
            ent_coef="auto_0.05",
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20711,  # never a sealed Seed 0..9
            verbose=0,
        )
        src.environment_version = ENV_VERSION
        assert src.gamma == pytest.approx(0.99)
        src.save(str(tmp_path / "anchor_src"))
        src_zip = tmp_path / "anchor_src.zip"

        def _resume(lr: float, gradient_steps: int, batch_size: int, seed: int) -> tuple[SAC, dict[str, Any]]:
            vec = _make_vec()
            vecs.append(vec)
            m = SAC.load(str(src_zip), env=vec, device="cpu")
            m.set_random_seed(seed)  # DEV/training-range reset seeds only
            summ = apply_resume_overrides(
                m,
                learning_rate=lr,
                batch_size=batch_size,
                gradient_steps=gradient_steps,
                buffer_size=2000,
                train_freq=1,
                learning_starts=0,
                gamma=0.98,
            )
            return m, summ

        # ---- (1a) gamma override validation; None keeps the checkpoint's gamma.
        plain = SAC.load(str(src_zip), env=env, device="cpu")
        for bad_gamma in (0.0, -0.5, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                apply_resume_overrides(
                    plain, learning_rate=1e-4, batch_size=8, gradient_steps=1, buffer_size=2000, gamma=bad_gamma
                )
        assert plain.gamma == pytest.approx(0.99)  # rejected before any mutation
        keep = apply_resume_overrides(plain, learning_rate=1e-4, batch_size=8, gradient_steps=1, buffer_size=2000)
        assert plain.gamma == pytest.approx(0.99) and keep["gamma"] == pytest.approx(0.99)
        assert keep["gamma_override_applied"] is False
        one = apply_resume_overrides(
            plain, learning_rate=1e-4, batch_size=8, gradient_steps=1, buffer_size=2000, gamma=1.0
        )
        assert plain.gamma == 1.0 and one["gamma"] == 1.0 and one["prev_gamma"] == pytest.approx(0.99)

        model, summary = _resume(lr=3e-4, gradient_steps=2, batch_size=8, seed=20755)
        assert isinstance(model.gamma, float) and model.gamma == pytest.approx(0.98)
        assert summary["prev_gamma"] == pytest.approx(0.99) and summary["gamma"] == pytest.approx(0.98)
        assert summary["gamma_override_applied"] is True
        collect_policy_warmup(model, 16, det_frac=0.5)
        assert model.replay_buffer.size() * model.n_envs == 16

        # ---- (2) real learn(): ActorFreezeCallback BEFORE ActorAnchorCallback.
        actor_before = _snapshot(model.policy.actor)
        F_STEPS, A_STEPS, UPD = 16, 32, 4
        fcb = ActorFreezeCallback(F_STEPS, critic_freeze_lr=1e-4)
        anchor_cb = ActorAnchorCallback(
            anchor_steps=A_STEPS, anchor_lr=5e-4, anchor_updates=UPD, batch_size=8, log_interval=1
        )

        class _AnchorProbe(BaseCallback):
            """Runs AFTER ``fcb`` and ``anchor_cb`` in the same callback step."""

            def __init__(self) -> None:
                super().__init__()
                self.records: list[dict[str, Any]] = []

            def _on_step(self) -> bool:
                values = self.model.logger.name_to_value
                self.records.append(
                    {
                        "t": int(self.num_timesteps),
                        "frozen": bool(fcb.frozen),
                        "decay_start": anchor_cb._decay_start_step,
                        "updates": int(anchor_cb._total_anchor_updates),
                        "lam": float(anchor_cb._last_lambda),
                        "loss": anchor_cb._last_loss,
                        "logged_lam": values.get("train/anchor_lambda"),
                        "actor_same": _same(actor_before, self.model.policy.actor),
                    }
                )
                return True

        probe = _AnchorProbe()
        model.learn(total_timesteps=64, callback=CallbackList([fcb, anchor_cb, probe]), reset_num_timesteps=True)

        assert [r["t"] for r in probe.records] == list(range(2, 66, 2))
        assert fcb.unfrozen_at == F_STEPS and not fcb.frozen
        # Snapshot: frozen eval-mode copy of the start-of-learn actor, never trained.
        assert anchor_cb.ref_actor is not None and anchor_cb.anchor_opt is not None
        assert anchor_cb.ref_actor is not model.policy.actor and not anchor_cb.ref_actor.training
        assert all(not p.requires_grad for p in anchor_cb.ref_actor.parameters())
        assert _same(actor_before, anchor_cb.ref_actor)
        assert anchor_cb.anchor_opt is not model.policy.actor.optimizer

        frozen_recs = [r for r in probe.records if r["t"] < F_STEPS]
        assert [r["t"] for r in frozen_recs] == [2, 4, 6, 8, 10, 12, 14]
        for r in frozen_recs:  # anchor completely inactive while the actor is frozen
            assert r["frozen"] and r["decay_start"] is None and r["updates"] == 0, r
            assert r["loss"] is None and r["lam"] == 1.0 and r["logged_lam"] is None, r
            assert r["actor_same"], r  # actor stays bit-frozen (no anchor step either)
        thawed_recs = [r for r in probe.records if r["t"] >= F_STEPS]
        for r in thawed_recs:
            t = r["t"]
            assert not r["frozen"] and r["decay_start"] == F_STEPS, r
            assert r["lam"] == pytest.approx(max(0.0, 1.0 - (t - F_STEPS) / A_STEPS)), r
            assert r["logged_lam"] == pytest.approx(r["lam"]), r
            if t < F_STEPS + A_STEPS:
                assert r["updates"] == UPD * ((t - F_STEPS) // 2 + 1), r
                assert r["loss"] is not None and math.isfinite(r["loss"]), r
            else:  # lambda reached 0 at step 48: no further anchor updates
                assert r["lam"] == 0.0 and r["updates"] == UPD * (A_STEPS // 2), r
        by_t = {r["t"]: r for r in probe.records}
        assert by_t[16]["lam"] == 1.0 and by_t[32]["lam"] == pytest.approx(0.5) and by_t[48]["lam"] == 0.0
        lams = [r["lam"] for r in probe.records]
        assert all(a >= b for a, b in zip(lams, lams[1:]))  # monotone 1.0 -> 0.0
        assert anchor_cb._decay_start_step == F_STEPS
        assert anchor_cb._total_anchor_updates == UPD * (A_STEPS // 2) > 0
        # Anchor Adam lr scaled by lambda (last update at step 46: lambda = 1 - 30/32).
        assert all(
            float(g["lr"]) == pytest.approx(5e-4 * (1.0 - 30.0 / A_STEPS)) for g in anchor_cb.anchor_opt.param_groups
        )
        # SB3's own actor optimizer back at the base lr, actor trainable and actually trained.
        assert all(float(g["lr"]) == pytest.approx(3e-4) for g in model.policy.actor.optimizer.param_groups)
        assert all(p.requires_grad for p in model.policy.actor.parameters())
        assert all(p.grad is None for p in anchor_cb.ref_actor.parameters())
        assert not _same(actor_before, model.policy.actor)
        assert model.gamma == pytest.approx(0.98)
        _no_anchor_attrs(model)

        # ---- (1b) gamma survives save / SAC.load(custom_objects=None); no anchor state in the zip.
        model.save(str(tmp_path / "anchored_gamma"))
        zip_g = tmp_path / "anchored_gamma.zip"
        with zipfile.ZipFile(zip_g) as zf:
            names = zf.namelist()
            data_txt = zf.read("data").decode("utf-8")
        assert not any("anchor" in n or "ref_actor" in n for n in names), names
        assert "ref_actor" not in data_txt and "anchor_opt" not in data_txt
        reloaded = SAC.load(str(zip_g), env=env, device="cpu", custom_objects=None)
        assert type(reloaded) is SAC and type(reloaded.policy).__module__.startswith("stable_baselines3.")
        assert reloaded.environment_version == ENV_VERSION
        assert reloaded.gamma == pytest.approx(0.98)
        _no_anchor_attrs(reloaded)
        assert set(reloaded.policy.state_dict()) == set(model.policy.state_dict())
        assert {n for n, _ in reloaded.policy.named_children()} == {n for n, _ in model.policy.named_children()}

        # ---- (3) anchored vs unanchored drift from the SAME checkpoint / seed / unfreeze step.
        def _drift_run(with_anchor: bool) -> tuple[SAC, Any, Any]:
            m, _ = _resume(lr=3e-3, gradient_steps=2, batch_size=16, seed=20777)  # aggressive SAC lr
            collect_policy_warmup(m, 32, det_frac=0.5)
            ref = copy.deepcopy(m.policy.actor)
            cbs: list[Any] = [ActorFreezeCallback(F_STEPS, critic_freeze_lr=1e-4)]
            acb = None
            if with_anchor:
                acb = ActorAnchorCallback(
                    anchor_steps=100_000, anchor_lr=1e-3, anchor_updates=16, log_std_coef=0.05, batch_size=32
                )
                cbs.append(acb)  # strictly after ActorFreezeCallback
            m.learn(total_timesteps=64, callback=CallbackList(cbs), reset_num_timesteps=True)
            return m, ref, acb

        model_u, ref_u, _ = _drift_run(False)
        model_a, ref_a, acb = _drift_run(True)
        assert acb is not None and acb._decay_start_step == F_STEPS
        assert acb._total_anchor_updates == 16 * 25  # steps 16..64, lambda > 0 throughout
        # Same start actor in both runs (same checkpoint; bit-frozen until the same unfreeze step).
        assert all(torch.equal(a, b) for a, b in zip(ref_u.parameters(), ref_a.parameters()))
        assert _same(_snapshot(ref_a), acb.ref_actor)
        obs = torch.as_tensor(
            np.concatenate(
                [
                    m.replay_buffer.observations[: m.replay_buffer.size()].reshape(-1, OBSERVATION_SIZE)
                    for m in (model_u, model_a)
                ],
                axis=0,
            ),
            dtype=torch.float32,
        )
        assert obs.shape[0] >= 64
        mean_u, max_u = _drift(model_u.policy.actor, acb.ref_actor, obs)
        mean_a, max_a = _drift(model_a.policy.actor, acb.ref_actor, obs)
        assert mean_u > 0.0  # SAC really moved the unanchored actor
        assert mean_a < mean_u and max_a < max_u, (mean_a, mean_u, max_a, max_u)

        # ---- (4) final anchored artifact: plain SAC zip, CPU load, version check, same actions.
        _no_anchor_attrs(model_a)
        model_a.save(str(tmp_path / "anchored_final"))
        zip_a = tmp_path / "anchored_final.zip"
        final = SAC.load(str(zip_a), env=env, device="cpu", custom_objects=None)
        assert type(final) is SAC and type(final.policy).__module__.startswith("stable_baselines3.")
        assert final.environment_version == ENV_VERSION and final.gamma == pytest.approx(0.98)
        _no_anchor_attrs(final)
        loaded_v = load_policy_cpu(zip_a, env, expected_version=ENV_VERSION)
        for dev_seed in (114, 117):  # DEV_SEEDS only
            ob, _ = env.reset(seed=dev_seed)
            a1, _ = model_a.predict(ob, deterministic=True)
            a2, _ = final.predict(ob, deterministic=True)
            a3, _ = loaded_v.predict(ob, deterministic=True)
            assert a1.shape == (6,) and np.all(np.isfinite(a1)) and np.all(np.abs(a1) <= 1.0)
            assert np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
    finally:
        for v in vecs:
            v.close()
        env.close()


# =============================================================================
# Vision-Honest 76D teacher (obs_mode="privileged_honest") + auto-detect DAgger -> [512, 512] student
# =============================================================================
def test_honest_teacher_76d_and_dagger_512_gate1(tmp_path: Path) -> None:
    import inspect
    import json
    from types import SimpleNamespace

    import yaml

    # Import distill BEFORE any monkeypatching of pure_rl.evaluate (it binds evaluate's functions).
    from pure_rl.distill import (
        DAggerDataset,
        detect_teacher_obs_mode,
        load_teacher,
        make_rollout_vec_env,
        run_distillation,
    )
    from pure_rl.observation import (
        HONEST_EXTRA_DIM,
        HONEST_OBS_SIZE,
        HONEST_TEACHER_ENV_VERSION,
        OBS_MODES,
        TEACHER_ENV_VERSIONS,
        build_honest_extra_10d,
        expected_version_for_obs_mode,
    )

    # ---- (0) constants, obs_mode -> version mapping, and the 10D builder (no GT xy / yaw / margin).
    assert OBS_MODES == ("actor_66d", "privileged", "privileged_honest")
    assert (HONEST_EXTRA_DIM, HONEST_OBS_SIZE) == (10, 76)
    assert HONEST_TEACHER_ENV_VERSION == "pure_rl_6dof_10hz_obs76_honest_v1"
    assert TEACHER_ENV_VERSIONS == (TEACHER_ENV_VERSION, HONEST_TEACHER_ENV_VERSION)
    assert expected_version_for_obs_mode("actor_66d") == ENV_VERSION
    assert expected_version_for_obs_mode("privileged") == TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("privileged_honest") == HONEST_TEACHER_ENV_VERSION
    with pytest.raises(ValueError):
        expected_version_for_obs_mode("bogus")
    params = set(inspect.signature(build_honest_extra_10d).parameters)
    assert not params & {"cube_pos", "psi_cube", "p_pocket", "margin_mm", "friction_scale", "latency_ms"}
    kw: dict[str, Any] = dict(
        contact_fixed_jaw=True,
        contact_moving_jaw=False,
        contact_cube_floor=True,
        contact_robot_floor=False,
        h_bottom=0.05,
        cube_vel=np.array([3.0, -3.0, 0.25]),
        has_lifted=True,
        resting_inside=False,
        fully_released=True,
        hold_steps=42,
    )
    extra = build_honest_extra_10d(**kw)
    assert extra.shape == (10,) and extra.dtype == np.float32
    np.testing.assert_allclose(extra, [1, -1, 1, -1, 0.0, 0.5, 1, -1, 1, 1], atol=1e-6)
    # Only the vertical velocity enters (horizontal cube velocity carries no information).
    assert np.array_equal(extra, build_honest_extra_10d(**{**kw, "cube_vel": np.array([-0.4, 0.7, 0.25])}))
    wild = build_honest_extra_10d(**{**kw, "h_bottom": 1.0, "cube_vel": np.array([0.0, 0.0, -10.0]), "hold_steps": -5})
    assert np.all(wild >= -1.0) and np.all(wild <= 1.0)
    assert (float(wild[4]), float(wild[5]), float(wild[9])) == (1.0, -1.0, -1.0)

    # ---- (1) 76D env: [obs_66d, extra_10d], obs[:66] bit-identical to the 66D actor obs.
    env_h = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged_honest")
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    env91 = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    try:
        assert env_h.observation_space.shape == (76,) and env_h.observation_space.dtype == np.float32
        assert float(env_h.observation_space.low.min()) == -1.0 and float(env_h.observation_space.high.max()) == 1.0
        assert env_h.environment_version == "pure_rl_6dof_10hz_obs76_honest_v1"
        # actor_66d (66D) and privileged (91D) stay exactly as before.
        assert env66.observation_space.shape == (66,) and env66.environment_version == ENV_VERSION
        assert env91.observation_space.shape == (91,) and env91.environment_version == TEACHER_ENV_VERSION
        check_env(env_h, skip_render_check=True)

        obs, _ = env_h.reset(seed=101)
        obs66, _ = env66.reset(seed=101)
        obs91, _ = env91.reset(seed=101)
        assert obs.shape == (76,) and obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert np.array_equal(obs[:66], env_h.get_last_actor_obs_66d())
        assert np.array_equal(obs[:66], obs66) and np.array_equal(obs[:66], obs91[:66])
        assert float(obs[72]) == -1.0 and float(obs[75]) == -1.0  # ready reset: not lifted, hold 0
        rng = np.random.default_rng(20960)
        for _ in range(12):
            a = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            obs, rew, term, trunc, info = env_h.step(a)
            obs66, rew66, term66, trunc66, _ = env66.step(a)
            assert obs.shape == (76,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs)) and np.all(obs >= -1.0) and np.all(obs <= 1.0)
            assert np.array_equal(obs[:66], env_h.get_last_actor_obs_66d())
            assert np.array_equal(obs[:66], obs66)
            assert rew == rew66 and term == term66 and trunc == trunc66
            assert float(obs[72]) == (1.0 if info["has_lifted"] else -1.0)
            assert float(obs[73]) == (1.0 if info["resting_inside"] else -1.0)
            assert float(obs[74]) == (1.0 if info["fully_released"] else -1.0)
            assert float(obs[75]) == pytest.approx(2.0 * min(info["hold_steps"] / 21.0, 1.0) - 1.0)
            if term or trunc:
                break

        # ---- (2) tiny 76D SAC("MlpPolicy") teacher (training seed >= 20000, never Seed 0..9).
        teacher = SAC(
            "MlpPolicy",
            env_h,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            gamma=0.99,
            policy_kwargs={"net_arch": [32, 32], "n_critics": 3},
            device="cpu",
            seed=20961,
            verbose=0,
        )
        teacher.environment_version = env_h.environment_version
        teacher.save(str(tmp_path / "honest_teacher"))
        t_zip = tmp_path / "honest_teacher.zip"
        assert load_policy_cpu(t_zip, env_h).environment_version == HONEST_TEACHER_ENV_VERSION  # DEV-only
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env_h, expected_version=ENV_VERSION)
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env66, expected_version=ENV_VERSION)
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env66)
        assert G.gate1_portability(t_zip, env66).passed is False

        # ---- (3) teacher auto-detection (76D honest / 91D privileged; everything else refused).
        t_loaded, t_mode, t_dim = load_teacher(t_zip, "cpu")
        assert (t_mode, t_dim) == ("privileged_honest", 76) and type(t_loaded) is SAC
        box = lambda n: SimpleNamespace(shape=(n,))  # noqa: E731
        assert detect_teacher_obs_mode(
            SimpleNamespace(environment_version=TEACHER_ENV_VERSION, observation_space=box(91), action_space=box(6))
        ) == ("privileged", 91)
        for ver, dim in (
            (HONEST_TEACHER_ENV_VERSION, 91),  # version / shape mismatch
            (TEACHER_ENV_VERSION, 76),
            (ENV_VERSION, 66),  # a 66D student / deploy policy
            (None, 76),
        ):
            with pytest.raises(ValueError):
                detect_teacher_obs_mode(
                    SimpleNamespace(environment_version=ver, observation_space=box(dim), action_space=box(6))
                )
        with pytest.raises(ValueError):
            make_rollout_vec_env(None, 1, 5, 20962, obs_mode="actor_66d")

        ds = DAggerDataset(capacity=8, obs_dim=76)
        assert ds.obs_priv.shape == (8, 76) and ds.obs is ds.obs_priv and ds.obs_91d is ds.obs_priv
        o76 = rng.uniform(-1.0, 1.0, (3, 76)).astype(np.float32)
        ds.add_batch(o76, np.zeros((3, 6), dtype=np.float32))
        assert ds.size == 3 and np.array_equal(ds.obs_66d[:3], o76[:, :66]) and np.shares_memory(ds.obs_66d, ds.obs_priv)
        with pytest.raises(ValueError):
            ds.add_batch(rng.uniform(-1.0, 1.0, (2, 91)).astype(np.float32), np.zeros((2, 6), dtype=np.float32))
    finally:
        env_h.close()
        env66.close()
        env91.close()

    # ---- (4) run_distillation auto-detects the 76D teacher -> [512, 512] 66D student.
    common: dict[str, Any] = dict(
        config_path=POLISH_CONFIG_PATH,
        dr_mode="polish_mix",
        net_arch=[512, 512],
        iterations=1,
        episodes_per_iter=2,
        epochs_per_iter=2,
        critic_epochs=0,
        max_steps=15,
        eval_episodes=2,
        n_envs=1,
        eval_workers=1,
        batch_size=64,
        device="cpu",
        seed=20963,
        output_root=tmp_path,
        verbose=False,
    )
    metrics = run_distillation(teacher_path=t_zip, run_name="dagger_honest_512", **common)
    out = tmp_path / "dagger_honest_512"
    for name in ("policy_best.zip", "policy_final.zip", "distill_history.csv", "metrics.json", "run_config.yaml"):
        assert (out / name).is_file(), name
    assert metrics["environment_version"] == ENV_VERSION
    assert metrics["teacher_obs_mode"] == "privileged_honest" and metrics["teacher_obs_dim"] == 76
    assert metrics["teacher_environment_version"] == HONEST_TEACHER_ENV_VERSION
    assert 0 < metrics["dataset_size"] <= 2 * 15
    assert metrics["critic_applied_to"] == [] and metrics["critic_distill_loss"] is None
    mjson = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    run_cfg = yaml.safe_load((out / "run_config.yaml").read_text(encoding="utf-8"))["distillation"]
    for blob in (mjson, run_cfg):
        assert blob["teacher_obs_mode"] == "privileged_honest" and blob["teacher_obs_dim"] == 76
        assert blob["teacher_environment_version"] == HONEST_TEACHER_ENV_VERSION
    assert run_cfg["net_arch"] == [512, 512] and run_cfg["dr_mode"] == "polish_mix"

    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        for name in ("policy_best.zip", "policy_final.zip"):
            student = SAC.load(str(out / name), env=env66, device="cpu", custom_objects=None)
            assert type(student) is SAC and type(student.policy).__module__.startswith("stable_baselines3.")
            assert student.environment_version == "pure_rl_6dof_10hz_obs66_v1"
            assert student.observation_space.shape == (OBSERVATION_SIZE,)
            assert student.policy_kwargs["net_arch"] == [512, 512]
            assert student.policy.net_arch == [512, 512]
            actor_widths = [m.out_features for m in student.policy.actor.latent_pi if isinstance(m, torch.nn.Linear)]
            assert actor_widths == [512, 512]
            first = next(m for m in student.policy.actor.latent_pi if isinstance(m, torch.nn.Linear))
            assert first.in_features == OBSERVATION_SIZE
            obs, _ = env66.reset(seed=108)
            for _ in range(3):
                a, _ = student.predict(obs, deterministic=True)
                assert a.shape == (6,) and np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1.0)
                obs, _, term, trunc, _ = env66.step(a)
                if term or trunc:
                    break
            load_policy_cpu(out / name, env66, expected_version=ENV_VERSION)  # version-checked deploy loader
        g1 = G.gate1_portability(out / "policy_final.zip", env66)
        assert g1.passed is not False, g1.to_dict()
        assert all(c.passed is not False for c in g1.criteria)
        assert g1.criteria[0].passed is True and g1.criteria[1].passed is True  # load + environment_version
    finally:
        env66.close()

    # A 66D student is refused as a teacher, before any output is written.
    with pytest.raises(ValueError):
        load_teacher(out / "policy_final.zip", "cpu")
    with pytest.raises(ValueError):
        run_distillation(teacher_path=out / "policy_final.zip", run_name="dagger_honest_bad", **common)
    assert not (tmp_path / "dagger_honest_bad").exists()

    # ---- (5) evaluate.py CLI: ANY teacher obs_mode is refused with --official-seeds / --gates (exit 2),
    #          before any env / model is created.
    class _Forbidden:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("must not be constructed on a refused command line")

    def _forbidden_eval(**_kw: Any):
        raise AssertionError("no evaluation may run on a refused command line")

    dummy = tmp_path / "policy_best.zip"
    dummy.write_bytes(b"")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate_mod, "PureRLPickPlace10HzEnv", _Forbidden)
        mp.setattr(evaluate_mod, "load_policy_cpu", _Forbidden)
        mp.setattr(evaluate_mod, "evaluate_policy_on_seeds", _forbidden_eval)
        for mode in ("privileged_honest", "privileged"):
            for extra_args in (
                ["--official-seeds"],
                ["--gates", "2"],
                ["--gates", "0,1"],
                ["--official-seeds", "--gates", "5"],
            ):
                mp.setattr(sys, "argv", ["evaluate", "--policy", str(dummy), "--obs-mode", mode, *extra_args])
                with pytest.raises(SystemExit) as exc:
                    evaluate_mod.main()
                assert exc.value.code == 2, (mode, extra_args)


# =============================================================================
# Vision-Honest 91D masking (obs_mode="privileged", honest_privileged_xy=True)
# =============================================================================
def _perturb_cube_xy_yaw_vel(env: PureRLPickPlace10HzEnv, dxy=(0.015, -0.010), dyaw=0.3, vxy=(0.20, -0.15)) -> None:
    """Teleport the cube in XY, rotate it about world Z and give it an XY velocity (Z untouched)."""
    import mujoco

    qa, da = env.mon.cube_qadr, env.mon.cube_dadr
    env.data.qpos[qa : qa + 2] += np.asarray(dxy, dtype=np.float64)
    q_old = env.data.qpos[qa + 3 : qa + 7].copy()
    q_rot = np.array([np.cos(0.5 * dyaw), 0.0, 0.0, np.sin(0.5 * dyaw)], dtype=np.float64)
    q_new = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(q_new, q_rot, q_old)
    env.data.qpos[qa + 3 : qa + 7] = q_new
    env.data.qvel[da : da + 2] = np.asarray(vxy, dtype=np.float64)
    mujoco.mj_forward(env.model, env.data)


def test_honest_privileged_xy_zero_gt_xy_leakage(tmp_path: Path) -> None:
    import json

    import yaml

    import pure_rl.distill as distill_mod
    from pure_rl.env import target_margin_mm_from_pose
    from pure_rl.evaluate import EvalWorkerPool
    from pure_rl.observation import HONEST_TEACHER_ENV_VERSION, WS_HI, WS_LO, lin_norm
    from pure_rl.train import _make_worker

    def _wrap(a: float) -> float:
        return float((a + np.pi) % (2.0 * np.pi) - np.pi)

    # ---- (0) the masking is a 91D-privileged-only option (env / pool / rollout envs).
    for bad_mode in ("actor_66d", "privileged_honest"):
        with pytest.raises(ValueError):
            PureRLPickPlace10HzEnv(eval_mode=True, obs_mode=bad_mode, honest_privileged_xy=True)
        with pytest.raises(ValueError):
            EvalWorkerPool(n_workers=1, obs_mode=bad_mode, honest_privileged_xy=True)
    with pytest.raises(ValueError):
        distill_mod.make_rollout_vec_env(None, 1, 5, 20970, obs_mode="privileged_honest", honest_privileged_xy=True)

    env_h = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged", honest_privileged_xy=True)
    env_g = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    n_threads = torch.get_num_threads()
    try:
        assert env_h.honest_privileged_xy is True and env_g.honest_privileged_xy is False
        assert env66.honest_privileged_xy is False  # default: every existing env is unchanged
        assert env_h.observation_space.shape == (PRIVILEGED_OBS_SIZE,) == (91,)
        assert env_h.environment_version == TEACHER_ENV_VERSION == env_g.environment_version

        # ---- (1) reset on a DEV seed: 91D, obs[:66] bit-identical to the 66D actor obs.
        seed = 103
        obs_h, _ = env_h.reset(seed=seed)
        obs_g, _ = env_g.reset(seed=seed)
        obs66, _ = env66.reset(seed=seed)
        assert obs_h.shape == (91,) and obs_h.dtype == np.float32
        assert np.all(obs_h >= -1.0) and np.all(obs_h <= 1.0)
        assert np.array_equal(obs_h[:66], env_h.get_last_actor_obs_66d())
        assert np.array_equal(obs_h[:66], obs66) and np.array_equal(obs_h[:66], obs_g[:66])
        # _get_obs() re-composes exactly the reset observation (no episode state advanced).
        assert np.array_equal(env_h._get_obs(), obs_h) and np.array_equal(env_g._get_obs(), obs_g)
        # Clean DR, ready reset (vision just refreshed): latched xy / yaw == GT, so the honest extra
        # equals the GT extra except the zeroed XY velocity and the flat-pose margin.
        assert np.array_equal(env_h._latched_xy, env_h._cube_pos()[:2])
        assert np.array_equal(obs_h[66:69], obs_g[66:69]) and obs_h[71] == obs_g[71]
        assert float(obs_h[69]) == 0.0 and float(obs_h[70]) == 0.0
        assert np.array_equal(obs_h[72:80], obs_g[72:80])
        assert abs(float(obs_h[80]) - float(obs_g[80])) < 0.01
        assert np.array_equal(obs_h[81:], obs_g[81:])  # contacts / judge flags / DR extras untouched
        # The pose-based helper IS the SceneMonitor 4-corner formula (non-saturated check on a flat cube).
        assert target_margin_mm_from_pose(0.390, 0.0, 0.0) == pytest.approx(12.5)
        assert target_margin_mm_from_pose(0.390, 0.0, 0.25 * np.pi) == pytest.approx(25.0 - 12.5 * np.sqrt(2.0))
        import mujoco

        from pure_rl.kinematics import CUBE_CENTER_Z

        env66._set_cube_pose(0.385, 0.004, CUBE_CENTER_Z, 0.2)
        mujoco.mj_forward(env66.model, env66.data)
        gx, gy = (float(v) for v in env66.data.geom_xpos[env66.mon.cube_gid][:2])
        assert target_margin_mm_from_pose(gx, gy, 0.2) == pytest.approx(env66.mon.target_margin_mm(env66.data), abs=1e-6)
        assert abs(env66.mon.target_margin_mm(env66.data)) < 25.0  # really inside the non-saturated range

        # ---- (2) not holding -> force the latch and probe the observation.
        for e in (env_h, env_g):
            e._is_latched = True
            c = e.mon.contacts(e.data)
            assert not (c["fixed"] and c["moving"])
        latched_xy0 = env_h._latched_xy.copy()
        latched_yaw0 = float(env_h._latched_yaw)
        cube0 = env_h._cube_pos()
        yaw0 = float(env_h.mon.cube_yaw(env_h.data))
        obs_before = env_h._get_obs().copy()
        obs_before_g = env_g._get_obs().copy()
        expected_xyz = lin_norm(np.array([latched_xy0[0], latched_xy0[1], cube0[2]]), WS_LO, WS_HI)
        np.testing.assert_allclose(obs_before[66:69], expected_xyz.astype(np.float32), atol=1e-7)
        np.testing.assert_allclose(
            obs_before[80], np.clip(target_margin_mm_from_pose(latched_xy0[0], latched_xy0[1], latched_yaw0) / 25.0, -1, 1),
            atol=1e-6,
        )

        # ---- (3) perturb GT cube XY (+15 / -10 mm), yaw (+0.3 rad) and XY velocity.
        for e in (env_h, env_g):
            _perturb_cube_xy_yaw_vel(e)
        cube1 = env_h._cube_pos()
        assert np.allclose(cube1[:2] - cube0[:2], [0.015, -0.010], atol=1e-9) and cube1[2] == cube0[2]
        assert abs(_wrap(float(env_h.mon.cube_yaw(env_h.data)) - yaw0 - 0.3)) < 1e-6
        assert np.allclose(env_h.data.qvel[env_h.mon.cube_dadr : env_h.mon.cube_dadr + 2], [0.20, -0.15])
        assert np.array_equal(env_h._latched_xy, latched_xy0) and env_h._latched_yaw == latched_yaw0
        obs_after = env_h._get_obs().copy()
        obs_after_g = env_g._get_obs().copy()

        # Honest: 100% invariant -- ZERO gt_cube_xy / gt_cube_vel_xy / gt_cube_yaw / rel_pocket /
        # rel_tgt / gt_margin leakage.
        assert obs_after.shape == (91,) and np.array_equal(obs_after[:66], env_h.get_last_actor_obs_66d())
        assert np.max(np.abs(obs_after[:66] - obs_before[:66])) == 0.0
        assert np.max(np.abs(obs_after[66:81] - obs_before[66:81])) == 0.0
        assert np.array_equal(obs_after, obs_before)
        # Ground-truth 91D teacher: the SAME perturbation is clearly visible.
        assert np.max(np.abs(obs_after_g[:66] - obs_before_g[:66])) == 0.0
        assert np.max(np.abs(obs_after_g[66:81] - obs_before_g[66:81])) > 0.01
        assert np.max(np.abs(obs_after_g[66:68] - obs_before_g[66:68])) > 0.01  # gt cube xy
        assert np.max(np.abs(obs_after_g[69:71] - obs_before_g[69:71])) > 0.01  # gt cube xy velocity

        # ---- (4) holding (both jaws on the cube): the estimate is the jaw pocket, still GT-xy-free.
        held = False
        for hseed in (106, 107, 108, 109, 110):
            _, info = env_h.reset(seed=hseed, options={"reset_stage": "grasped_lifted"})
            c = env_h.mon.contacts(env_h.data)
            if info["reset_stage"] == "grasped_lifted" and c["fixed"] and c["moving"]:
                held = True
                break
        if held:
            o_hold = env_h._get_obs().copy()
            pocket = env_h._pocket_point()
            cz = float(env_h._cube_pos()[2])
            np.testing.assert_allclose(
                o_hold[66:69], lin_norm(np.array([pocket[0], pocket[1], cz]), WS_LO, WS_HI).astype(np.float32), atol=1e-7
            )
            m_hold = target_margin_mm_from_pose(pocket[0], pocket[1], env_h._psi_ee_gt())
            np.testing.assert_allclose(o_hold[80], np.clip(m_hold / 25.0, -1.0, 1.0), atol=1e-6)
            assert float(o_hold[69]) == 0.0 and float(o_hold[70]) == 0.0
            _perturb_cube_xy_yaw_vel(env_h, dxy=(0.004, -0.003), dyaw=0.2)
            o_hold2 = env_h._get_obs().copy()
            assert np.max(np.abs(o_hold2[66:81] - o_hold[66:81])) == 0.0

        # ---- (5) masking never changes dynamics / reward / the 66D obs (fresh DEV episode).
        o_h, _ = env_h.reset(seed=105)
        o_g, _ = env_g.reset(seed=105)
        rng = np.random.default_rng(20973)
        for _ in range(10):
            a = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            o_h, r_h, t_h, tr_h, i_h = env_h.step(a)
            o_g, r_g, t_g, tr_g, i_g = env_g.step(a)
            assert o_h.shape == (91,) and np.all(np.isfinite(o_h)) and np.all(np.abs(o_h) <= 1.0)
            assert np.array_equal(o_h[:66], o_g[:66]) and np.array_equal(o_h[:66], env_h.get_last_actor_obs_66d())
            assert np.array_equal(o_h[81:], o_g[81:])
            assert r_h == r_g and t_h == t_g and tr_h == tr_g and i_h["is_success"] == i_g["is_success"]
            assert float(o_h[69]) == 0.0 and float(o_h[70]) == 0.0
            if t_h or tr_h:
                break

        # ---- (6) a 91D teacher zip loads directly (same obs91 teacher version) and the
        #          EvalWorkerPool path is bit-identical to the sequential path.
        torch.set_num_threads(1)  # same BLAS threading as the 1-thread workers
        teacher = SAC(
            "MlpPolicy",
            env_h,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20971,  # never a sealed Seed 0..9
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "honest_xy_teacher"))
        t_zip = tmp_path / "honest_xy_teacher.zip"
        loaded = load_policy_cpu(t_zip, env_h)
        assert loaded.environment_version == TEACHER_ENV_VERSION
        assert load_policy_cpu(t_zip, env_g).environment_version == TEACHER_ENV_VERSION  # same zip, both modes
        with pytest.raises(ValueError):
            load_policy_cpu(t_zip, env66)  # never a 66D deploy policy

        pool_seeds = DEV_SEEDS[3:5]
        assert pool_seeds == [103, 104]
        clean = DRConfig.clean()
        s_seq, r_seq = evaluate_policy_on_seeds(
            model=loaded,
            environment=env_h,
            seeds=pool_seeds,
            mode_name="honest_xy",
            dr_config=clean,
            eval_workers=1,
            obs_mode="privileged",
            honest_privileged_xy=True,
        )
        z_seq_s, z_seq_r = evaluate_policy_on_seeds(
            model=None, environment=env_h, seeds=pool_seeds, mode_name="zero", dr_config=clean
        )
        with EvalWorkerPool(n_workers=2, obs_mode="privileged", honest_privileged_xy=True) as pool:
            assert pool.honest_privileged_xy is True and pool.obs_mode == "privileged"
            s_par, r_par = evaluate_policy_on_seeds(
                model=loaded,
                environment=env_h,
                seeds=pool_seeds,
                mode_name="honest_xy",
                dr_config=clean,
                eval_pool=pool,
                policy_path=t_zip,
                obs_mode="privileged",
                honest_privileged_xy=True,
            )
            z_par_s, z_par_r = evaluate_policy_on_seeds(
                model=None, environment=env_h, seeds=pool_seeds, mode_name="zero", dr_config=clean, eval_pool=pool
            )
        assert [r["seed"] for r in r_par] == pool_seeds
        assert r_par == r_seq and s_par == s_seq
        assert z_par_r == z_seq_r and z_par_s == z_seq_s
        assert all(r["max_abs_dq_cmd"] < 1e-9 for r in z_par_r)  # ZeroAction
        # Temporary pool (eval_workers > 1) inherits the masking from the environment.
        s_tmp, r_tmp = evaluate_policy_on_seeds(
            model=loaded,
            environment=env_h,
            seeds=pool_seeds,
            mode_name="honest_xy",
            dr_config=clean,
            eval_workers=2,
            policy_path=t_zip,
        )
        assert r_tmp == r_seq and s_tmp == s_seq

        # Masking mismatches are refused before any worker is spawned.
        with EvalWorkerPool(n_workers=2, obs_mode="privileged") as gt_pool:
            with pytest.raises(ValueError):
                evaluate_policy_on_seeds(
                    model=None, environment=env_h, seeds=pool_seeds, mode_name="x", dr_config=clean, eval_pool=gt_pool
                )
            assert gt_pool._executor is None
        with pytest.raises(ValueError):
            evaluate_policy_on_seeds(
                model=None, environment=env_g, seeds=pool_seeds, mode_name="x", dr_config=clean, honest_privileged_xy=True
            )
    finally:
        torch.set_num_threads(n_threads)
        env_h.close()
        env_g.close()
        env66.close()

    # ---- (7) train.py worker factory forwards the flag.
    w = _make_worker(None, 20000, False, "privileged", True)()
    try:
        assert w.honest_privileged_xy is True and w.observation_space.shape == (91,)
        assert w.environment_version == TEACHER_ENV_VERSION
    finally:
        w.close()

    # ---- (8) distill: rollout envs masked + flag recorded; a 76D teacher is refused.
    common: dict[str, Any] = dict(
        iterations=1,
        episodes_per_iter=1,
        epochs_per_iter=1,
        critic_epochs=0,
        batch_size=32,
        max_steps=10,
        eval_episodes=1,
        n_envs=1,
        eval_workers=1,
        net_arch=[32, 32],
        device="cpu",
        seed=20974,
        output_root=tmp_path,
        verbose=False,
    )
    captured: dict[str, Any] = {}
    orig_make = distill_mod.make_rollout_vec_env

    def _capturing_make(*args: Any, **kwargs: Any) -> Any:
        vec = orig_make(*args, **kwargs)
        captured["honest"] = list(vec.get_attr("honest_privileged_xy"))
        captured["obs_shape"] = tuple(vec.observation_space.shape)
        return vec

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(distill_mod, "make_rollout_vec_env", _capturing_make)
        metrics = distill_mod.run_distillation(
            teacher_path=t_zip, run_name="dagger_honest_xy", honest_privileged_xy=True, **common
        )
    assert captured == {"honest": [True], "obs_shape": (91,)}
    out = tmp_path / "dagger_honest_xy"
    assert metrics["honest_privileged_xy"] is True and metrics["teacher_obs_mode"] == "privileged"
    assert metrics["environment_version"] == ENV_VERSION
    mjson = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    run_cfg = yaml.safe_load((out / "run_config.yaml").read_text(encoding="utf-8"))["distillation"]
    assert mjson["honest_privileged_xy"] is True and run_cfg["honest_privileged_xy"] is True
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        student = SAC.load(str(out / "policy_final.zip"), env=env66, device="cpu", custom_objects=None)
        assert type(student) is SAC and type(student.policy).__module__.startswith("stable_baselines3.")
        assert student.environment_version == ENV_VERSION
        assert student.observation_space.shape == (OBSERVATION_SIZE,)
        load_policy_cpu(out / "policy_final.zip", env66, expected_version=ENV_VERSION)
    finally:
        env66.close()

    env76 = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged_honest")
    try:
        t76 = SAC(
            "MlpPolicy",
            env76,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20975,
            verbose=0,
        )
        t76.environment_version = HONEST_TEACHER_ENV_VERSION
        t76.save(str(tmp_path / "honest76_teacher"))
    finally:
        env76.close()
    with pytest.raises(ValueError):
        distill_mod.run_distillation(
            teacher_path=tmp_path / "honest76_teacher.zip",
            run_name="dagger_honest_xy_bad",
            honest_privileged_xy=True,
            **common,
        )
    assert not (tmp_path / "dagger_honest_xy_bad").exists()

    # ---- (9) CLIs: --honest-privileged-xy requires --obs-mode privileged (exit 2, nothing created);
    #          teacher modes still never touch --gates / --official-seeds.
    import pure_rl.train as train_mod

    class _Forbidden:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("must not be constructed on a refused command line")

    def _forbidden_eval(**_kw: Any):
        raise AssertionError("no evaluation may run on a refused command line")

    dummy = tmp_path / "policy_best.zip"
    dummy.write_bytes(b"")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate_mod, "PureRLPickPlace10HzEnv", _Forbidden)
        mp.setattr(evaluate_mod, "load_policy_cpu", _Forbidden)
        mp.setattr(evaluate_mod, "evaluate_policy_on_seeds", _forbidden_eval)
        for extra_args in (
            ["--honest-privileged-xy"],
            ["--obs-mode", "actor_66d", "--honest-privileged-xy"],
            ["--obs-mode", "privileged_honest", "--honest-privileged-xy"],
            ["--obs-mode", "privileged", "--honest-privileged-xy", "--gates", "2"],
            ["--obs-mode", "privileged", "--honest-privileged-xy", "--official-seeds"],
        ):
            mp.setattr(sys, "argv", ["evaluate", "--policy", str(dummy), *extra_args])
            with pytest.raises(SystemExit) as exc:
                evaluate_mod.main()
            assert exc.value.code == 2, extra_args
        mp.setattr(train_mod, "PureRLPickPlace10HzEnv", _Forbidden)
        for extra_args in (["--honest-privileged-xy"], ["--obs-mode", "privileged_honest", "--honest-privileged-xy"]):
            mp.setattr(sys, "argv", ["train", "--run-name", "never_created", *extra_args])
            with pytest.raises(SystemExit) as exc:
                train_mod.main()
            assert exc.value.code == 2, extra_args
