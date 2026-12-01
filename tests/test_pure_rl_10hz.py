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
    PureRLPickPlace10HzEnv,
    RESET_STAGES,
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
from pure_rl.train import ActorFreezeCallback, apply_resume_overrides, resolve_gradient_steps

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
    ds = np.linspace(0.0, 0.20, 401)
    qs = np.linspace(0.0, 0.65, 131)
    grid = np.array(
        [[_phi(d_pocket=float(d), d3_eef_cube=0.05, q_grip=float(q), psi_ee=0.0) for q in qs] for d in ds]
    )
    assert grid.min() >= 0.0 and grid.max() <= 0.95 + 1e-12 and grid.max() < 1.0
    assert float(np.max(np.abs(np.diff(grid, axis=0)))) < 0.015  # Lipschitz in d_pocket (<= 22.5 / m)
    assert float(np.max(np.abs(np.diff(grid, axis=1)))) < 0.006  # Lipschitz in q_grip (<= 0.96 / rad)
    eps = 1e-9
    for d0 in (0.008, 0.028):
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
        "smooth_diff_coef": 0.035,
        "smooth_mag_coef": 0.003,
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
        "phase_c_empty_grip_prob": 0.25,
    }
    assert float(polish["curriculum"]["phase_c_rigid_q5_aug_prob"]) == 0.50
    assert set(polish["training"]) == set(base["training"])
    assert changed("training") == {
        "total_timesteps": 300000,
        "learning_rate": 0.0001,
        "min_ent_coef": 0.01,
        "min_ent_coef_final": 0.003,
    }
    pt = polish["training"]
    assert (pt["n_envs"], pt["gradient_steps"], pt["batch_size"], pt["eval_workers"]) == (48, 24, 1024, 15)
    assert (pt["validation_interval"], pt["checkpoint_frequency"], pt["buffer_size"]) == (25000, 50000, 1000000)
    assert (pt["n_critics"], pt["network_architecture"], pt["ent_coef"]) == (3, [256, 256], "auto_0.2")
    assert (float(pt["target_entropy"]), float(pt["tau"]), float(pt["gamma"]), int(pt["learning_starts"])) == (
        -3.0,
        0.005,
        0.99,
        5000,
    )

    # ---- (1) polish Phase C DR via GatedCurriculum (Level 6) and the legacy schedule.
    cur6 = GatedCurriculum(polish["curriculum"], start_level=PHASE_C_LEVEL)
    dr = cur6.dr_config()
    assert dr.enabled
    assert dr.vel_scale_range == (0.60, 1.00)
    assert dr.joint_zero_bias_deg == 1.0
    assert dr.empty_grip_prob == 0.25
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
        0.035,
        0.003,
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
    assert terms_s["smooth_diff"] == pytest.approx(-0.035 * 6.0)
    assert terms_s["smooth_mag"] == pytest.approx(-0.003 * 6.0)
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
