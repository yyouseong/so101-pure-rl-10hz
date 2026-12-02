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
from pure_rl.curriculum import FIRST_LEVEL, LEVELS, PHASE_B_LEVEL, PHASE_C_LEVEL, GatedCurriculum, entropy_floor
from pure_rl.env import (
    DRConfig,
    PureRLPickPlace10HzEnv,
    RESET_STAGES,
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
from pure_rl.train import resolve_gradient_steps

ENV_VERSION = "pure_rl_6dof_10hz_obs66_v1"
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
    "release_touch",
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
        both_jaws=False,
        hold_steps=0,
        q_grip=0.50,
        d3_eef_cube=0.02,
        dxy_eef_cube=0.02,
        dxy_cube_tgt=0.05,
        h_bottom=0.0,
        psi_ee=0.0,
        psi_cube=0.0,
    )
    p0, s0 = compute_potential(PotentialInput(**base))
    p1, s1 = compute_potential(PotentialInput(**{**base, "both_jaws": True, "h_bottom": 0.01}))
    p2, s2 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "h_bottom": 0.04}))
    p3, s3 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "dxy_cube_tgt": 0.0, "h_bottom": 0.02}))
    p4, s4 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "resting_inside": True, "q_grip": 0.15}))
    p5, s5 = compute_potential(PotentialInput(**{**base, "has_lifted": True, "resting_inside": True, "fully_released": True, "dxy_eef_cube": 0.09, "hold_steps": 21}))
    assert [s0, s1, s2, s3, s4, s5] == [0, 1, 2, 3, 4, 5]
    assert p0 < p1 < p2 < p3 < p4 < p5 <= 7.0 + 1e-9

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


def test_ready_only_reset_and_anti_free_milestone() -> None:
    assert RESET_STAGES == ("ready",)
    env = PureRLPickPlace10HzEnv(eval_mode=False, curriculum_enabled=True, seed_offset=25000)
    try:
        for k in range(4):
            obs, info = env.reset(seed=200 + k, options={"reset_stage": "ready"})
            assert obs.shape == (66,) and np.all(np.isfinite(obs))
            assert info["reset_stage"] == "ready"
            # Take a ZeroAction step: must NOT pay free +2.0 lift milestone
            _, rew, _, _, step_info = env.step(np.zeros(6, dtype=np.float32))
            assert step_info["reward_terms"]["milestone"] <= 0.0
            assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
        _, info = env.reset(seed=210)
        assert info["reset_stage"] == "ready"
        with pytest.raises(ValueError):
            env.reset(seed=211, options={"reset_stage": "pre_grasp"})
    finally:
        env.close()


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
        both_jaws=False,
        hold_steps=0,
        q_grip=0.50,
        d3_eef_cube=0.15,
        dxy_eef_cube=0.15,
        dxy_cube_tgt=0.09,
        h_bottom=0.0,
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
    phi_place = _phi(has_lifted=True, h_bottom=0.005, dxy_cube_tgt=0.0)
    phi_rest = _phi(
        has_lifted=True, resting_inside=True, q_grip=0.30, d3_eef_cube=0.04
    )

    def phi_hold(k: int) -> float:
        return _phi(
            has_lifted=True,
            resting_inside=True,
            fully_released=True,
            q_grip=0.40,
            dxy_eef_cube=0.09,
            hold_steps=k,
        )

    assert phi_ready < phi_approach < 1.0 <= phi_grasp < 2.0 <= phi_lift < 3.0 < 4.0 <= phi_place < 5.0 <= phi_rest < 6.0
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

    # Stage 0: C^0-continuous in d_pocket and q_grip, bounded in [0, 0.90] < 1.0 <= Stage 1.
    # Grid spans the far linear-ramp cut-off at d_pocket = 0.22 m (step 0.5 mm).
    ds = np.linspace(0.0, 0.30, 601)
    qs = np.linspace(0.0, 0.65, 131)
    grid = np.array(
        [[_phi(d_pocket=float(d), d3_eef_cube=0.05, q_grip=float(q), psi_ee=0.0) for q in qs] for d in ds]
    )
    assert grid.min() >= 0.0 and grid.max() <= 0.90 + 1e-12 and grid.max() < 1.0
    assert grid.max() == pytest.approx(0.90)  # attained at d = 0 with closed jaws (upper bound is tight)
    assert float(np.max(np.abs(np.diff(grid, axis=0)))) < 0.015  # Lipschitz in d_pocket (<= 30 / m)
    assert float(np.max(np.abs(np.diff(grid, axis=1)))) < 0.006  # Lipschitz in q_grip (<= 0.96 / rad)

    # Multi-scale far-approach distance term: exact formula, in [0, 0.50], strictly decreasing.
    def dist_term(d: float) -> float:
        return 0.25 * (1.0 - min(1.0, max(0.0, d / 0.22))) + 0.25 * float(np.exp(-12.0 * d))

    assert dist_term(0.0) == pytest.approx(0.50) and 0.0 < dist_term(1.0) < 1e-5
    far_ds = np.linspace(0.040, 0.30, 521)  # in_pocket == 0: grip term == 0.05 at q_grip = 0.50
    far = np.array([_phi(d_pocket=float(d), q_grip=0.50, psi_ee=0.0) for d in far_ds])
    np.testing.assert_allclose(far, [dist_term(float(d)) + 0.20 + 0.05 for d in far_ds], rtol=0.0, atol=1e-12)
    assert np.all(np.diff(far) < 0.0)  # strictly decreasing in d_pocket over the whole far range
    # Stronger far gradient than the former 0.50 * exp(-10 d) between 100 mm and 200 mm.
    old_drop = 0.50 * (np.exp(-1.0) - np.exp(-2.0))
    new_drop = _phi(d_pocket=0.10, psi_ee=0.0) - _phi(d_pocket=0.20, psi_ee=0.0)
    assert new_drop == pytest.approx(dist_term(0.10) - dist_term(0.20)) and new_drop > 1.25 * old_drop
    eps = 1e-9
    for d0 in (0.008, 0.040, 0.22):
        for q in (0.05, 0.30, 0.50):
            assert abs(_phi(d_pocket=d0 - eps, q_grip=q) - _phi(d_pocket=d0 + eps, q_grip=q)) < 1e-6
    for q0 in (0.05, 0.15, 0.45):
        for d in (0.005, 0.018, 0.05):
            assert abs(_phi(d_pocket=d, q_grip=q0 - eps) - _phi(d_pocket=d, q_grip=q0 + eps)) < 1e-6
    stage1_min, s1 = _pot(both_jaws=True, h_bottom=0.0, d3_eef_cube=0.05, q_grip=0.0)  # no depth bonus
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
# Phase 2: training-only horizons (eval always 300 steps / 30.0 s)
# =============================================================================
def test_train_vs_eval_horizons() -> None:
    train = PureRLPickPlace10HzEnv(
        eval_mode=False, curriculum_enabled=True, seed_offset=26000, dr_config=DRConfig.clean()
    )
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        assert train.max_steps == ev.max_steps == 300
        assert train.train_max_steps == 150 and train.train_max_steps_phase_c == 180
        assert train.compute_episode_max_steps() == 150
        assert ev.compute_episode_max_steps() == 300

        # Train vs eval: identical 66D observations (t_norm / 30.0 s) and truncation at the train horizon.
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

        # Phase C (by phase name) -> the train horizon expands to 180.
        train.set_curriculum_override("phase_c", {"ready": 1.0}, None, 1.0)
        assert train.compute_episode_max_steps() == 180
        _, info = train.reset(seed=230, options={"reset_stage": "ready"})
        assert train._episode_max_steps == info["episode_max_steps"] == 180
        # Back to phase_a: 150; empty_grip_prob > 0 alone also expands it to 180.
        train.set_curriculum_override("phase_a", {"ready": 1.0}, None, 0.0)
        assert train.compute_episode_max_steps() == 150
        train.set_dr_config(DRConfig.phase_c_ext())
        assert train.compute_episode_max_steps() == 180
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
# Performance-gated DR curriculum (L4 ReadyClean -> L5 PhaseB_DR -> L6 PhaseC_ExtDR) + env override
# =============================================================================
def _feed(cur: GatedCurriculum, stage: str, n_succ: int, n_fail: int, lift_succ: bool = True, lift_fail: bool = False) -> None:
    for _ in range(n_succ):
        assert cur.record_episode(stage, True, lift_succ, level_id=cur.level_id)
    for _ in range(n_fail):
        assert cur.record_episode(stage, False, lift_fail, level_id=cur.level_id)


def test_gated_curriculum_progression_and_override() -> None:
    cfg = load_config()["curriculum"]

    # ---- env override API (picklable plain values)
    env = PureRLPickPlace10HzEnv(eval_mode=False, curriculum_enabled=True, seed_offset=27000)
    ev = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        dr_half = DRConfig.scaled_train(0.5)
        state = env.set_curriculum_override("phase_b", {"ready": 2.0}, dr_half.to_dict(), 0.5, level_id=51)
        assert state["stage_probs"] == {"ready": 1.0} and state["ready_prob"] == pytest.approx(1.0)
        assert env.dr_config == dr_half and env._curriculum_phase == "phase_b" and state["level_id"] == 51
        assert state["dr_scale"] == pytest.approx(0.5)
        env.set_curriculum_override("phase_a", {"ready": 1.0}, None, 0.0, level_id=40)
        assert not env.dr_config.enabled
        obs, info = env.reset(seed=300)
        assert obs.shape == (66,) and info["reset_stage"] == "ready"
        assert info["curriculum_level_id"] == 40
        with pytest.raises(ValueError):
            env.set_curriculum_override("phase_a", {"pre_grasp": 1.0})
        with pytest.raises(ValueError):
            env.set_curriculum_override("phase_a", {"ready": 0.0})
        # Eval envs ignore overrides.
        st_ev = ev.set_curriculum_override("phase_c", {"ready": 1.0}, DRConfig.phase_c_ext().to_dict(), 1.0)
        assert st_ev["ready_prob"] == 1.0 and st_ev["phase"] == "Eval" and not ev.dr_config.enabled
    finally:
        env.close()
        ev.close()

    assert (FIRST_LEVEL, PHASE_B_LEVEL, PHASE_C_LEVEL) == (4, 5, 6) and LEVELS == (4, 5, 6)
    for bad in (-1, 0, 3, 7):
        with pytest.raises(ValueError):
            GatedCurriculum(cfg, start_level=bad)
    with pytest.raises(ValueError):
        GatedCurriculum({"gated": {"phase_b": {"ready_probs": [0.75, 0.85, 0.92, 1.0]}}})
    assert entropy_floor(100, None, 800_000, 0.02, 0.005) == pytest.approx(0.02)
    assert entropy_floor(400_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.02)
    assert entropy_floor(600_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.0125)
    assert entropy_floor(900_000, 400_000, 800_000, 0.02, 0.005) == pytest.approx(0.005)

    # config.yaml levels == built-in defaults (one static level, L4 ReadyClean); default start = L4.
    assert GatedCurriculum(cfg).static_levels == GatedCurriculum({}).static_levels
    cur = GatedCurriculum(cfg)
    assert cur.level == FIRST_LEVEL and [lv.name for lv in cur.static_levels] == ["ReadyClean"]
    END = 985_000

    def floor_now(n: int) -> float:
        return entropy_floor(n, cur.phase_c_start_step, END, 0.02, 0.005)

    cur.start(0)
    ov = pickle.loads(pickle.dumps(cur.override()))  # SubprocVecEnv.env_method payload
    assert ov == cur.override()
    assert ov["phase"] == "phase_a" and ov["dr_scale"] == 0.0 and not cur.dr_config().enabled
    assert ov["stage_probs"] == {"ready": 1.0} and ov["level_id"] == 40
    assert floor_now(5_000) == pytest.approx(0.02)

    # L4 ReadyClean: ready >= .75 (>= 20 eps, >= 10k steps)
    _feed(cur, "ready", 14, 6)  # 0.70
    assert not cur.maybe_advance(1_000_000)
    _feed(cur, "ready", 4, 0)  # 18/24 = 0.75
    assert not cur.maybe_advance(9_999)  # min_steps_per_level
    assert cur.maybe_advance(50_000) and cur.level == PHASE_B_LEVEL == 5 and cur.substep == 0
    assert all(s["n"] == 0.0 for s in cur.stage_stats().values())  # windows cleared
    assert not cur.record_episode("ready", True, True, level_id=40)  # stale level ignored

    # L5 PhaseB_DR sub-steps: (>= 25k steps AND ready >= .70) OR >= 60k steps
    ov = cur.override()
    assert ov["phase"] == "phase_b" and ov["dr_scale"] == pytest.approx(0.25) and ov["level_id"] == 50
    assert ov["stage_probs"] == {"ready": 1.0}
    assert cur.dr_config() == DRConfig.scaled_train(0.25)
    _feed(cur, "ready", 14, 6)  # 0.70
    assert not cur.maybe_advance(50_000 + 24_999)
    assert cur.maybe_advance(75_000) and (cur.level, cur.substep) == (5, 1)
    assert cur.dr_scale() == pytest.approx(0.50)
    assert cur.level_start_step == 50_000  # level anchor unchanged by sub-steps
    assert not cur.maybe_advance(75_000 + 59_999)  # no episodes, below the time-out
    assert cur.maybe_advance(135_000) and (cur.level, cur.substep) == (5, 2)  # time-out advance
    assert cur.dr_scale() == pytest.approx(0.75)
    _feed(cur, "ready", 20, 0)
    assert cur.maybe_advance(160_000) and (cur.level, cur.substep) == (5, 3)
    assert cur.dr_config() == DRConfig.phase_b_std()
    assert cur.phase_c_start_step is None and floor_now(184_999) == pytest.approx(0.02)  # L4..L5: 0.02
    _feed(cur, "ready", 20, 0)
    assert cur.maybe_advance(185_000) and cur.level == PHASE_C_LEVEL == 6

    # L6 PhaseC_ExtDR: extended DR, never advances; entropy floor anneals 0.02 -> 0.005
    ov = cur.override()
    assert ov["phase"] == "phase_c" and ov["stage_probs"] == {"ready": 1.0} and ov["dr_scale"] == 1.0
    assert cur.dr_config().empty_grip_prob > 0.0 and cur.phase_c_start_step == 185_000
    assert floor_now(185_000) == pytest.approx(0.02)
    assert floor_now(585_000) == pytest.approx(0.0125)
    assert floor_now(END) == pytest.approx(0.005) and floor_now(END + 50_000) == pytest.approx(0.005)
    _feed(cur, "ready", 40, 0)
    assert not cur.maybe_advance(10_000_000)
    assert [h[1:] for h in cur.history] == [(4, 0), (5, 0), (5, 1), (5, 2), (5, 3), (6, 0)]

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
# Configurable Phase C DR (curriculum.phase_c_* keys)
# =============================================================================
POLISH_PHASE_C_KEYS: dict[str, Any] = {
    "phase_c_xy_bias_max_m": 0.0075,
    "phase_c_xy_jitter_std_m": 0.0015,
    "phase_c_yaw_bias_max_deg": 15.0,
    "phase_c_friction_scale_range": [0.60, 1.40],
    "phase_c_mass_scale_range": [0.85, 1.15],
    "phase_c_latency_ms_range": [0.0, 100.0],
    "phase_c_vel_scale_range": [0.60, 1.00],
    "phase_c_zero_bias_deg": 1.0,
    "phase_c_empty_grip_prob": 0.30,
    "phase_c_rigid_q5_aug_prob": 0.50,
}


def test_configurable_phase_c_dr() -> None:
    base = load_config()
    cur_cfg = {**base["curriculum"], **POLISH_PHASE_C_KEYS}

    # ---- (1) Phase C DR from the phase_c_* keys via GatedCurriculum (Level 6).
    cur6 = GatedCurriculum(cur_cfg, start_level=PHASE_C_LEVEL)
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
    # Levels below Phase C are untouched by the phase_c_* keys.
    assert GatedCurriculum(cur_cfg, start_level=PHASE_B_LEVEL).dr_config() == DRConfig.scaled_train(0.25)

    # ---- (2) default config.yaml (and an empty config) keep the original Phase C defaults.
    for cfg_cur in (base["curriculum"], {}):
        d6 = GatedCurriculum(cfg_cur, start_level=PHASE_C_LEVEL).dr_config()
        assert d6 == DRConfig.phase_c_ext()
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
        GatedCurriculum({"phase_c_friction_scale_range": [0.6]})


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

    # ---- (1) --config Phase C DR (phase_c_* keys of a custom config) inside every DR mode.
    polish_cfg = load_config()
    polish_cfg["curriculum"].update(POLISH_PHASE_C_KEYS)
    polish_config_path = tmp_path / "config_phase_c.yaml"
    polish_config_path.write_text(yaml.safe_dump(polish_cfg, sort_keys=False), encoding="utf-8")
    polish_dr = phase_c_dr_for_config(polish_config_path)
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
            config_path=polish_config_path,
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
        assert run_cfg["teacher_environment_version"] == TEACHER_ENV_VERSION
        assert metrics["teacher_environment_version"] == TEACHER_ENV_VERSION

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
# EntropyFloorCallback: floor + optional max_ent_coef ceiling
# =============================================================================
def test_entropy_floor_callback_max_ent_coef_clamp(tmp_path: Path) -> None:
    import math

    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv

    from pure_rl.train import EntropyFloorCallback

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
        model = SAC(
            "MlpPolicy",
            vec,
            learning_rate=1e-3,
            batch_size=8,
            buffer_size=1000,
            learning_starts=4,
            gradient_steps=4,
            ent_coef="auto_0.2",
            target_entropy=-2.0,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=20655,  # DEV/training-range reset seeds only
            verbose=0,
        )
        # Low-entropy actor (state-independent log_std = -2.2): the squashed policy entropy is far
        # below target_entropy = -2.0, so SAC's ent-coef loss pushes ent_coef UP on every update.
        with torch.no_grad():
            model.policy.actor.log_std.weight.zero_()
            model.policy.actor.log_std.bias.fill_(-2.2)
        model.environment_version = ENV_VERSION

        class _Probe(BaseCallback):
            def __init__(self) -> None:
                super().__init__()
                self.records: list[dict[str, Any]] = []

            def _on_step(self) -> bool:
                self.records.append(
                    {"t": int(self.num_timesteps), "log_ent": float(self.model.log_ent_coef.detach().item())}
                )
                return True

        # ---- (1) the ceiling binds: ent_coef 0.2 (> 0.05) is clamped to 0.05 once learning starts.
        ceil_cb = EntropyFloorCallback(
            min_ent_coef=0.005, min_ent_coef_final=0.005, max_ent_coef=0.05, log_interval_steps=1
        )
        probe = _Probe()
        model.learn(total_timesteps=16, callback=CallbackList([ceil_cb, probe]))
        assert model._n_updates > 0
        clamped = [r for r in probe.records if r["t"] >= model.learning_starts]
        assert clamped
        for r in clamped:
            assert math.exp(r["log_ent"]) == pytest.approx(0.05, rel=1e-5), r
        final_ent = math.exp(float(model.log_ent_coef.detach().item()))
        assert final_ent == pytest.approx(0.05, rel=1e-5)  # _on_training_end clamp

        # Logged floor / ceiling on a manual callback step.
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
        # Floor: a too-small ent_coef is lifted to the floor.
        with torch.no_grad():
            model.log_ent_coef.fill_(math.log(0.001))
        log_cb.on_step()
        assert math.exp(float(model.log_ent_coef.detach().item())) == pytest.approx(0.005, rel=1e-6)

        # ---- (2) saved artifact: plain SAC zip, CPU load with custom_objects=None.
        model.save(str(tmp_path / "ent_clamped"))
        reloaded = SAC.load(str(tmp_path / "ent_clamped.zip"), env=env, device="cpu", custom_objects=None)
        assert type(reloaded) is SAC and type(reloaded.policy).__module__.startswith("stable_baselines3.")
        assert reloaded.environment_version == ENV_VERSION
        assert float(reloaded.target_entropy) == -2.0
        load_policy_cpu(tmp_path / "ent_clamped.zip", env)  # version-checked single-env deploy loader
    finally:
        vec.close()
        env.close()


# =============================================================================
# Teacher check (91D privileged only) + DAgger -> [512, 512] 66D student
# =============================================================================
def test_teacher_check_and_dagger_512_gate1(tmp_path: Path) -> None:
    import json

    import yaml

    from pure_rl.distill import DAggerDataset, load_teacher, run_distillation
    from pure_rl.observation import OBS_MODES, expected_version_for_obs_mode, obs_size_for_obs_mode

    # ---- (0) obs_mode -> version / size mapping (66D actor + 91D teacher only).
    assert OBS_MODES == ("actor_66d", "privileged")
    assert expected_version_for_obs_mode("actor_66d") == ENV_VERSION
    assert expected_version_for_obs_mode("privileged") == TEACHER_ENV_VERSION
    assert (obs_size_for_obs_mode("actor_66d"), obs_size_for_obs_mode("privileged")) == (66, 91)
    for bad in ("bogus", "privileged_76d"):
        with pytest.raises(ValueError):
            expected_version_for_obs_mode(bad)
        with pytest.raises(ValueError):
            PureRLPickPlace10HzEnv(eval_mode=True, obs_mode=bad)

    # ---- (1) tiny 91D SAC("MlpPolicy") teacher (training seed >= 20000, never Seed 0..9).
    env91 = PureRLPickPlace10HzEnv(eval_mode=True, obs_mode="privileged")
    try:
        teacher = SAC(
            "MlpPolicy",
            env91,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [32, 32], "n_critics": 3},
            device="cpu",
            seed=20961,
            verbose=0,
        )
        teacher.environment_version = TEACHER_ENV_VERSION
        teacher.save(str(tmp_path / "teacher91"))
        # Same 91D network but a wrong version tag -> refused as a teacher.
        teacher.environment_version = ENV_VERSION
        teacher.save(str(tmp_path / "teacher91_badver"))
    finally:
        env91.close()
    t_zip = tmp_path / "teacher91.zip"
    t_loaded = load_teacher(t_zip, "cpu")
    assert type(t_loaded) is SAC and t_loaded.environment_version == TEACHER_ENV_VERSION
    with pytest.raises(ValueError):
        load_teacher(tmp_path / "teacher91_badver.zip", "cpu")

    rng = np.random.default_rng(20960)
    ds = DAggerDataset(capacity=8)
    assert ds.obs_priv.shape == (8, PRIVILEGED_OBS_SIZE) and ds.obs is ds.obs_priv and ds.obs_91d is ds.obs_priv
    with pytest.raises(ValueError):
        ds.add_batch(rng.uniform(-1.0, 1.0, (2, 76)).astype(np.float32), np.zeros((2, 6), dtype=np.float32))

    # ---- (2) run_distillation: 91D teacher -> [512, 512] 66D student (actor only).
    common: dict[str, Any] = dict(
        dr_mode="polish_mix",
        net_arch=[512, 512],
        iterations=1,
        episodes_per_iter=2,
        epochs_per_iter=2,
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
    metrics = run_distillation(teacher_path=t_zip, run_name="dagger_512", **common)
    out = tmp_path / "dagger_512"
    for name in ("policy_best.zip", "policy_final.zip", "distill_history.csv", "metrics.json", "run_config.yaml"):
        assert (out / name).is_file(), name
    assert metrics["environment_version"] == ENV_VERSION
    assert metrics["teacher_environment_version"] == TEACHER_ENV_VERSION
    assert 0 < metrics["dataset_size"] <= 2 * 15
    assert not any(k.startswith("critic_") for k in metrics)
    mjson = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    run_cfg = yaml.safe_load((out / "run_config.yaml").read_text(encoding="utf-8"))["distillation"]
    for blob in (mjson, run_cfg):
        assert blob["teacher_environment_version"] == TEACHER_ENV_VERSION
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
        run_distillation(teacher_path=out / "policy_final.zip", run_name="dagger_512_bad", **common)
    assert not (tmp_path / "dagger_512_bad").exists()
