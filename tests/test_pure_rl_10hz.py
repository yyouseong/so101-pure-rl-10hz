"""Unit tests for the Week-11-aligned 10 Hz 6-DOF Pick-and-Place pure-RL package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC

from pure_rl.env import (
    DRConfig,
    PureRLPickPlace10HzEnv,
    RESET_STAGES,
    compute_curriculum_schedule,
)
from pure_rl.evaluate import load_policy_cpu
from pure_rl.observation import OBSERVATION_SIZE
from pure_rl.reward import PotentialInput, RewardStepInput, compute_potential, compute_step_reward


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
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": [64, 64]},
            device="cpu",
            seed=42,
            verbose=0,
        )
        model.environment_version = env.environment_version
        save_path = tmp_path / "policy_test"
        model.save(str(save_path))
        loaded = load_policy_cpu(tmp_path / "policy_test.zip", env)
        obs, _ = env.reset(seed=110)
        a1, _ = model.predict(obs, deterministic=True)
        a2, _ = loaded.predict(obs, deterministic=True)
        assert a1.shape == (6,) and np.allclose(a1, a2, atol=1e-6)
    finally:
        env.close()
