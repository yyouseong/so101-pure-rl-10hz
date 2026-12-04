"""Unit tests for the Week-11-aligned 20 Hz 6-DOF Pick-and-Place pure-RL package."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC

import pure_rl.evaluate as evaluate_mod
from pure_rl import gates as G
from pure_rl.reward import CUBE_HALF, closeness
from pure_rl.action import FRAME_SKIP, MAX_JOINT_DELTA_RAD, READY_QPOS, driver_rate_limit
from pure_rl.env import (
    DRConfig,
    PureRLPickPlace20HzEnv,
    RESET_STAGES,
    load_config,
)
from pure_rl.evaluate import DEV_SEEDS, evaluate_policy_on_seeds, load_policy_cpu
from pure_rl.inspect_environment import main as inspect_environment
from pure_rl.observation import ACTOR_FRAME_DIM, ACTOR_OBS_SIZE, HISTORY_SNAP_DIM, PRIVILEGED_OBS_SIZE, TEACHER_ENV_VERSION
from pure_rl.timing import DT, MAX_STEPS

ENV_VERSION = "pure_rl_6dof_20hz_v3"


def test_environment_inspection_reports_current_contract(capsys) -> None:
    inspect_environment()
    report = capsys.readouterr().out
    assert ENV_VERSION in report
    assert "episode horizon: 600" in report
    assert "Gymnasium API OK" in report


def test_check_env_and_1d_obs_space() -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        check_env(env, skip_render_check=True)
        assert env.observation_space.shape == (ACTOR_OBS_SIZE,)
        assert env.observation_space.dtype == np.float32
        assert env.action_space.shape == (6,)
        obs, info = env.reset(seed=100)
        assert obs.shape == (ACTOR_OBS_SIZE,) and obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert info["reset_stage"] == "ready"
        # Replicate padding at t=0: hist(t-1) == hist(t-2)
        assert np.allclose(obs[ACTOR_FRAME_DIM:ACTOR_FRAME_DIM + HISTORY_SNAP_DIM], obs[-HISTORY_SNAP_DIM:], atol=1e-7)
    finally:
        env.close()


def test_official_seeds_sealed() -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        for s in range(10):
            with pytest.raises(ValueError):
                env.reset(seed=s)
    finally:
        env.close()


def test_zero_action_invariant_and_zero_success() -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        obs, _ = env.reset(seed=105)
        np.testing.assert_array_equal(env.get_q_meas(), READY_QPOS)
        for _ in range(30):
            obs, rew, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
            assert abs(sum(info["reward_terms"].values()) - rew) < 1e-12
            assert not info["is_success"]
            assert not term and not trunc
    finally:
        env.close()


def test_action_uses_measured_joints_and_driver_ticks(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=102)
        action = np.array([0, 0, 0, 0, 0, 1.0])
        q_meas = env.get_q_meas()
        initial_ctrl = env.data.ctrl[env.act_ids].copy()
        env.q_target = env.action_interface.ranges[:, 0].copy()
        expected = env.action_interface.compute_target(
            env.data.qpos, action, q_meas, env.action_interface.eef_base(env.data)
        )
        commands = []
        step = mujoco.mj_step

        def record(model, data):
            commands.append(data.ctrl[env.act_ids].copy())
            step(model, data)

        monkeypatch.setattr(mujoco, "mj_step", record)
        _, _, _, _, info = env.step(action)
        assert not info["ik_rejected"] and not info["collision_rejected"]
        np.testing.assert_allclose(env.q_target, expected.q_target)
        assert len(commands) == FRAME_SKIP
        command = initial_ctrl
        for index, actual in enumerate(commands):
            if index % env._driver_substeps == 0:
                command = driver_rate_limit(command, env.q_target, env._driver_dt)
            np.testing.assert_allclose(actual, command)
    finally:
        env.close()


def test_action_collision_rejection_keeps_previous_target(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=102)
        previous = env.q_target.copy()
        monkeypatch.setattr(env.action_interface, "touches_environment", lambda *args: True)
        _, _, _, _, info = env.step(np.ones(6))
        assert info["collision_rejected"]
        assert not info["episode_collision"]
        np.testing.assert_array_equal(env.q_target, previous)
    finally:
        env.close()


def test_collision_retries_the_week11_scales_before_rejecting(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=102)
        interface = env.action_interface
        q_meas = env.get_q_meas()
        action = np.array([0, 0, 0, 0, 0, 1.0])
        # Refuse any gripper change larger than 0.3 of the full step: scale 0.25 is the largest clear one.
        limit = 0.3 * MAX_JOINT_DELTA_RAD
        monkeypatch.setattr(interface, "touches_environment", lambda qpos, q: abs(q[5] - q_meas[5]) > limit + 1e-9)
        res = interface.compute_target(env.data.qpos, action, q_meas, interface.eef_base(env.data))
        assert not res.collision_rejected
        assert res.q_target[5] == pytest.approx(min(q_meas[5] + 0.25 * MAX_JOINT_DELTA_RAD, interface.ranges[5, 1]))
    finally:
        env.close()


def test_collision_query_covers_rate_limited_driver_commands(monkeypatch) -> None:
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=102)
        interface = env.action_interface
        command = env.get_q_meas().copy()
        wrist_flex = np.array([0, 0, 0, 1.0, 0, 0])
        target = interface.compute_target(
            env.data.qpos, wrist_flex, env.get_q_meas(), interface.eef_base(env.data)
        ).q_target
        queried = []

        def contact_between(qpos, q):
            # Only poses strictly between the command and the new target touch.
            queried.append(q.copy())
            return command[3] < q[3] < target[3]

        monkeypatch.setattr(interface, "touches_environment", contact_between)
        previous = env.q_target.copy()
        _, _, _, _, info = env.step(wrist_flex)
        assert info["collision_rejected"]
        np.testing.assert_array_equal(env.q_target, previous)
        assert len(queried) > 2

        # When the previous target's driver path also touches, the measured pose is held.
        env.q_target = target.copy()
        command = env.get_q_meas().copy()
        _, _, _, _, info = env.step(wrist_flex)
        assert info["collision_rejected"]
        np.testing.assert_array_equal(env.q_target, command)
    finally:
        env.close()


def test_ready_only_reset() -> None:
    assert RESET_STAGES == ("ready",)
    env = PureRLPickPlace20HzEnv(eval_mode=False, seed_offset=25000)
    try:
        for k in range(4):
            obs, info = env.reset(seed=200 + k, options={"reset_stage": "ready"})
            assert obs.shape == (ACTOR_OBS_SIZE,) and np.all(np.isfinite(obs))
            assert info["reset_stage"] == "ready"
            _, rew, _, _, step_info = env.step(np.zeros(6, dtype=np.float32))
            assert step_info["reward_terms"]["success"] == 0.0
            assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
        _, info = env.reset(seed=210)
        assert info["reset_stage"] == "ready"
        with pytest.raises(ValueError):
            env.reset(seed=211, options={"reset_stage": "pre_grasp"})
    finally:
        env.close()


def test_standard_sb3_sac_save_and_cpu_load(tmp_path: Path) -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        assert env.environment_version == ENV_VERSION
        training = load_config()["training"]
        assert training["network_architecture"] == [128, 128]
        assert training["ent_coef"] == "auto_0.1"
        assert training["train_freq"] == 1
        assert training["learning_starts"] == 5000
        assert training["batch_size"] == 256 and training["learning_rate"] == 0.0003
        assert training["gamma"] == env.gamma == 0.99
        assert training["tau"] == 0.005

        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=10,
            batch_size=16,
            buffer_size=200,
            policy_kwargs={"net_arch": training["network_architecture"]},
            ent_coef=training["ent_coef"],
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
        assert loaded.observation_space.shape == (ACTOR_OBS_SIZE,)
        assert loaded.action_space.shape == (6,)
        assert loaded.policy.critic.n_critics == model.policy.critic.n_critics == 2
        assert float(loaded.target_entropy) == -float(env.action_space.shape[0])
        assert abs(float(torch.exp(loaded.log_ent_coef.detach()).item()) - 0.1) < 1e-6
        loaded_v = load_policy_cpu(zip_path, env)  # version-checked deploy loader

        obs, _ = env.reset(seed=110)
        for _ in range(5):
            assert obs.shape == (ACTOR_OBS_SIZE,) and obs.dtype == np.float32
            a1, _ = model.predict(obs, deterministic=True)
            a2, _ = loaded.predict(obs, deterministic=True)
            a3, _ = loaded_v.predict(obs, deterministic=True)
            assert a1.shape == (6,) and np.allclose(a1, a2, atol=1e-6) and np.allclose(a1, a3, atol=1e-6)
            obs, _, term, trunc, _ = env.step(a1)
            if term or trunc:
                break
    finally:
        env.close()


@pytest.mark.parametrize("eval_mode", [True, False])
def test_episode_horizon_is_thirty_physical_seconds(eval_mode: bool) -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=eval_mode)
    try:
        _, info = env.reset(seed=101)
        assert info["episode_max_steps"] == MAX_STEPS == 600
        for step in range(1, MAX_STEPS + 1):
            obs, reward, terminated, truncated, info = env.step(np.zeros(6))
            assert env.data.time == pytest.approx(step * DT)
            assert not terminated
            assert truncated is (step == MAX_STEPS)
        assert env.data.time == pytest.approx(30.0)
        assert obs[ACTOR_FRAME_DIM - 1] == pytest.approx(1.0)
    finally:
        env.close()


# =============================================================================
# Phase 2B: parallel [VAL] / gate evaluation is bit-identical to the sequential path
# =============================================================================
def test_parallel_eval_bit_identical(tmp_path: Path) -> None:
    env = PureRLPickPlace20HzEnv(eval_mode=True)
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
        for mode, drc in (("clean", DRConfig.clean()), ("latency", DRConfig.latency())):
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
            assert all(not r["is_success"] for r in r0_par)
            # Sealed seeds stay sealed inside workers too.
            with pytest.raises(ValueError):
                evaluate_policy_on_seeds(
                    model=None, environment=env, seeds=[0, 1], mode_name="x", dr_config=DRConfig.clean(), eval_pool=pool
                )
    finally:
        torch.set_num_threads(n_threads)
        env.close()


# =============================================================================
# Phase 2B Plan B: privileged 82D teacher obs + strict version isolation
# =============================================================================
def test_privileged_obs_priv_and_version_isolation(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError):
        PureRLPickPlace20HzEnv(eval_mode=True, obs_mode="bogus")
    env = PureRLPickPlace20HzEnv(eval_mode=True, obs_mode="privileged")
    env66 = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        assert env.observation_space.shape == (PRIVILEGED_OBS_SIZE,) == (85,)
        assert env.observation_space.dtype == np.float32
        assert env.environment_version == TEACHER_ENV_VERSION == "pure_rl_6dof_20hz_teacher_v8"
        # Default actor stays exactly as before.
        assert env66.observation_space.shape == (ACTOR_OBS_SIZE,) and env66.environment_version == ENV_VERSION
        check_env(env, skip_render_check=True)

        obs, _ = env.reset(seed=101)
        obs66, _ = env66.reset(seed=101)
        assert obs.shape == (PRIVILEGED_OBS_SIZE,) and obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert np.array_equal(obs[:ACTOR_OBS_SIZE], env.get_last_actor_obs())
        assert np.array_equal(obs[:ACTOR_OBS_SIZE], obs66)  # bit-identical to the actor env
        assert np.array_equal(obs66, env66.get_last_actor_obs())
        cube = env.data.body("object_cube")
        fingertip = env.data.site("moving_fingertip")
        tcp = env.data.site("gripperframe")
        d0 = env._pair_distance()
        assert env._potential.d0 == d0
        # The grip vector follows cube position, velocity and the two yaw features.
        grip_vector_start = ACTOR_OBS_SIZE + 3 + 3 + 2
        rng = np.random.default_rng(11)
        for _ in range(12):
            a = rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
            obs, rew, term, trunc, info = env.step(a)
            obs66, rew66, term66, trunc66, _ = env66.step(a)
            assert obs.shape == (PRIVILEGED_OBS_SIZE,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs)) and np.all(obs >= -1.0) and np.all(obs <= 1.0)
            assert np.array_equal(obs[:ACTOR_OBS_SIZE], env.get_last_actor_obs())
            assert np.array_equal(obs[:ACTOR_OBS_SIZE], obs66)
            assert rew == rew66 and term == term66 and trunc == trunc66
            cube_to_tip = cube.xpos - fingertip.xpos
            expected = np.clip(cube_to_tip / env._obs_builder.workspace_span, -1.0, 1.0)
            np.testing.assert_allclose(obs[grip_vector_start : grip_vector_start + 3], expected)
            assert info["stage_idx"] == 0
            approach = closeness(env._pair_distance(), d0)
            if env.reward_version in ("v21-fit", "v21-fit-align"):
                gap = float(np.linalg.norm(env._gripperframe() - env._moving_fingertip()))
                approach *= min(gap / (2 * CUBE_HALF), 1.0)
                if env.reward_version == "v21-fit":
                    assert info["potential_terms"] == {"fit_approach": pytest.approx(approach)}
                else:
                    axis = env._closing_axis()
                    cube_rot = env.data.xmat[env.mon.cube_bid].reshape(3, 3)
                    cos_theta = max(abs(axis @ cube_rot[:, 0]), abs(axis @ cube_rot[:, 1])) / np.linalg.norm(axis)
                    assert info["potential_terms"] == {"aligned_fit_approach": pytest.approx(approach * cos_theta**2)}
            else:
                assert info["potential_terms"]["approach"] == pytest.approx(approach)
            if term or trunc:
                break
        # The returned copy cannot alias env state.
        snap = env.get_last_actor_obs()
        snap[:] = 5.0
        assert np.all(env.get_last_actor_obs() <= 1.0)

        # A 82D teacher zip is NEVER accepted as the 57D deploy policy.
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
    monkeypatch.setattr(evaluate_mod, "PureRLPickPlace20HzEnv", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "load_policy_cpu", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "evaluate_policy_on_seeds", _forbidden_eval)
    for extra in (["--official-seeds"], ["--gates", "2"], ["--gates", "0,1"], ["--official-seeds", "--gates", "5"]):
        monkeypatch.setattr(sys, "argv", ["evaluate", "--policy", str(dummy), "--obs-mode", "privileged", *extra])
        with pytest.raises(SystemExit) as exc:
            evaluate_mod.main()
        assert exc.value.code == 2, extra


# =============================================================================
# Phase 2B Plan B: online DAgger 82D teacher -> standard 57D SB3 SAC student
# =============================================================================
def test_dagger_distill_smoke_gate1_compatible(tmp_path: Path) -> None:
    from pure_rl.distill import dagger_beta, run_distillation


    tenv = PureRLPickPlace20HzEnv(eval_mode=True, obs_mode="privileged")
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
    assert 0 < metrics["dataset_size"] <= 2 * MAX_STEPS
    assert metrics["environment_version"] == ENV_VERSION and metrics["best_iteration"] == 0
    assert metrics["history"][0]["teacher_action_frac"] == 1.0
    assert [dagger_beta(i) for i in range(3)] == [1.0, 0.0, 0.0]
    assert len((out / "distill_history.csv").read_text(encoding="utf-8").strip().splitlines()) == 2

    env66 = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        for name in ("policy_best.zip", "policy_final.zip"):
            student = SAC.load(str(out / name), env=env66, device="cpu", custom_objects=None)
            assert type(student) is SAC
            assert student.environment_version == ENV_VERSION
            assert student.observation_space.shape == (ACTOR_OBS_SIZE,)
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

    # A 57D student (or any non-teacher zip) is refused as a teacher, before any output is written.
    with pytest.raises(ValueError):
        run_distillation(teacher_path=out / "policy_final.zip", run_name="dagger_bad", **common)
    assert not (tmp_path / "dagger_bad").exists()
