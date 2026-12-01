"""Inspect the 10 Hz 6-DOF Pick-and-Place task and Gymnasium interface (Week 11 §4 equivalent)."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import RESET_STAGES, PureRLPickPlace10HzEnv
from .observation import OBSERVATION_SIZE
from .reward import REWARD_VERSION


def main() -> None:
    environment = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        check_env(environment, skip_render_check=True)
        obs, info = environment.reset(seed=100)
        print("environment_version:", environment.environment_version)
        print("observation:", environment.observation_space)
        print("action:", environment.action_space)
        print("reward version:", REWARD_VERSION, "| weights:", environment.reward_weights.as_dict())
        print(
            "episode horizon (eval):",
            environment._episode_max_steps,
            "| train per-stage:",
            environment.train_stage_max_steps,
            "| ready_phase_c:",
            environment.ready_phase_c_max_steps,
        )
        assert environment._episode_max_steps == environment.max_steps == 300
        assert obs.shape == (OBSERVATION_SIZE,) and obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        print("spawn_xy:", np.round(info["spawn_xy"], 4), "yaw_rad:", round(info["spawn_yaw_rad"], 4))
        print("initial tcp_cmd:", np.round(environment.cmd_state.tcp_cmd, 6))
        print("initial phi:", round(info["phi"], 4), "stage:", info["stage_idx"])

        # ZeroAction invariant check
        q_before = environment.cmd_state.q_cmd.copy()
        obs0, rew0, term0, trunc0, info0 = environment.step(np.zeros(6, dtype=np.float32))
        zero_dq = float(np.max(np.abs(environment.cmd_state.q_cmd - q_before)))
        assert zero_dq < 1e-9, f"ZeroAction moved q_cmd by {zero_dq}"
        assert abs(sum(info0["reward_terms"].values()) - rew0) < 1e-12
        print(f"ZeroAction max |dq_cmd|: {zero_dq:.2e} (OK)")

        # Non-zero 1-step action check
        obs, info = environment.reset(seed=100)
        tcp_before = environment.shield.fk_tcp(environment.get_q_meas()).copy()
        action = np.array([0.5, -0.25, -0.5, 0.25, 0.1, -0.2], dtype=np.float32)
        obs, reward, terminated, truncated, info = environment.step(action)
        tcp_after = environment.shield.fk_tcp(environment.get_q_meas()).copy()
        terms = info["reward_terms"]
        assert abs(sum(terms.values()) - reward) < 1e-12, "sum(reward_terms) != reward"

        print("test action:", action)
        print("requested delta TCP (m):", np.round(action[:3] * environment.shield.action_scale[:3], 6))
        print("measured delta TCP (m):", np.round(tcp_after - tcp_before, 6))
        print("reward terms:", {k: round(v, 5) for k, v in terms.items()})
        print("reward:", round(reward, 6), "| sum(terms):", round(sum(terms.values()), 6))
        print("terminated/truncated:", terminated, truncated)
        print("Reward check OK")
        print("Gymnasium API OK")
    finally:
        environment.close()

    # Phase 2C training-only bridge resets (DEV seeds only; eval always resets to ready / 300 steps).
    assert RESET_STAGES == (
        "ready",
        "pre_grasp",
        "grasp_pocket",
        "grasp_closed",
        "grasped_lifted",
        "above_target",
        "soft_drop_release",
    )
    train_env = PureRLPickPlace10HzEnv(eval_mode=False, curriculum_enabled=True, seed_offset=25000)
    try:
        for stage in ("pre_grasp", "grasp_pocket", "grasp_closed"):
            hits = 0
            for seed in range(100, 108):  # DEV seeds 100..107 (Seed 0..9 stays sealed)
                _, info = train_env.reset(seed=int(seed), options={"reset_stage": stage})
                if info["reset_stage"] != stage:
                    continue
                hits += 1
                assert info["episode_max_steps"] == 90
                _, rew, _, _, step_info = train_env.step(np.zeros(6, dtype=np.float32))
                assert step_info["reward_terms"]["milestone"] <= 0.0, "free lift milestone"
                assert abs(sum(step_info["reward_terms"].values()) - rew) < 1e-12
            print(f"bridge reset {stage:>13s}: {hits}/8 DEV seeds (horizon 90, ZeroAction milestone <= 0 OK)")
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
