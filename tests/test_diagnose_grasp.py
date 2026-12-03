"""Smoke test of the grasp diagnosis (metrics only)."""

from stable_baselines3 import SAC

from pure_rl.diagnose_grasp import diagnose_episode, summarize
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv


def test_diagnose_episode_rows_and_summary() -> None:
    env = PureRLPickPlace20HzEnv(dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        env.max_steps = 8
        model = SAC("MlpPolicy", env, buffer_size=100, policy_kwargs={"net_arch": [8]}, device="cpu", seed=0)
        rows = [diagnose_episode(env, model, seed) for seed in (100, 101)]
    finally:
        env.close()
    for r in rows:
        assert 1 <= r["steps"] <= 8
        assert r.get("same_sample_enclosed_steps", 0) <= r["steps"]
    s = summarize(rows)
    assert s["episodes"] == 2 and 0.0 <= s["both_jaw_episode_rate"] <= 1.0
    assert s["full_step_saved_pose_ok"] <= s["full_step_candidates"]
