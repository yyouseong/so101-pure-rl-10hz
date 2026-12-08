"""hs13 (floor tolerance): short robot floor touches allowed by the judge, hs12's hold pay, floor cost after the lift."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs12 as H12
from pure_rl import reward_hs13 as H13
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge, StepFacts
from pure_rl.observation import ACTOR_OBS_SIZE
from tests.test_hs11_reward import SLOT

FLOOR_SLOT = ACTOR_OBS_SIZE + 19  # [flag(floor), flag(placed)] sit just before the reference block (SLOT - 4)


@pytest.fixture(scope="module")
def hs13_config():
    path = PACKAGE_DIR / "config_hs13.yaml"
    hs13, hs12 = load_config(path), load_config(PACKAGE_DIR / "config_hs12.yaml")
    assert hs13["reward_version"] == "hs13"
    assert hs13["task"]["floor_touch_steps"] == 5 and hs13["task"]["floor_depth_mm"] == 3.0
    for c in (hs13, hs12):
        c.pop("reward_version")
        c["task"] = {k: v for k, v in c["task"].items() if k not in ("floor_touch_steps", "floor_depth_mm")}
    assert hs13 == hs12
    return path


def _facts(touch: bool, depth: float = 0.2) -> StepFacts:
    return StepFacts(cube_floor=True, robot_cube=False, robot_obstacle=touch, robot_floor=touch,
                     robot_floor_depth_mm=depth if touch else 0.0)


def test_judge_allows_five_steps_and_fails_on_the_sixth() -> None:
    j = PickPlaceJudge(floor_run_limit=5, floor_depth_mm=3.0)
    for _ in range(5):
        j.advance(_facts(True))
        assert j.failure_reason == ""
    j.advance(_facts(False))
    assert j.floor_run == 0 and j.failure_reason == ""  # leaving the floor resets the run
    for k in range(6):
        j.advance(_facts(True))
    assert j.failure_reason == "floor_contact" and j.max_floor_run == 6 and j.floor_touch_steps == 11


def test_judge_fails_a_deep_contact_at_once_and_strict_is_unchanged() -> None:
    j = PickPlaceJudge(floor_run_limit=5, floor_depth_mm=3.0)
    j.advance(_facts(True, depth=3.2))
    assert j.failure_reason == "floor_contact"
    strict = PickPlaceJudge()
    strict.advance(_facts(True))
    assert strict.failure_reason == "floor_contact" and strict.floor_touch_steps == 1


def test_floor_cost_only_after_the_lift_and_success_after_touches_pays() -> None:
    before, t0 = H13.lifted_floor_reward(0.0, 0.0, 0.0, success=False, failed=False, floor_contact=True, lifted_before=False)
    assert before == 0.0 and t0["floor"] == 0.0
    after, t1 = H13.lifted_floor_reward(0.0, -0.03, 0.0, success=False, failed=False, floor_contact=True, lifted_before=True)
    assert after == pytest.approx(-H12.FLOOR_PENALTY - 3.0)
    win, t2 = H13.lifted_floor_reward(0.0, 0.0, 1.0, success=True, failed=False, floor_contact=False, lifted_before=True,
                                      floor_touched=False)
    assert t2["success"] == 100.0 and win == pytest.approx(100.0 + H12.HOLD_PAY)


def test_hs13_env_floor_run_is_observed_and_tolerated(hs13_config) -> None:
    from pure_rl.observation import HS12_TEACHER_ENV_VERSION, HS13_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs13") == HS13_TEACHER_ENV_VERSION != HS12_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs13_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS13_TEACHER_ENV_VERSION
        rng = np.random.default_rng(5)
        touched_and_went_on = False
        for seed in (101, 102, 103):
            env.reset(seed=seed)
            for _ in range(400):
                a = rng.uniform(-1, 1, 6).astype(np.float32)
                a[2] = -1.0
                obs, reward, terminated, truncated, info = env.step(a)
                j = env.judge
                assert obs[FLOOR_SLOT] == pytest.approx(2 * j.floor_run / 6 - 1, abs=1e-6)
                assert info["floor_touch_steps"] == j.floor_touch_steps and info["max_floor_run"] == j.max_floor_run
                assert reward == pytest.approx(sum(info["reward_terms"].values()))
                touched_and_went_on |= j.floor_touch_steps > 0 and not (terminated or truncated)
                if info["failure_reason"] == "floor_contact":
                    assert j.floor_run > 5 or info["reward_terms"]["floor"] in (0.0, -H12.FLOOR_PENALTY)
                    assert info["episode_robot_floor"]
                    assert info["reward_terms"]["floor"] == (-H12.FLOOR_PENALTY if env._potential.best >= 4 / 7 - 1e-9 else 0.0)
                if terminated or truncated:
                    break
            for stage, snaps in env.stage_archive.items():
                for snap in snaps:
                    assert snap[1]["judge"].floor_run == 0  # never archived inside a contact run
        assert touched_and_went_on
    finally:
        env.close()


def test_strict_versions_keep_the_any_touch_rule() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_hs12.yaml", dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.judge.floor_run_limit is None if hasattr(env, "judge") else True
        env.reset(seed=101)
        assert env.judge.floor_run_limit is None
    finally:
        env.close()
