"""pbt1: potential-based shaping + stage-weighted time cost; robot contacts no longer end an episode."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt1 as P
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge, StepFacts
from tests.test_hs13_reward import FLOOR_SLOT

G = 0.998


@pytest.fixture(scope="module")
def pbt1_config():
    path = PACKAGE_DIR / "config_pbt1.yaml"
    pbt1, hs14 = load_config(path), load_config(PACKAGE_DIR / "config_hs14.yaml")
    assert pbt1["reward_version"] == "pbt1" and pbt1["task"]["robot_contact_ends"] is False
    assert pbt1["training"]["gamma"] == 0.998 and pbt1["training"]["use_sde"] is True
    assert pbt1["training"]["sde_sample_freq"] == 16
    for c in (pbt1, hs14):
        c.pop("reward_version")
        c["task"].pop("robot_contact_ends", None)
        for k in ("gamma", "use_sde", "sde_sample_freq"):
            c["training"].pop(k, None)
    assert pbt1 == hs14  # only the three agreed changes
    return path


def _ret(levels, *, end=None, clean=True):
    """Discounted return of a level path; end = 'success' or 'fail' on the last step."""
    total = 0.0
    for t in range(1, len(levels)):
        last = t == len(levels) - 1
        r, _ = P.pbt_reward(levels[t - 1], levels[t], G, success=last and end == "success", clean=clean,
                            failed=last and end == "fail")
        total += G ** (t - 1) * r
    return total


def test_terms() -> None:
    r, t = P.pbt_reward(0.2, 0.3, G, success=False, clean=True, failed=False)
    assert t["shaping"] == pytest.approx(100 * (G * 0.3 - 0.2)) and t["time"] == pytest.approx(-(1 - 0.3) / 6)
    assert r == pytest.approx(sum(t.values()))
    _, t = P.pbt_reward(0.5, 0.5, G, success=False, clean=True, failed=True)
    assert t["shaping"] == pytest.approx(-50.0) and t["failure"] == -100.0 and t["time"] == pytest.approx(-1 / 6)
    _, t = P.pbt_reward(0.99, 1.0, G, success=True, clean=True, failed=False)
    assert t["success"] == 100.0 and t["time"] == 0.0
    _, t = P.pbt_reward(0.99, 1.0, G, success=True, clean=False, failed=False)
    assert t["success"] == 0.0


def test_shaping_telescopes_so_progress_cannot_be_harvested() -> None:
    rng = np.random.default_rng(0)
    path = np.clip(np.cumsum(rng.normal(0.004, 0.02, 200)), 0, 1)
    shaping = sum(G ** (t - 1) * 100 * (G * path[t] - path[t - 1]) for t in range(1, len(path)))
    assert shaping == pytest.approx(100 * (G ** (len(path) - 1) * path[-1] - path[0]))
    # Climb to the lift (4/7) and end by pushing the cube out, vs. climbing and staying there.
    climb = list(np.linspace(0, 4 / 7, 40))
    out = _ret(climb + [4 / 7], end="fail")
    stay = _ret(climb + [4 / 7] * 560)
    assert out < stay - 50
    # From the same start, reaching a higher level and staying there is worth more (~12 per stage; the
    # shaping paid on the way, minus its payback, plus the smaller time cost), and a success beats all.
    stays = [_ret([0.0] + [k / 7] * 599) for k in range(7)]
    assert all(b - a > 10 for a, b in zip(stays, stays[1:]))
    assert stays[-1] + 50 < _ret([0.0] + [6 / 7] * 20 + [1.0], end="success")


def test_judge_records_contacts_without_ending() -> None:
    j = PickPlaceJudge(floor_run_limit=5, floor_depth_mm=3.0, contact_ends=False)
    touch = StepFacts(cube_floor=True, robot_cube=False, robot_obstacle=True, robot_floor=True, robot_floor_depth_mm=0.2)
    for _ in range(8):
        j.advance(touch)
    assert j.floor_contact and not j.clean and j.failure_reason == "" and not j.terminated
    j.advance(StepFacts(cube_floor=True, robot_cube=False, robot_monitor=True))
    assert j.collision and j.failure_reason == ""
    j.advance(StepFacts(cube_floor=True, robot_cube=False, out_of_workspace=True))
    assert j.failure_reason == "out_of_workspace" and j.terminated
    strict = PickPlaceJudge(floor_run_limit=5, floor_depth_mm=3.0)
    for _ in range(6):
        strict.advance(touch)
    assert strict.failure_reason == "floor_contact"


def test_pbt1_env(pbt1_config) -> None:
    from pure_rl.observation import PBT1_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "pbt1") == PBT1_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=pbt1_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == PBT1_TEACHER_ENV_VERSION and env.gamma == 0.998
        rng = np.random.default_rng(5)
        dirty_and_went_on = False
        for seed in (101, 102):
            env.reset(seed=seed)
            assert isinstance(env._potential, P.LevelPotential) and env.judge.contact_ends is False
            for _ in range(400):
                a = rng.uniform(-1, 1, 6).astype(np.float32)
                a[2] = -1.0
                phi0 = env._phi
                obs, reward, terminated, truncated, info = env.step(a)
                j, t = env.judge, info["reward_terms"]
                assert reward == pytest.approx(sum(t.values()))
                assert info["failure_reason"] in ("", "out_of_workspace")
                nxt = 0.0 if info["failure_reason"] else env._phi
                assert t["shaping"] == pytest.approx(100 * (0.998 * nxt - phi0))
                expect = 1.0 if not j.clean else j.floor_run / 6
                assert obs[FLOOR_SLOT] == pytest.approx(2 * expect - 1, abs=1e-6)
                assert info["is_success"] == (info["task_done"] and j.clean)
                dirty_and_went_on |= not j.clean and not (terminated or truncated)
                if terminated or truncated:
                    break
            for snaps in env.stage_archive.values():
                for snap in snaps:
                    assert snap[1]["judge"].clean and snap[1]["judge"].floor_run == 0
        assert dirty_and_went_on
    finally:
        env.close()
