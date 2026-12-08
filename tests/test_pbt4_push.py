"""pbt4: pbt3 with stage-0 credit for the cube between the open jaws and a cost for sliding the cube."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt3 as P3
from pure_rl import reward_pbt4 as P4
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_pbt3_side import _judge, _state


def _phi(pot, judge, s):
    return 5 * pot.observe(judge, s).value


def test_config_is_pbt3_with_the_new_reward() -> None:
    pbt4, pbt3 = load_config(PACKAGE_DIR / "config_pbt4.yaml"), load_config(PACKAGE_DIR / "config_pbt3.yaml")
    assert pbt4.pop("reward_version") == "pbt4" and pbt3.pop("reward_version") == "pbt3"
    assert pbt4["task"].pop("cube_out_bootstraps") is True and "cube_out_bootstraps" not in pbt3["task"]
    assert pbt4 == pbt3


def test_stage0_pays_for_the_cube_between_open_jaws_and_stays_continuous() -> None:
    pot = P4.PushAwarePotential(0.0, 1.745, -0.175)
    c = np.array([0.30, 0.0, 0.0125])
    far = _phi(pot, _judge(), _state(c, c + [-0.15, 0, 0.05]))
    near = _phi(pot, _judge(), _state(c, c + [-0.02, 0, 0]))
    straddle = _phi(pot, _judge(), _state(c, c, between=True))
    closed = _phi(pot, _judge(), _state(c, c, gap=P3.GAP_CUBE_M, between=True))
    assert far < near < straddle < closed == pytest.approx(1.0)
    assert straddle == pytest.approx(0.5 + 0.25)  # open jaws around the cube already pay a quarter
    grasped = _phi(pot, _judge(), _state(c, c, gap=P3.GAP_CUBE_M, both=True, between=True))
    assert grasped == pytest.approx(1.0)  # 0 -> 1 without a jump
    # Later stages are pbt3's.
    ref = P3.SideGraspPotential(0.0, 1.745, -0.175)
    s = _state(c, c, gap=P3.GAP_CUBE_M, both=True, between=True, bottom=0.006)
    assert _phi(pot, _judge(lifted=True), s) == pytest.approx(_phi(ref, _judge(lifted=True), s))


def test_push_is_charged_only_before_the_grasp() -> None:
    pot = P4.PushAwarePotential(0.0, 1.745, -0.175)
    c = np.array([0.30, 0.0, 0.0125])
    pot.observe(_judge(), _state(c, c + [-0.1, 0, 0]))
    assert pot.push_m == 0.0  # first step: no previous position
    c2 = c + [0.0, 0.03, 0.0]
    pot.observe(_judge(), _state(c2, c2 + [-0.1, 0, 0]))
    assert pot.push_m == pytest.approx(0.03)
    _, t = P4.pbt4_reward(0.1, 0.1, 0.998, success=False, clean=True, failed=False, floor_stuck=False,
                          push_m=pot.push_m)
    assert t["push"] == pytest.approx(-0.03 * P4.PUSH_COST_PER_M)
    c3 = c2 + [0.0, 0.0, 0.006]
    pot.observe(_judge(lifted=True), _state(c3 + [0.01, 0, 0], c3, gap=P3.GAP_CUBE_M, both=True, between=True,
                                            bottom=0.006))
    assert pot.push_m == 0.0  # the cube moves with the grasp: no cost


def test_env_charges_the_push_term() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt4.yaml", dr_config=DRConfig.clean(),
                                 obs_mode="privileged")
    try:
        env.reset(seed=101)
        rng = np.random.default_rng(2)
        for _ in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 4).astype(np.float32))
            t = info["reward_terms"]
            assert set(t) == {"shaping", "time", "success", "failure", "floor_stuck", "push"}
            assert reward == pytest.approx(sum(t.values()))
            assert t["push"] == pytest.approx(-P4.PUSH_COST_PER_M * env._potential.push_m)
            if terminated or truncated:
                break
    finally:
        env.close()


@pytest.mark.parametrize("config, bootstraps", [("config_pbt4.yaml", True), ("config_pbt3.yaml", False)])
def test_cube_out_is_a_truncation_in_pbt4(config, bootstraps) -> None:
    import mujoco
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        env.reset(seed=101)
        adr = env.mon.cube_qadr
        env.data.qpos[adr:adr + 2] = [0.30, 0.20]  # past |y| = 0.13
        mujoco.mj_forward(env.model, env.data)
        obs, reward, terminated, truncated, info = env.step(np.zeros(4, np.float32))
        assert info["failure_reason"] == "out_of_workspace" and info["reward_terms"]["failure"] == -100.0
        assert (terminated, truncated) == ((False, True) if bootstraps else (True, False))
    finally:
        env.close()
