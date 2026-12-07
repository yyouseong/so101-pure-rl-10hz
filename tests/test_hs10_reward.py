"""hs10 (carry signal): hs7 with a paying carry stage, a Markov take-back, a step-displacement stage-5 gate
and a jaw-clear opening."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs7 as H7
from pure_rl import reward_hs10 as H10
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge
from tests.test_hs3_reward import BOARD, _observe
from tests.test_hs8_reward import _carried


def _pot() -> H10.CarrySignalPotential:
    return H10.CarrySignalPotential(BOARD, 1.745, -0.175)


@pytest.fixture(scope="module")
def hs10_config():
    path = PACKAGE_DIR / "config_hs10.yaml"
    hs10, hs7 = load_config(path), load_config(PACKAGE_DIR / "config_hs7.yaml")
    assert hs10["reward_version"] == "hs10"
    assert {k: v for k, v in hs10.items() if k != "reward_version"} == {k: v for k, v in hs7.items() if k != "reward_version"}
    return path


def test_carry_follows_the_target_also_when_carried_high() -> None:
    for h in (0.045, 0.090, 0.115):
        pot = _pot()
        levels = [_observe(pot, _carried(offset_m=d, h=h), lifted=True) for d in (0.060, 0.020, 0.011)]
        assert all(p.stage == 4 and set(p.terms) >= {"carry"} for p in levels)
        assert all(b.value > a.value for a, b in zip(levels, levels[1:]))
        assert 100 * (levels[-1].value - levels[0].value) > 6.0  # hs9 paid 2.4 in the band, ~0 above 75 mm
    hs7 = H7.BestProgressPotential(BOARD, 1.745, -0.175)
    far, near = (_observe(hs7, _carried(offset_m=d, h=0.090), lifted=True).value for d in (0.060, 0.020))
    assert 100 * (near - far) < 0.2


def test_stage_5_needs_a_small_step() -> None:
    pot = _pot()
    _observe(pot, _carried(offset_m=0.030), lifted=True)
    fly = _observe(pot, _carried(offset_m=0.004), lifted=True)  # 26 mm in one step
    assert fly.stage == 4
    still = _observe(pot, _carried(offset_m=0.003), lifted=True)  # 1 mm, with an instantaneous speed hs8 rejected
    assert still.stage == 5 and still.value > fly.value
    assert _observe(pot, _carried(offset_m=0.003, speed=0.10), lifted=True).stage == 5


def test_lost_lift_or_floor_contact_takes_back_post_lift_progress() -> None:
    pot = _pot()
    pot.gain(_observe(pot, _carried(offset_m=0.060), lifted=True).value)
    pot.gain(_observe(pot, _carried(offset_m=0.010), lifted=True).value)
    best = pot.best
    assert best > H10.LIFT_LEVEL and pot.take_back(floor_contact=False) == 0.0
    dropped = _observe(pot, _carried(offset_m=0.010, h=0.0), lifted=False)
    assert pot.lift_lost and dropped.stage < 4
    amount = pot.take_back(floor_contact=False)
    assert amount == pytest.approx(best - H10.LIFT_LEVEL) and pot.best == H10.LIFT_LEVEL
    assert pot.take_back(floor_contact=True) == 0.0  # nothing left above the lift
    r, terms = H10.carry_signal_reward(0.0, amount, success=False, failed=False)
    assert r == pytest.approx(-H10.REFUND_FACTOR * 100 * amount)
    # Below the lift level (hs7) nothing is taken back.
    low = _pot(); low.best = 0.5
    assert low.take_back(floor_contact=True) == 0.0 and low.best == 0.5
    # Markov: the take-back depends on B alone, not on how the episode started.
    a, b = _pot(), _pot()
    a.best = b.best = 0.75
    b.prev_cube_xy = np.zeros(2)
    assert a.take_back(floor_contact=True) == b.take_back(floor_contact=True)


def test_drop_and_repick_is_a_loss() -> None:
    gain = 0.75 - H10.LIFT_LEVEL
    assert 100 * gain - H10.REFUND_FACTOR * 100 * gain < 0
    assert 100 * gain - 0.99 ** 40 * H10.REFUND_FACTOR * 100 * gain < 0.1 * 100 * gain


def _placed(tip_h: float, grip: float):
    cube = np.array([0.39, 0.0, BOARD + 0.0125])
    tcp = cube + [-0.013, 0, 0]; tcp[2] = BOARD + tip_h
    return H.HS1State(**{**_carried().__dict__, "cube": cube, "cube_bottom": 0.0, "tcp": tcp,
                         "fingertip": tcp + [0.026, 0, 0], "grip": grip, "both_jaws": False, "robot_cube": False})


def test_opening_pays_with_the_jaws_off_the_board() -> None:
    def level(tip_h):
        pot, judge = _pot(), PickPlaceJudge()
        judge.lifted = judge.resting_inside = True
        pot.observe(judge, _placed(tip_h, 0.0))
        return pot.observe(judge, _placed(tip_h, 0.8))
    high, low = level(0.010), level(0.001)
    assert high.stage == low.stage == 6
    assert high.terms["opening"] > 0.3 and low.terms["opening"] == pytest.approx(0.2 * high.terms["opening"], rel=1e-6)
    assert high.value > low.value


def test_hs10_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(15)
    pot = _pot()
    for _ in range(300):
        s = _carried(offset_m=rng.uniform(-0.05, 0.05), speed=rng.uniform(0, 0.1), h=rng.choice([0.0, 0.02, 0.045, 0.1]))
        p = _observe(pot, s, lifted=bool(rng.integers(2)))
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs10_env_floor_contact_before_lift_is_free(hs10_config) -> None:
    from pure_rl.observation import HS9_TEACHER_ENV_VERSION, HS10_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs10") == HS10_TEACHER_ENV_VERSION != HS9_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs10_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS10_TEACHER_ENV_VERSION
        assert np.allclose(env.model.actuator_forcerange[env.model.actuator("gripper").id], [-0.5, 0.5])
        env.reset(seed=101)
        assert isinstance(env._potential, H10.CarrySignalPotential)
        ended = False
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(np.array([0, 0, -1, 1, 0, 0], dtype=np.float32))
            assert info["reward_terms"]["take_back"] == 0.0 and reward >= 0.0
            ended |= info["failure_reason"] == "floor_contact"
            if terminated or truncated:
                break
        assert ended and env._potential.best < H10.LIFT_LEVEL
    finally:
        env.close()
