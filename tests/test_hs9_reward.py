"""hs9 (carry refund): hs8 with the floor contact taking back only the post-lift progress of this episode."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs7 as H7
from pure_rl import reward_hs8 as H8
from pure_rl import reward_hs9 as H9
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs3_reward import BOARD, _observe
from tests.test_hs8_reward import _carried


def _pot() -> H9.CarryRefundPotential:
    return H9.CarryRefundPotential(BOARD, 1.745, -0.175)


@pytest.fixture(scope="module")
def hs9_config():
    path = PACKAGE_DIR / "config_hs9.yaml"
    hs9, hs8 = load_config(path), load_config(PACKAGE_DIR / "config_hs8.yaml")
    assert hs9["reward_version"] == "hs9"
    assert {k: v for k, v in hs9.items() if k != "reward_version"} == {k: v for k, v in hs8.items() if k != "reward_version"}
    return path


def test_stages_are_hs8s() -> None:
    for s in (_carried(speed=0.01), _carried(speed=0.10), _carried(offset_m=0.030, speed=0.10)):
        p, q = _observe(_pot(), s, lifted=True), _observe(H8.PlacePotential(BOARD, 1.745, -0.175), s, lifted=True)
        assert p.stage == q.stage and p.terms == q.terms and p.value == q.value


def test_refund_base_is_the_lift_or_the_start() -> None:
    pot = _pot()
    assert pot.gain(0.05) == 0.0 and pot.start_best == 0.05 and pot.refund_base() == H9.LIFT_LEVEL
    pot.gain(0.70)
    assert pot.start_best == 0.05 and pot.best == 0.70  # the start latch does not move with the best
    pot.restart()
    assert pot.start_best == 0.70 and pot.refund_base() == 0.70
    pot.best = 0.30
    pot.restart()
    assert pot.refund_base() == H9.LIFT_LEVEL


def test_floor_contact_refunds_only_post_lift_progress() -> None:
    lift = H9.LIFT_LEVEL
    # Before the lift a floor contact is free (hs7).
    r, t = H9.carry_refund_reward(0.0, 0.50, lift, success=False, failed=False, floor_contact=True, floor_touched=True)
    assert t["floor_refund"] == 0.0 and r == 0.0
    # Carry progress past the lift is taken back.
    r, t = H9.carry_refund_reward(0.01, 0.75, lift, success=False, failed=False, floor_contact=True, floor_touched=True)
    assert t["floor_refund"] == pytest.approx(-100.0 * (0.75 - lift)) and r == pytest.approx(1.0 - 100.0 * (0.75 - lift))
    # A restart from stage 5 loses only what it gained after the restart.
    r, t = H9.carry_refund_reward(0.0, 0.80, 0.78, success=False, failed=False, floor_contact=True)
    assert t["floor_refund"] == pytest.approx(-2.0)
    r, t = H9.carry_refund_reward(0.02, 0.80, lift, success=False, failed=False, floor_contact=False)
    assert t["floor_refund"] == 0.0 and r == pytest.approx(2.0)
    assert H9.carry_refund_reward(0.0, 0.9, lift, success=True, failed=False, floor_contact=False)[0] == 100.0
    assert H9.carry_refund_reward(0.0, 0.9, lift, success=False, failed=True, floor_contact=False)[0] == -100.0


def test_episode_return_keeps_pre_lift_progress() -> None:
    """hs8 returned -100 * B_0 for any episode ending on the floor; hs9 keeps the progress up to the lift."""
    pot, paid = _pot(), 0.0
    for level in (0.05, 0.2, 0.45, 0.6, 0.72, 0.5):
        paid += H7.BEST_GAIN_SCALE * pot.gain(level)
    r, _ = H9.carry_refund_reward(0.0, pot.best, pot.refund_base(), success=False, failed=False, floor_contact=True)
    assert paid + r == pytest.approx(100.0 * (H9.LIFT_LEVEL - 0.05))
    hs8 = H8.place_reward(0.0, pot.best, success=False, failed=False, floor_contact=True)[0]
    assert paid + hs8 == pytest.approx(-5.0)


def test_hs9_env_floor_contact_before_lift_is_free_and_restart_moves_the_start(hs9_config) -> None:
    from pure_rl.observation import HS8_TEACHER_ENV_VERSION, HS9_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs9") == HS9_TEACHER_ENV_VERSION != HS8_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs9_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS9_TEACHER_ENV_VERSION
        assert np.allclose(env.model.actuator_forcerange[env.model.actuator("gripper").id], [-0.5, 0.5])
        obs, _ = env.reset(seed=101)
        assert isinstance(env._potential, H9.CarryRefundPotential)
        ended, snap = False, None
        for k in range(200):  # straight down until the robot touches the board
            obs, reward, terminated, truncated, info = env.step(np.array([0, 0, -1, 1, 0, 0], dtype=np.float32))
            assert info["reward_terms"]["floor_refund"] == 0.0 and reward >= 0.0
            if k == 3:
                snap = env._snapshot(obs)
            ended |= info["failure_reason"] == "floor_contact"
            if terminated or truncated:
                break
        assert ended and env._potential.best < H9.LIFT_LEVEL
        snap[1]["_potential"].best = 0.8  # a saved state past the lift
        env._restore(4, snap)
        assert env._potential.start_best == 0.8 and env._potential.refund_base() == 0.8
    finally:
        env.close()
