"""hs8 (place): hs7 with a slow-cube gate on stage 5 and a floor contact that takes the progress back."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs7 as H7
from pure_rl import reward_hs8 as H8
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.kinematics import CUBE_HALF, TARGET_XY
from tests.test_hs1_reward import _state
from tests.test_hs3_reward import BOARD, CUBE, _observe


def _pot() -> H8.PlacePotential:
    return H8.PlacePotential(BOARD, 1.745, -0.175)


def _carried(offset_m: float = 0.004, speed: float = 0.0, h: float = 0.045):
    """Cube held 45 mm over the board, offset_m from the target centre (x), moving at speed (xy)."""
    cube = np.array([TARGET_XY[0] + offset_m, TARGET_XY[1], BOARD + CUBE_HALF + h])
    return _state(cube=cube, cube_bottom=h, both_jaws=True, pair_distance=0.0, jaw_gap=0.026,
                  tcp=cube + [-0.013, 0, 0], fingertip=cube + [0.013, 0, 0], cube_xy_speed=speed,
                  action=np.r_[np.zeros(5), -0.5])


@pytest.fixture(scope="module")
def hs8_config():
    path = PACKAGE_DIR / "config_hs8.yaml"
    hs8, hs7 = load_config(path), load_config(PACKAGE_DIR / "config_hs7.yaml")
    assert hs8["reward_version"] == "hs8"
    assert {k: v for k, v in hs8.items() if k != "reward_version"} == {k: v for k, v in hs7.items() if k != "reward_version"}
    return path


def test_stage_5_needs_a_slow_cube() -> None:
    slow, fast = _observe(_pot(), _carried(speed=0.01), lifted=True), _observe(_pot(), _carried(speed=0.10), lifted=True)
    assert slow.stage == 5 and fast.stage == 4 and slow.value > fast.value
    hs7 = _observe(H7.BestProgressPotential(BOARD, 1.745, -0.175), _carried(speed=0.10), lifted=True)
    assert hs7.stage == 5  # hs7 paid stage 5 for a fly-by
    # The fly-by keeps hs7's stage-4 (carry) terms, so getting closer still pays.
    far = _observe(H7.BestProgressPotential(BOARD, 1.745, -0.175), _carried(offset_m=0.030, speed=0.10), lifted=True)
    assert far.stage == 4 and set(fast.terms) == set(far.terms)
    assert fast.terms["no_slip"] == far.terms["no_slip"] and fast.terms["carry"] > far.terms["carry"]


def test_slow_stage_5_and_far_carry_are_hs7s() -> None:
    for s in (_carried(speed=0.01), _carried(offset_m=0.030, speed=0.10)):
        p, q = _observe(_pot(), s, lifted=True), _observe(H7.BestProgressPotential(BOARD, 1.745, -0.175), s, lifted=True)
        assert p.stage == q.stage and p.terms == q.terms and p.value == q.value


def test_floor_contact_takes_the_progress_back() -> None:
    r, terms = H8.place_reward(0.01, 0.6, success=False, failed=False, floor_contact=True, floor_touched=True)
    assert terms["floor_refund"] == pytest.approx(-60.0) and r == pytest.approx(1.0 - 60.0)
    r, terms = H8.place_reward(0.01, 0.6, success=False, failed=False, floor_contact=False)
    assert terms["floor_refund"] == 0.0 and r == pytest.approx(1.0)
    assert H8.place_reward(0.0, 0.9, success=True, failed=False, floor_contact=False)[0] == 100.0
    assert H8.place_reward(0.0, 0.9, success=False, failed=True, floor_contact=False)[0] == -100.0


def test_hs8_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(14)
    for _ in range(300):
        s = _carried(offset_m=rng.uniform(-0.03, 0.03), speed=rng.uniform(0, 0.1), h=rng.choice([0.0, 0.02, 0.045]))
        p = _observe(_pot(), s, lifted=bool(rng.integers(2)))
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs8_env_refunds_on_floor_contact(hs8_config) -> None:
    from pure_rl.observation import HS7_TEACHER_ENV_VERSION, HS8_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs8") == HS8_TEACHER_ENV_VERSION != HS7_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs8_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS8_TEACHER_ENV_VERSION
        assert np.allclose(env.model.actuator_forcerange[env.model.actuator("gripper").id], [-0.5, 0.5])
        env.reset(seed=101)
        assert isinstance(env._potential, H8.PlacePotential)
        best, ended = None, False
        for _ in range(200):  # straight down until the robot touches the board
            obs, reward, terminated, truncated, info = env.step(np.array([0, 0, -1, 1, 0, 0], dtype=np.float32))
            terms = info["reward_terms"]
            if info["failure_reason"] == "floor_contact":
                assert terms["floor_refund"] == pytest.approx(-H7.BEST_GAIN_SCALE * env._potential.best)
                assert reward == pytest.approx(terms["best_progress"] + terms["floor_refund"])
                assert reward < 0.0
                ended = True
            else:
                assert terms["floor_refund"] == 0.0 and reward >= 0.0
            if terminated or truncated:
                break
        assert ended
    finally:
        env.close()
