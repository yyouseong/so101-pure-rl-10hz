"""pbt8: pbt3's potential plus a height credit linear to 40 mm."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt8 as P8
from pure_rl.env import PureRLPickPlace20HzEnv, load_config
from pure_rl.reward_pbt3 import N_LEVELS, SideGraspPotential, pbt3_reward


def test_config_is_pbt7_with_the_pbt8_reward() -> None:
    a, b = load_config(PACKAGE_DIR / "config_pbt8.yaml"), load_config(PACKAGE_DIR / "config_pbt7.yaml")
    assert a.pop("reward_version") == "pbt8" and b.pop("reward_version") == "pbt7"
    assert a == b


def _judge(lifted=True):
    return SimpleNamespace(clean=True, lifted=lifted, resting_inside=False, released=False, hold_fraction=0.0)


def _state(u, grasped=True, xy=(0.25, 0.05)):
    cube = np.array([xy[0], xy[1], 0.0125 + u])
    return SimpleNamespace(tcp=cube, fingertip=cube, cube=cube, cube_bottom=u, both_jaws=grasped,
                           between_jaws=grasped, jaw_gap=0.0283)


def _both(u, lifted=True, grasped=True):
    p3, p8 = SideGraspPotential(0.0, 1.0, -0.17), P8.HeightCreditPotential(0.0, 1.0, -0.17)
    return p3.observe(_judge(lifted), _state(u, grasped)), p8.observe(_judge(lifted), _state(u, grasped))


@pytest.mark.parametrize("u", [0.0, 0.005, 0.0125, 0.02, 0.04, 0.06])
def test_pbt3_score_kept_and_height_linear_to_40mm(u) -> None:
    a, b = _both(u)
    assert b.stage == a.stage
    h = min(1.0, u / 0.040)
    assert b.level == pytest.approx((a.level * N_LEVELS + h) / (N_LEVELS + 1))


def test_stage0_has_no_height_credit() -> None:
    a, b = _both(0.0, lifted=False, grasped=False)
    assert a.stage == 0 and b.terms["height"] == 0.0
    assert b.level == pytest.approx(a.level * N_LEVELS / (N_LEVELS + 1))


def test_peak_kept_while_lowering_and_lost_on_drop() -> None:
    p = P8.HeightCreditPotential(0.0, 1.0, -0.17)
    p.observe(_judge(), _state(0.04))
    assert p.observe(_judge(), _state(0.01)).terms["height"] == pytest.approx(1.0)
    assert p.observe(_judge(lifted=False), _state(0.0, grasped=False)).terms["height"] == 0.0
    assert p.h_peak == 0.0


def test_level_stays_below_one() -> None:
    p = P8.HeightCreditPotential(0.0, 1.0, -0.17)
    assert p.observe(_judge(), _state(0.1)).level <= 1.0


def test_reward_is_pbt3_plus_drag() -> None:
    kw = dict(success=True, clean=True, failed=False, floor_stuck=False)
    r, t = P8.pbt8_reward(0.3, 0.4, 0.998, drag_mm=2.0, stage=1, succeeded_before=False, **kw)
    r3, t3 = pbt3_reward(0.3, 0.4, 0.998, **kw)
    assert t["floor"] == pytest.approx(-2.0) and r == pytest.approx(r3 - 2.0)
    _, t0 = P8.pbt8_reward(0.3, 0.4, 0.998, drag_mm=2.0, stage=0, succeeded_before=False, **kw)
    assert t0["floor"] == 0.0
    _, t1 = P8.pbt8_reward(0.3, 0.4, 0.998, drag_mm=2.0, stage=0, succeeded_before=True, **kw)
    assert t1["floor"] == pytest.approx(-2.0)


def test_env_runs_pbt8() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt8.yaml", eval_mode=False, obs_mode="privileged")
    obs, _ = env.reset(seed=1000)
    assert isinstance(env._potential, P8.HeightCreditPotential)
    for _ in range(5):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(r) and "floor" in info["reward_terms"]
    env.close()
