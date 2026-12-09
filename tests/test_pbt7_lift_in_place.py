"""pbt7: pbt6a with the 40 mm lift in place before the carry; the success bonus needs it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt7 as P7
from pure_rl.env import PureRLPickPlace20HzEnv, load_config
from pure_rl.reward_pbt3 import N_LEVELS, pbt3_reward

SPAWN = np.array([0.25, 0.05])


def test_config_is_pbt5_with_the_pbt7_reward() -> None:
    pbt7, pbt5 = load_config(PACKAGE_DIR / "config_pbt7.yaml"), load_config(PACKAGE_DIR / "config_pbt5.yaml")
    assert pbt7.pop("reward_version") == "pbt7" and pbt5.pop("reward_version") == "pbt5"
    assert pbt7["training"].pop("threads") == 4 and pbt5["training"].pop("threads") == 1
    assert pbt7 == pbt5


def _judge(lifted=True):
    return SimpleNamespace(clean=True, lifted=lifted, resting_inside=False, released=False, hold_fraction=0.0)


def _state(xy, u, grasped=True):
    cube = np.array([xy[0], xy[1], 0.0125 + u])
    return SimpleNamespace(tcp=cube, fingertip=cube, cube=cube, cube_bottom=u, both_jaws=grasped,
                           between_jaws=grasped, jaw_gap=0.0283)


def _pot():
    p = P7.LiftInPlacePotential(0.0, 1.0, -0.17)
    p.observe(_judge(lifted=False), _state(SPAWN, 0.0, grasped=False))  # first step: the spawn
    return p


def test_stage1_credit_rises_to_40mm_and_halves_10mm_off_the_spawn() -> None:
    p = _pot()
    assert p.observe(_judge(), _state(SPAWN, 0.020)).level == pytest.approx((1 + 0.5) / N_LEVELS)
    p = _pot()
    off = SPAWN + [0.010, 0.0]
    assert p.observe(_judge(), _state(off, 0.020)).level == pytest.approx((1 + 0.25) / N_LEVELS)
    assert not p.carried


def test_latch_needs_40mm_within_10mm_of_the_spawn() -> None:
    p = _pot()
    assert p.observe(_judge(), _state(SPAWN, 0.039)).stage == 1
    pot = p.observe(_judge(), _state(SPAWN + [0.006, 0.006], 0.040))  # 8.5 mm off
    assert pot.stage == 2 and p.carried and p.lifted_in_place
    p = _pot()  # pbt5's habit: slide the cube 70 mm, then lift
    for k in range(8):
        p.observe(_judge(), _state(SPAWN + [0.010 * k, 0.0], 0.002))
    pot = p.observe(_judge(), _state(SPAWN + [0.070, 0.0], 0.045))
    assert pot.stage == 1 and not p.carried and not p.lifted_in_place


def test_observation_slots_carry_the_offset_and_the_latch() -> None:
    p = _pot()
    p.observe(_judge(), _state(SPAWN + [0.003, -0.004], 0.041))
    carried, _, _, lifted_ok, rel = p.references()
    assert carried == 1.0 and lifted_ok == pytest.approx(1.0) and np.allclose(rel, [0.003, -0.004, 0.0])
    p = _pot()
    assert p.references()[3] == pytest.approx(-0.17)  # grip_lower = latch off


def test_success_bonus_needs_the_lift_in_place() -> None:
    kw = dict(clean=True, failed=False, floor_stuck=False, drag_mm=0.0, stage=4, succeeded_before=False)
    _, t_no = P7.pbt7_reward("pbt7", 0.9, 1.0, 0.998, success=True, lifted_in_place=False, **kw)
    _, t_ok = P7.pbt7_reward("pbt7", 0.9, 1.0, 0.998, success=True, lifted_in_place=True, **kw)
    assert t_no["success"] == 0.0 and t_ok["success"] == 100.0
    r, t = P7.pbt7_reward("pbt7", 0.3, 0.3, 0.998, success=False, lifted_in_place=False, clean=True, failed=False,
                          floor_stuck=False, drag_mm=2.0, stage=0, succeeded_before=True)
    assert t["floor"] == pytest.approx(-2.0) and r == pytest.approx(pbt3_reward(0.3, 0.3, 0.998, success=False, clean=True, failed=False, floor_stuck=False)[0] - 2.0)


def test_env_runs_and_reports_the_latch() -> None:
    e = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt7.yaml", eval_mode=True, obs_mode="privileged")
    e.reset(seed=100)
    _, r, *_, info = e.step(np.zeros(4))
    assert info["lifted_in_place"] is False and "floor" in info["reward_terms"]
    assert np.allclose(e._potential.spawn_xy, e.data.xpos[e.mon.cube_bid][:2], atol=1e-3)
    e.close()


def test_pbt7b_is_pbt7_with_3_per_mm() -> None:
    assert P7.DRAG_COST_PER_MM == {"pbt7": 1.0, "pbt7b": 3.0}
    b, a = load_config(PACKAGE_DIR / "config_pbt7b.yaml"), load_config(PACKAGE_DIR / "config_pbt7.yaml")
    assert b.pop("reward_version") == "pbt7b" and a.pop("reward_version") == "pbt7"
    assert a == b
    kw = dict(success=False, clean=True, failed=False, floor_stuck=False, lifted_in_place=False, stage=1, succeeded_before=False)
    _, t = P7.pbt7_reward("pbt7b", 0.3, 0.3, 0.998, drag_mm=2.0, **kw)
    assert t["floor"] == pytest.approx(-6.0)
