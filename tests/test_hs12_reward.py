"""hs12 (held-cube pay): hs11 plus a per-step pay while the cube is carried and a fixed floor-contact cost."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs11 as H11
from pure_rl import reward_hs12 as H12
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs3_reward import BOARD, _observe
from tests.test_hs8_reward import _carried
from tests.test_hs11_reward import SLOT


def _pot() -> H12.HeldCubePotential:
    return H12.HeldCubePotential(BOARD, 1.745, -0.175)


def _seq(pot, states, lifted=True):
    out = []
    for s in states:
        p = _observe(pot, s, lifted=lifted)
        gain, d_post = pot.step_gains(p.value, failed=False)
        out.append((p, pot.hold_score(failed=False), gain, d_post))
    return out


@pytest.fixture(scope="module")
def hs12_config():
    path = PACKAGE_DIR / "config_hs12.yaml"
    hs12, hs11 = load_config(path), load_config(PACKAGE_DIR / "config_hs11.yaml")
    assert hs12["reward_version"] == "hs12"
    assert {k: v for k, v in hs12.items() if k != "reward_version"} == {k: v for k, v in hs11.items() if k != "reward_version"}
    return path


def test_potential_is_hs11() -> None:
    rng = np.random.default_rng(3)
    a, b = _pot(), H11.PostLiftPotential(BOARD, 1.745, -0.175)
    for _ in range(200):
        s = _carried(offset_m=rng.uniform(0.0, 0.2), speed=rng.uniform(0, 0.05), h=rng.choice([0.0, 0.02, 0.05]))
        lifted = bool(rng.integers(2))
        pa, pb = _observe(a, s, lifted=lifted), _observe(b, s, lifted=lifted)
        assert pa.value == pb.value and pa.stage == pb.stage
        assert a.step_gains(pa.value, failed=False) == b.step_gains(pb.value, failed=False)


def test_hold_pay_by_stage() -> None:
    pot = _pot()
    (p3, h3, _, _), = _seq(pot, [_carried(offset_m=0.09, h=0.010)])
    assert p3.stage == 3 and h3 == 0.0
    (p4, h4, _, _), = _seq(pot, [_carried(offset_m=0.09, h=0.045)])
    assert p4.stage == 4 and h4 == pytest.approx(p4.terms["carry"]) and 0.0 < h4 < 1.0
    assert pot.hold_score(failed=True) == 0.0
    ps = _seq(pot, [_carried(offset_m=0.008), _carried(offset_m=0.007)])
    assert ps[-1][0].stage == 5 and ps[-1][1] == 1.0
    dropped = _seq(pot, [_carried(offset_m=0.06, h=0.0, speed=0.0)], lifted=False)[0]
    assert dropped[0].stage < 4 and dropped[1] == 0.0


def test_hold_pay_against_the_entropy_cost() -> None:
    """Measured hs11 survival cost: ent_coef 0.0065 x log pi 7.3 = 0.047 per step."""
    entropy_cost = 0.047
    just_lifted = _seq(_pot(), [_carried(offset_m=0.09, h=0.045)])[0][1]
    over_target = _seq(_pot(), [_carried(offset_m=0.012, h=0.045)])[0]
    assert over_target[0].stage == 4
    assert H12.HOLD_PAY * just_lifted < 1.4 * entropy_cost  # no hover pay just after the lift
    assert H12.HOLD_PAY * over_target[1] > 1.8 * entropy_cost  # carrying to the target pays
    hover_value = (H12.HOLD_PAY - entropy_cost) / (1 - 0.99)
    assert hover_value < 0.1 * (2 * 100 / 7 + 100)  # far below the place chain and the success


def test_no_cliff_from_stage_4_to_5() -> None:
    pot = _pot()
    ps = _seq(pot, [_carried(offset_m=d) for d in (0.06, 0.03, 0.012, 0.008, 0.007)])
    holds = [h for _, h, _, _ in ps]
    assert ps[-1][0].stage == 5
    assert all(b >= a - 1e-9 for a, b in zip(holds[2:], holds[3:]))


def test_floor_contact_costs_a_fixed_amount() -> None:
    r0, t0 = H12.held_cube_reward(0.0, 0.0, 0.0, success=False, failed=False, floor_contact=True)
    assert r0 == -H12.FLOOR_PENALTY and t0["floor"] == -H12.FLOOR_PENALTY
    r1, t1 = H12.held_cube_reward(0.0, -0.05, 0.0, success=False, failed=False, floor_contact=True)
    assert r1 == pytest.approx(-H12.FLOOR_PENALTY - 5.0)  # P given back as in hs11, plus the fixed cost
    r2, t2 = H12.held_cube_reward(0.01, 0.0, 0.5, success=False, failed=False, floor_contact=False)
    assert t2["floor"] == 0.0 and r2 == pytest.approx(1.0 + H12.HOLD_PAY * 0.5)
    r3, _ = H12.held_cube_reward(0.0, 0.0, 1.0, success=True, failed=False, floor_contact=False)
    assert r3 == pytest.approx(100.0 + H12.HOLD_PAY)


def test_hs12_env(hs12_config) -> None:
    from pure_rl.observation import HS11_TEACHER_ENV_VERSION, HS12_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs12") == HS12_TEACHER_ENV_VERSION != HS11_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs12_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS12_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H12.HeldCubePotential)
        rng = np.random.default_rng(17)
        for _ in range(200):
            a = rng.uniform(-1, 1, 6).astype(np.float32)
            a[2] = -1.0  # drive down to reach the floor
            obs, reward, terminated, truncated, info = env.step(a)
            pot, terms = env._potential, info["reward_terms"]
            assert obs[SLOT] == pytest.approx(2 * (min(pot.best, H11.LIFT_LEVEL) + pot.prev_post) - 1, abs=1e-5)
            assert set(terms) >= {"best_progress", "post_lift", "hold", "floor", "success", "failure"}
            assert reward == pytest.approx(sum(terms.values()))
            if terminated or truncated:
                assert (terms["floor"] == -H12.FLOOR_PENALTY) == (info["failure_reason"] == "floor_contact")
                break
    finally:
        env.close()


def test_net256_config_is_hs12_with_a_wider_network(hs12_config) -> None:
    wide, base = load_config(PACKAGE_DIR / "config_hs12_net256.yaml"), load_config(hs12_config)
    assert wide["training"]["network_architecture"] == [256, 256] and base["training"]["network_architecture"] == [128, 128]
    wide["training"]["network_architecture"] = base["training"]["network_architecture"]
    assert wide == base
