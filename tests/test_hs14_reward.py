"""hs14 (dense convex stage pay): Markov per-step pay of the current stage, rising steeply by stage."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs14 as H14
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs3_reward import BOARD, _observe
from tests.test_hs8_reward import _carried


def _pot() -> H14.DenseStagePotential:
    return H14.DenseStagePotential(BOARD, 1.745, -0.175)


def _pay(pot, s, lifted=True):
    p = _observe(pot, s, lifted=lifted)
    return p, pot.step_pay(p.value, failed=False)


@pytest.fixture(scope="module")
def hs14_config():
    path = PACKAGE_DIR / "config_hs14.yaml"
    hs14, hs13 = load_config(path), load_config(PACKAGE_DIR / "config_hs13.yaml")
    assert hs14["reward_version"] == "hs14"
    assert {k: v for k, v in hs14.items() if k != "reward_version"} == {k: v for k, v in hs13.items() if k != "reward_version"}
    return path


def test_stage_pay_is_continuous_convex_and_bounded() -> None:
    for k in range(H.N_STAGES_HS1 - 1):
        assert H14.stage_pay(k, 1.0) == pytest.approx(H14.stage_pay(k + 1, 0.0))
    widths = [H14.STAGE_PAY[k + 1] - H14.STAGE_PAY[k] for k in range(H.N_STAGES_HS1)]
    assert sum(widths[:3]) == pytest.approx(0.05) and widths[3] == pytest.approx(0.25) and widths[4] == pytest.approx(0.25)
    assert H14.stage_pay(6, 1.0) == pytest.approx(0.85) and 0.85 < (1 - 0.99) * 100  # hovering anywhere < a success
    assert H14.stage_pay(2, 1.0) <= 0.05 and H14.stage_pay(4, 0.0) >= 0.30 > 0.047  # no pre-grasp parking pay; lifted beats entropy


def test_a_fly_by_is_stage_5_without_gates_and_pay_is_markov() -> None:
    pot = _pot()
    ps = [_pay(pot, _carried(offset_m=d)) for d in (0.030, 0.008)]
    assert [p.stage for p, _ in ps] == [4, 5]  # hs11 kept the 21 mm jump in stage 4
    a, b = _pot(), _pot()
    for d in (0.12, 0.06, 0.03):
        _pay(a, _carried(offset_m=d))
    _pay(b, _carried(offset_m=0.2, h=0.0, speed=0.0), lifted=False)
    pa, ra = _pay(a, _carried(offset_m=0.05))
    pb, rb = _pay(b, _carried(offset_m=0.05))
    assert pa.stage == pb.stage == 4 and ra == pytest.approx(rb)  # same state, same pay, whatever came before


def test_carry_and_lowering_raise_the_pay() -> None:
    pays = [_pay(_pot(), _carried(offset_m=d))[1] for d in (0.15, 0.09, 0.04, 0.02)]
    assert all(b > a for a, b in zip(pays, pays[1:])) and 0.30 <= pays[0] < pays[-1] <= 0.55
    pot = _pot()
    hi = _pay(pot, _carried(offset_m=0.005, h=0.05))
    lo = _pay(pot, _carried(offset_m=0.005, h=0.003))
    assert hi[0].stage == lo[0].stage == 5 and 0.55 <= hi[1] < lo[1] <= 0.70


def test_reward_terms() -> None:
    r, t = H14.dense_stage_reward(0.4, success=False, failed=False)
    assert r == pytest.approx(0.4) and t["success"] == 0.0
    r, t = H14.dense_stage_reward(0.8, success=True, failed=False)
    assert r == pytest.approx(100.8)
    r, t = H14.dense_stage_reward(0.0, success=False, failed=True)
    assert r == pytest.approx(-100.0)


def test_hs14_env(hs14_config) -> None:
    from pure_rl.observation import HS13_TEACHER_ENV_VERSION, HS14_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs14") == HS14_TEACHER_ENV_VERSION != HS13_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs14_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS14_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H14.DenseStagePotential) and env.judge.floor_run_limit == 5
        rng = np.random.default_rng(9)
        for _ in range(300):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            terms = info["reward_terms"]
            assert reward == pytest.approx(sum(terms.values()))
            if info["failure_reason"]:
                assert terms["stage_pay"] == 0.0
            else:
                assert 0.0 <= terms["stage_pay"] <= 0.85
            if terminated or truncated:
                break
    finally:
        env.close()


def test_net256_config_is_hs14_with_a_wider_network(hs14_config) -> None:
    wide, base = load_config(PACKAGE_DIR / "config_hs14_net256.yaml"), load_config(hs14_config)
    assert wide["training"]["network_architecture"] == [256, 256] and base["training"]["network_architecture"] == [128, 128]
    wide["training"]["network_architecture"] = base["training"]["network_architecture"]
    assert wide == base
