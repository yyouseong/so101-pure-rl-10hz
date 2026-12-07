"""hs11 (post-lift potential): hs7 best progress up to 4/7, two-way post-lift potential difference above it."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs7 as H7
from pure_rl import reward_hs11 as H11
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.observation import ACTOR_OBS_SIZE
from tests.test_hs3_reward import BOARD, _observe
from tests.test_hs5_reward import _contact
from tests.test_hs8_reward import _carried

SLOT = ACTOR_OBS_SIZE + 23


def _pot() -> H11.PostLiftPotential:
    return H11.PostLiftPotential(BOARD, 1.745, -0.175)


def _seq(pot, states):
    """Observe states in order as one episode (lifted), feeding step_gains like env.step; return potentials."""
    out = []
    for s in states:
        p = _observe(pot, s, lifted=True)
        pot.step_gains(p.value, failed=False)
        out.append(p)
    return out


@pytest.fixture(scope="module")
def hs11_config():
    path = PACKAGE_DIR / "config_hs11.yaml"
    hs11, hs7 = load_config(path), load_config(PACKAGE_DIR / "config_hs7.yaml")
    assert hs11["reward_version"] == "hs11"
    assert {k: v for k, v in hs11.items() if k != "reward_version"} == {k: v for k, v in hs7.items() if k != "reward_version"}
    return path


def test_stage_3_pays_the_height() -> None:
    lv = {h: _observe(_pot(), _carried(offset_m=0.09, h=h), lifted=True) for h in (0.010, 0.039)}
    assert all(p.stage == 3 for p in lv.values())
    assert 100 * (lv[0.039].value - lv[0.010].value) > 4.5  # hs10: +2.1
    contact = _observe(_pot(), _contact(action=np.r_[np.zeros(5), -0.5]))
    assert contact.stage == 3 and 100 * (contact.value - 3 / 7) > 5.0  # the contact step still pays


def test_carry_has_a_slope_everywhere_and_clamps() -> None:
    ds = (0.28, 0.18, 0.15, 0.12, 0.10, 0.06, 0.04, 0.02, 0.011)
    scores = [H11.dist_score(d) for d in ds]
    assert all(b > a for a, b in zip(scores, scores[1:]))
    assert H11.dist_score(0.30) >= 0.0 and H11.dist_score(0.30) == pytest.approx(0.5 * H.soft(0.30, 0.04))
    assert 100 / 7 * 0.7 * (H11.dist_score(0.10) - H11.dist_score(0.18)) > 1.5  # hs10 ~ 0.4
    pot = _pot()
    p = _observe(pot, _carried(offset_m=0.12, h=0.090), lifted=True)
    assert p.stage == 4 and p.terms["carry"] > 0.3  # carrying high still scores


def test_post_lift_difference_is_two_way_and_failure_gives_it_back() -> None:
    pot, rs = _pot(), []
    for d in (0.12, 0.06, 0.03, 0.06):
        p = _observe(pot, _carried(offset_m=d), lifted=True)
        rs.append(H11.post_lift_reward(*pot.step_gains(p.value, failed=False), success=False, failed=False)[0])
    assert rs[1] > 0 and rs[2] > 0 and rs[3] < 0  # moving away from the target costs
    post = pot.prev_post
    gain, d_post = pot.step_gains(_observe(pot, _carried(offset_m=0.06), lifted=True).value, failed=True)
    assert d_post == pytest.approx(-post) and pot.prev_post == 0.0
    # A drop (stage < 4) sets P to 0 at once; B stays at 4/7 so re-lifting pays only P again.
    pot2 = _pot()
    _seq(pot2, [_carried(offset_m=0.06)])
    p = pot2.prev_post
    dropped = _observe(pot2, _carried(offset_m=0.06, h=0.0, speed=0.0), lifted=False)
    g, dp = pot2.step_gains(dropped.value, failed=False)
    assert dropped.stage < 4 and g == 0.0 and dp == pytest.approx(-p)


def test_stage_5_hysteresis() -> None:
    pot = _pot()
    ps = _seq(pot, [_carried(offset_m=0.030), _carried(offset_m=0.029), _carried(offset_m=0.008), _carried(offset_m=0.007)])
    assert [p.stage for p in ps] == [4, 4, 4, 5]  # 21 mm step into 8 mm is still a fly-by
    keep = _seq(pot, [_carried(offset_m=0.0100, h=0.010)])[0]  # step 3 mm (>2) and d 10 mm
    assert keep.stage == 5
    keep = _seq(pot, [_carried(offset_m=0.012, h=0.010)])[0]  # d 12 mm, step 2 mm: kept by H
    assert keep.stage == 5
    out = _seq(pot, [_carried(offset_m=0.020, h=0.010)])[0]  # d 20 mm: leaves stage 5
    assert out.stage == 4 and 100 * (keep.value - out.value) < 15  # no -24 cliff
    fresh = _pot()
    assert [p.stage for p in _seq(fresh, [_carried(offset_m=0.012), _carried(offset_m=0.012)])] == [4, 4]


def test_stage_5_pays_the_lowering() -> None:
    pot = _pot()
    hi, lo = _seq(pot, [_carried(offset_m=0.005, h=0.05), _carried(offset_m=0.005, h=0.05),
                        _carried(offset_m=0.005, h=0.003)])[1:]
    assert hi.stage == lo.stage == 5 and 100 * (lo.value - hi.value) > 9.0


def test_slot_carries_b_and_p() -> None:
    pot = _pot()
    _seq(pot, [_carried(offset_m=0.06)])
    slot = pot.references()[2]
    v = (slot - pot.grip_lower) / (pot.grip_upper - pot.grip_lower)
    assert v == pytest.approx(min(pot.best, H11.LIFT_LEVEL) + pot.prev_post) and v > H11.LIFT_LEVEL


def test_hs11_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(16)
    pot = _pot()
    for _ in range(400):
        s = _carried(offset_m=rng.uniform(-0.05, 0.3), speed=rng.uniform(0, 0.1), h=rng.choice([0.0, 0.01, 0.045, 0.1]))
        p = _observe(pot, s, lifted=bool(rng.integers(2)))
        pot.step_gains(p.value, failed=False)
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs11_env_slot_and_restart_do_not_double_pay(hs11_config) -> None:
    from pure_rl.observation import HS10_TEACHER_ENV_VERSION, HS11_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs11") == HS11_TEACHER_ENV_VERSION != HS10_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs11_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS11_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H11.PostLiftPotential)
        rng = np.random.default_rng(17)
        snap = None
        for k in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            pot = env._potential
            assert obs[SLOT] == pytest.approx(2 * (min(pot.best, H11.LIFT_LEVEL) + pot.prev_post) - 1, abs=1e-5)
            assert info["reward_terms"]["best_progress"] >= 0.0
            if k == 10:
                snap = env._snapshot(obs)
            if terminated or truncated:
                break
        env._potential.prev_post = 0.3
        env._restore(1, snap)
        saved = snap[1]["_potential"].prev_post
        assert env._potential.prev_post == saved  # a restart starts from the saved P: nothing paid twice
        # Forced post-lift state: a failure step gives back exactly P.
        env._potential.prev_post = 0.2
        g, dp = env._potential.step_gains(0.9, failed=True)
        assert dp == pytest.approx(-0.2)
    finally:
        env.close()


def test_net256_config_is_hs11_with_a_wider_network(hs11_config) -> None:
    wide, base = load_config(PACKAGE_DIR / "config_hs11_net256.yaml"), load_config(hs11_config)
    assert wide["training"]["network_architecture"] == [256, 256] and base["training"]["network_architecture"] == [128, 128]
    wide["training"]["network_architecture"] = base["training"]["network_architecture"]
    assert wide == base
