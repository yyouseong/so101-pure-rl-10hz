"""hs4 (contact slope): hs3 with closing and a 15 mm contact slope in stage 2."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs3 as H3
from pure_rl import reward_hs4 as H4
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs1_reward import _state
from tests.test_hs3_reward import BOARD, CUBE, _floor_stall, _observe


def _pot() -> H4.ContactSlopePotential:
    return H4.ContactSlopePotential(BOARD, 1.745, -0.175)


def _closing_states():
    """Stage-2 straddle states while the jaws close on the cube: (gap, e_pair) measured in the scene
    (hs1 3M stall pose seed 102 forced down, a_grip = -0.3 per step)."""
    out = []
    for gap, e_pair, both in ((0.054, 0.0136, False), (0.047, 0.0135, False), (0.042, 0.0128, False),
                              (0.037, 0.0068, False), (0.030, 0.0007, False), (0.024, 0.0001, True)):
        half = gap / 2
        out.append(_floor_stall(tcp=np.array([CUBE[0] - half, 0.0, BOARD + 0.0126]),
                                fingertip=np.array([CUBE[0] + half, 0.0, BOARD + 0.0138]),
                                jaw_gap=gap, pair_distance=e_pair, both_jaws=both))
    return out


@pytest.fixture(scope="module")
def hs4_config():
    path = PACKAGE_DIR / "config_hs4.yaml"
    hs4, hs3 = load_config(path), load_config(PACKAGE_DIR / "config_hs3.yaml")
    assert hs4["reward_version"] == "hs4"
    assert {k: v for k, v in hs4.items() if k != "reward_version"} == {k: v for k, v in hs3.items() if k != "reward_version"}
    return path


def test_stage2_score_rises_with_every_closing_step() -> None:
    values = []
    for s in _closing_states():
        p = _observe(_pot(), s)
        assert p.stage == 2 and set(H4.ContactSlopePotential._stage_progress(_pot(), _judge(), s)[1]) == {"closing", "jaw_contact", "hold"}
        values.append(p.value)
    assert all(b > a for a, b in zip(values, values[1:]))
    hs3 = [_observe(H3.StraddlePotential(BOARD, 1.745, -0.175), s).value for s in _closing_states()]
    assert values[1] - values[0] > 3 * abs(hs3[1] - hs3[0])  # hs3 was flat over the first closing step
    assert values[0] > hs3[0]


def _judge():
    from pure_rl.judge import PickPlaceJudge
    return PickPlaceJudge()


def test_closing_is_full_once_both_jaws_touch_and_open_gap_is_zero() -> None:
    touching = _observe(_pot(), _floor_stall(both_jaws=True, pair_distance=0.0, jaw_gap=0.030))
    assert touching.terms["closing"] == 1.0 and touching.terms["hold"] == 1.0
    assert _observe(_pot(), _floor_stall(jaw_gap=H4.GAP_OPEN_M)).terms["closing"] == 0.0
    assert _observe(_pot(), _floor_stall(jaw_gap=0.0475)).terms["closing"] == pytest.approx(0.5)
    assert _observe(_pot(), _floor_stall(pair_distance=0.012)).terms["jaw_contact"] == pytest.approx(1 - np.tanh(0.8))


def test_closing_is_not_paid_outside_stage_2() -> None:
    hover = _state(jaw_gap=0.030)  # stage 0/1 over the cube, jaws nearly closed in the air
    p = _observe(_pot(), hover)
    assert p.stage < 2 and "closing" not in p.terms


def test_hs4_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(6)
    for _ in range(300):
        tcp = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.03, 0.03), BOARD + rng.uniform(0.005, 0.05)])
        s = _state(
            tcp=tcp, fingertip=tcp + [rng.uniform(0.02, 0.07), rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)],
            cube=CUBE, action=rng.uniform(-1, 1, 6), both_jaws=bool(rng.integers(2)), jaw_gap=rng.uniform(0.0, 0.09),
            enclosed_fraction=rng.choice([0.0, 0.5, 1.0]), jaw_pivot=tcp + [0.02, 0, 0.08],
            pair_distance=rng.uniform(0, 0.05), slip_speed=rng.uniform(0, 0.5),
        )
        p = _observe(_pot(), s, lifted=bool(rng.integers(2)))
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs4_teachers_carry_their_own_environment_version(hs4_config) -> None:
    from pure_rl.observation import HS3_TEACHER_ENV_VERSION, HS4_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs4") == HS4_TEACHER_ENV_VERSION != HS3_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs4_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS4_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H4.ContactSlopePotential)
        rng = np.random.default_rng(7)
        for _ in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            st = info["stage_idx"]
            assert st / H.N_STAGES_HS1 <= info["phi"] < (st + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()
