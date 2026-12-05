"""hs5 (contact grasp): hs4 with both-jaw contact as the start of stage 3 and a still gripper there."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs4 as H4
from pure_rl import reward_hs5 as H5
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs1_reward import _state
from tests.test_hs3_reward import BOARD, CUBE, _floor_stall, _observe


def _pot() -> H5.ContactGraspPotential:
    return H5.ContactGraspPotential(BOARD, 1.745, -0.175)


def _contact(**kw):
    """Both jaws on the cube from a straddle at the TCP floor, cube still on the board."""
    base = dict(both_jaws=True, pair_distance=0.0, jaw_gap=0.026, action=np.zeros(6), slip_speed=0.0)
    base.update(kw)
    return _floor_stall(tcp=np.array([CUBE[0] - 0.013, 0.0, BOARD + 0.0126]),
                        fingertip=np.array([CUBE[0] + 0.013, 0.0, BOARD + 0.0138]), **base)


@pytest.fixture(scope="module")
def hs5_config():
    path = PACKAGE_DIR / "config_hs5.yaml"
    hs5, hs4 = load_config(path), load_config(PACKAGE_DIR / "config_hs4.yaml")
    assert hs5["reward_version"] == "hs5"
    assert {k: v for k, v in hs5.items() if k != "reward_version"} == {k: v for k, v in hs4.items() if k != "reward_version"}
    return path


def test_contact_before_the_lift_is_stage_3_and_a_jump_over_parking() -> None:
    parked = _observe(_pot(), _floor_stall(jaw_gap=0.058, pair_distance=0.014))
    touching = _observe(_pot(), _contact())
    assert parked.stage == 2 and touching.stage == 3
    assert {"lift", "straight_lift", "no_slip", "grip_still"} <= set(touching.terms) and touching.terms["lift"] == 0.0
    assert touching.value - parked.value > 0.1  # measured: 0.48 against 0.34 for parking
    hs4 = _observe(H4.ContactSlopePotential(BOARD, 1.745, -0.175), _contact())
    assert hs4.stage == 2 and touching.value > hs4.value + 0.05


def test_still_gripper_pays_more_than_squeezing_or_opening_while_in_contact() -> None:
    still, squeeze, opening = (_observe(_pot(), _contact(action=np.r_[np.zeros(5), g])) for g in (0.0, -0.05, 0.5))
    assert still.terms["grip_still"] == 1.0 and squeeze.terms["grip_still"] == pytest.approx(1 - np.tanh(1.0))
    assert still.value > squeeze.value > opening.value
    assert still.stage == squeeze.stage == opening.stage == 3


def test_lifting_pays_height_and_keeps_grip_still() -> None:
    low = _observe(_pot(), _contact())
    lifted = _observe(_pot(), _contact(cube_bottom=0.02, cube=CUBE + [0, 0, 0.02]), lifted=True)
    assert lifted.stage == 3 and "grip_still" in lifted.terms and lifted.value > low.value


def test_losing_contact_before_the_lift_falls_back_to_stage_2() -> None:
    p = _observe(_pot(), _contact(both_jaws=False, pair_distance=0.004))
    assert p.stage == 2 and "grip_still" not in p.terms


def test_hs5_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(8)
    seen = set()
    for _ in range(300):
        tcp = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.03, 0.03), BOARD + rng.uniform(0.005, 0.05)])
        s = _state(
            tcp=tcp, fingertip=tcp + [rng.uniform(0.02, 0.07), rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)],
            cube=CUBE, action=rng.uniform(-1, 1, 6), both_jaws=bool(rng.integers(2)), jaw_gap=rng.uniform(0.0, 0.09),
            enclosed_fraction=rng.choice([0.0, 0.5, 1.0]), jaw_pivot=tcp + [0.02, 0, 0.08],
            pair_distance=rng.uniform(0, 0.05), slip_speed=rng.uniform(0, 0.5),
        )
        p = _observe(_pot(), s, lifted=bool(rng.integers(2)))
        seen.add(p.stage)
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())
    assert {2, 3} <= seen


def test_hs5_teachers_carry_their_own_environment_version(hs5_config) -> None:
    from pure_rl.observation import HS4_TEACHER_ENV_VERSION, HS5_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs5") == HS5_TEACHER_ENV_VERSION != HS4_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs5_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS5_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H5.ContactGraspPotential)
        rng = np.random.default_rng(9)
        for _ in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            st = info["stage_idx"]
            assert st / H.N_STAGES_HS1 <= info["phi"] < (st + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()
