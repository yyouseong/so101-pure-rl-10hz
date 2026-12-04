"""hs3 (straddle entry): hs2 plus a stage-2 entry when the jaws straddle the cube below its top face."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs2 as H2
from pure_rl import reward_hs3 as H3
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge
from pure_rl.kinematics import CUBE_HALF, SURFACE_Z
from tests.test_hs1_reward import _state

BOARD = SURFACE_Z
CUBE = np.array([0.30, 0.0, BOARD + CUBE_HALF - 0.0001])


def _floor_stall(**kw):
    """The hs1 3M stage-1 stall forced down (seed 102): fingers near vertical, gripperframe at the
    week11 TCP floor 12.6 mm over the board, moving tip 13.8 mm, cube centre 12.4 mm, gap 54 mm."""
    base = dict(
        cube=CUBE, tcp=np.array([0.273, 0.0, BOARD + 0.0126]), fingertip=np.array([0.327, 0.0, BOARD + 0.0138]),
        jaw_gap=0.054, between_jaws=False, jaw_pivot=np.array([0.31, 0.0, BOARD + 0.09]), pair_distance=0.0145,
    )
    base.update(kw)
    return _state(**base)


def _observe(pot, state, *, lifted=False):
    judge = PickPlaceJudge()
    judge.lifted = lifted
    return pot.observe(judge, state)


def _pots():
    return H2.StableGraspPotential(BOARD, 1.745, -0.175), H3.StraddlePotential(BOARD, 1.745, -0.175)


@pytest.fixture(scope="module")
def hs3_config():
    """config_hs3.yaml differs from config_hs2.yaml only in reward_version."""
    path = PACKAGE_DIR / "config_hs3.yaml"
    hs3, hs2 = load_config(path), load_config(PACKAGE_DIR / "config_hs2.yaml")
    assert hs3["reward_version"] == "hs3"
    assert {k: v for k, v in hs3.items() if k != "reward_version"} == {k: v for k, v in hs2.items() if k != "reward_version"}
    return path


def test_straddle_geometry() -> None:
    gf, ft = np.array([0.273, 0.0, BOARD + 0.0126]), np.array([0.327, 0.0, BOARD + 0.0138])
    assert H3.cube_straddled(gf, ft, CUBE)
    assert not H3.cube_straddled(gf + [0, 0, 0.02], ft + [0, 0, 0.02], CUBE)          # above the top face
    assert not H3.cube_straddled(gf, ft - [0.04, 0, 0], CUBE)                          # centre beyond a jaw
    assert not H3.cube_straddled(gf + [0, 0.013, 0], ft + [0, 0.013, 0], CUBE)         # line misses the cube
    assert H3.cube_straddled(gf + [0, 0.012, 0], ft + [0, 0.012, 0], CUBE)
    assert not H3.cube_straddled(gf, gf, CUBE)


def test_floor_stall_reaches_stage_2_only_in_hs3() -> None:
    hs2, hs3 = _pots()
    old, new = _observe(hs2, _floor_stall()), _observe(hs3, _floor_stall())
    assert old.stage == 1 and new.stage == 2
    assert "enclosed_hold" not in new.terms and new.terms["hold"] == 0.0
    assert {"jaw_contact", "depth"} <= set(new.terms)


def test_hold_pays_for_both_jaws_and_hovering_stays_in_stage_1() -> None:
    _, hs3 = _pots()
    touching = _observe(hs3, _floor_stall(both_jaws=True, pair_distance=0.0))
    assert touching.stage == 2 and touching.terms["hold"] == 1.0 and touching.terms["jaw_contact"] == 1.0
    assert touching.value > _observe(H3.StraddlePotential(BOARD, 1.745, -0.175), _floor_stall()).value
    hover = _floor_stall(tcp=_floor_stall().tcp + [0, 0, 0.015], fingertip=_floor_stall().fingertip + [0, 0, 0.015])
    assert _observe(H3.StraddlePotential(BOARD, 1.745, -0.175), hover).stage == 1


def test_lifting_a_straddle_grasp_is_stage_3() -> None:
    _, hs3 = _pots()
    lifted = _floor_stall(both_jaws=True, cube_bottom=0.01, cube=CUBE + [0, 0, 0.01], pair_distance=0.0)
    p = _observe(hs3, lifted, lifted=True)
    assert p.stage == 3 and "no_slip" in p.terms


def test_hs3_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(4)
    for _ in range(300):
        tcp = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.03, 0.03), BOARD + rng.uniform(0.005, 0.05)])
        s = _state(
            tcp=tcp, fingertip=tcp + [rng.uniform(0.02, 0.07), rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)],
            cube=CUBE, action=rng.uniform(-1, 1, 6), both_jaws=bool(rng.integers(2)),
            enclosed_fraction=rng.choice([0.0, 0.5, 1.0]), jaw_pivot=tcp + [0.02, 0, 0.08],
            pair_distance=rng.uniform(0, 0.05), slip_speed=rng.uniform(0, 0.5),
        )
        p = _observe(H3.StraddlePotential(BOARD, 1.745, -0.175), s, lifted=bool(rng.integers(2)))
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs3_teachers_carry_their_own_environment_version(hs3_config) -> None:
    from pure_rl.observation import HS2_TEACHER_ENV_VERSION, HS3_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs3") == HS3_TEACHER_ENV_VERSION != HS2_TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("actor", "hs3") == expected_version_for_obs_mode("actor")
    env = PureRLPickPlace20HzEnv(config_path=hs3_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS3_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H3.StraddlePotential)
        rng = np.random.default_rng(5)
        for _ in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            st = info["stage_idx"]
            assert st / H.N_STAGES_HS1 <= info["phi"] < (st + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()
