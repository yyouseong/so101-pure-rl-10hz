"""hs2 (stable grasp): hs1 plus jaw contact and depth in stage 2, no-slip and a still gripper while
holding, and a straight-lift term from the lift-start latch."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs2 as H2
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge
from pure_rl.kinematics import CUBE_HALF, SURFACE_Z, TARGET_XY
from tests.test_hs1_reward import _state

BOARD = SURFACE_Z


def _pot(**latches) -> H2.StableGraspPotential:
    pot = H2.StableGraspPotential(BOARD, 1.745, -0.175)
    for name, value in latches.items():
        setattr(pot, name, value)
    return pot


def _observe(state, *, lifted=False, pot=None):
    judge = PickPlaceJudge()
    judge.lifted = lifted
    return (pot or _pot()).observe(judge, state)


def _between(**kw):
    """A stage-2 state: cube between the open jaws, jaw sites at the cube centre height."""
    cube = np.array([0.30, 0.0, BOARD + CUBE_HALF])
    base = dict(
        between_jaws=True, jaw_pivot=cube + [0.0, 0.0, 0.08],
        tcp=cube + [-0.02, 0.0, -0.002], fingertip=cube + [0.02, 0.0, -0.002], pair_distance=0.01,
    )
    base.update(kw)
    return _state(**base)


@pytest.fixture(scope="module")
def hs2_config():
    """config_hs2.yaml differs from config_hs1.yaml only in reward_version."""
    path = PACKAGE_DIR / "config_hs2.yaml"
    hs2, hs1 = load_config(path), load_config(PACKAGE_DIR / "config_hs1.yaml")
    assert hs2["reward_version"] == "hs2"
    assert {k: v for k, v in hs2.items() if k != "reward_version"} == {k: v for k, v in hs1.items() if k != "reward_version"}
    return path


def test_stage2_pays_for_contact_and_depth_not_for_closing_in_the_air() -> None:
    open_far = _observe(_between(pair_distance=0.010, grip=0.30))
    closed_air = _observe(_between(pair_distance=0.010, grip=-0.10))
    touching = _observe(_between(pair_distance=0.0, grip=0.30))
    assert open_far.stage == closed_air.stage == touching.stage == 2
    assert "closing" not in open_far.terms
    assert closed_air.value == pytest.approx(open_far.value)  # C: closing without contact earns nothing
    assert touching.value > open_far.value and touching.terms["jaw_contact"] == 1.0
    shallow = _observe(_between())
    deep = _observe(_between(tcp=_between().tcp - [0, 0, H2.DEPTH_M], fingertip=_between().fingertip - [0, 0, H2.DEPTH_M]))
    assert shallow.terms["depth"] < deep.terms["depth"] == pytest.approx(1.0)  # B
    assert shallow.value < deep.value


def test_wedge_depth_sign() -> None:
    pivot, gf, ft = np.array([0, 0, 0.1]), np.array([-0.02, 0, 0.0]), np.array([0.02, 0, 0.0])
    assert H2.wedge_depth(pivot, gf, ft, np.array([0, 0, 0.004])) == pytest.approx(0.004)
    assert H2.wedge_depth(pivot, gf, ft, np.array([0, 0, -0.003])) == pytest.approx(-0.003)


def test_holding_pays_for_no_slip_and_a_still_gripper() -> None:
    held = dict(enclosed_fraction=1.0, both_jaws=True, between_jaws=True, cube_bottom=0.02)
    still = _observe(_state(**held, action=np.zeros(6), slip_speed=0.01), lifted=True)
    squeeze = _observe(_state(**held, action=np.r_[np.zeros(5), -0.2], slip_speed=0.01), lifted=True)
    slipping = _observe(_state(**held, action=np.zeros(6), slip_speed=0.2), lifted=True)
    assert still.stage == squeeze.stage == slipping.stage == 3
    assert still.terms["c_hold"] == 1.0 and squeeze.terms["c_hold"] < 0.01  # A: hs1 gave the squeeze 1.0
    assert still.value > squeeze.value and still.value > slipping.value
    assert slipping.terms["no_slip"] < 0.01 < still.terms["no_slip"]
    carry = _observe(_state(**{**held, "cube_bottom": 0.05}, slip_speed=0.01), lifted=True, pot=_pot(h_peak=0.05))
    assert carry.stage == 4 and "no_slip" in carry.terms


def test_straight_lift_uses_the_lift_start_latch() -> None:
    held = dict(enclosed_fraction=1.0, both_jaws=True, between_jaws=True)
    pot = _pot()
    start = _state(**held, cube_bottom=0.002, cube_xy_speed=0.12)  # step-end speed swing of a straight lift
    p0 = _observe(start, lifted=True, pot=pot)
    assert p0.stage == 3 and p0.terms["straight_lift"] == 1.0 and "vertical_first" not in p0.terms
    assert np.allclose(pot.references()[4][:2], start.cube[:2])
    up = _observe(dataclasses.replace(start, cube_bottom=0.02), lifted=True, pot=pot)
    dragged = _observe(dataclasses.replace(start, cube_bottom=0.02, cube=start.cube + [0.03, 0, 0]), lifted=True, pot=pot)
    assert up.terms["straight_lift"] == 1.0 and dragged.terms["straight_lift"] < 0.1
    _observe(start, lifted=False, pot=pot)
    assert pot.xy_at_lift is None and not np.any(pot.references()[4])


def test_hs2_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(400):
        s = _state(
            tcp=np.array([rng.uniform(0.15, 0.45), rng.uniform(-0.15, 0.15), BOARD + rng.uniform(0, 0.2)]),
            cube_speed=rng.uniform(0, 0.3), monitor_clear_mm=rng.uniform(0, 100),
            action=rng.uniform(-1, 1, 6), prev_action=rng.uniform(-1, 1, 6),
            cube_bottom=rng.choice([0.0, rng.uniform(0, 0.1)]), enclosed_fraction=rng.choice([0.0, 0.5, 1.0]),
            between_jaws=bool(rng.integers(2)), both_jaws=bool(rng.integers(2)),
            jaw_pivot=rng.uniform(-0.1, 0.4, 3), pair_distance=rng.uniform(0, 0.05), slip_speed=rng.uniform(0, 0.5),
            cube=np.array([rng.choice([0.30, TARGET_XY[0]]), 0.0, BOARD + CUBE_HALF]),
        )
        judge = PickPlaceJudge()
        judge.lifted, judge.resting_inside = bool(rng.integers(2)), bool(rng.integers(2))
        p = _pot(h_peak=rng.choice([0.0, H.LIFT_H_M])).observe(judge, s)
        seen.add(p.stage)
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())
    assert seen >= {0, 2, 3, 4, 5, 6}


def test_hs2_teachers_carry_their_own_environment_version(hs2_config) -> None:
    from pure_rl.observation import HS1_TEACHER_ENV_VERSION, HS2_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs2") == HS2_TEACHER_ENV_VERSION != HS1_TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("actor", "hs2") == expected_version_for_obs_mode("actor")
    env = PureRLPickPlace20HzEnv(config_path=hs2_config, obs_mode="privileged")
    try:
        assert env.environment_version == HS2_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H2.StableGraspPotential)
    finally:
        env.close()


def test_hs2_env_rollout_is_finite_and_banded(hs2_config) -> None:
    env = PureRLPickPlace20HzEnv(config_path=hs2_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        rng = np.random.default_rng(3)
        env.reset(seed=101)
        for _ in range(80):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            s = info["stage_idx"]
            assert s / H.N_STAGES_HS1 <= info["phi"] < (s + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()
