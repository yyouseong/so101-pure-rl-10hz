"""hs6 (grip force): hs5 with a squeeze hold in stages 3-5 and the 0.5 N*m gripper in config_hs6.yaml."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs5 as H5
from pure_rl import reward_hs6 as H6
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from tests.test_hs1_reward import _state
from tests.test_hs3_reward import BOARD, CUBE, _floor_stall, _observe
from tests.test_hs5_reward import _contact


def _pot() -> H6.GripForcePotential:
    return H6.GripForcePotential(BOARD, 1.745, -0.175)


def _grip(a: float) -> np.ndarray:
    return np.r_[np.zeros(5), a]


@pytest.fixture(scope="module")
def hs6_config():
    path = PACKAGE_DIR / "config_hs6.yaml"
    hs6, hs5 = load_config(path), load_config(PACKAGE_DIR / "config_hs5.yaml")
    assert hs6["reward_version"] == "hs6"
    assert hs6["task"]["gripper_force_limit_nm"] == H6.HS6_GRIPPER_FORCE_NM
    strip = lambda c: {k: v for k, v in c.items() if k not in ("reward_version", "task")}
    assert strip(hs6) == strip(hs5)
    assert {k: v for k, v in hs6["task"].items() if k != "gripper_force_limit_nm"} == hs5["task"]
    return path


def test_squeezing_holds_and_opening_does_not() -> None:
    squeeze, still, opening = (_observe(_pot(), _contact(action=_grip(a))) for a in (-0.5, 0.0, 0.2))
    assert squeeze.stage == still.stage == opening.stage == 3
    assert squeeze.terms["grip_hold"] == still.terms["grip_hold"] == 1.0 == squeeze.terms["c_hold"]
    assert opening.terms["grip_hold"] < 0.05 and squeeze.value > opening.value
    hs5 = _observe(H5.ContactGraspPotential(BOARD, 1.745, -0.175), _contact(action=_grip(-0.5)))
    assert squeeze.value > hs5.value  # hs5 paid a still command only


def test_pre_lift_stage_3_pays_height_slip_and_hold_only() -> None:
    p = _observe(_pot(), _contact(action=_grip(-0.5)))
    assert {k for k in p.terms if not k.startswith("c_")} == {"lift", "no_slip", "grip_hold"}
    up = _observe(_pot(), _contact(action=_grip(-0.5), cube_bottom=0.02, cube=CUBE + [0, 0, 0.02]), lifted=True)
    assert up.stage == 3 and {"lift", "straight_lift", "no_slip", "grip_hold"} <= set(up.terms) and up.value > p.value


def test_stage_2_is_hs5s() -> None:
    s = _floor_stall(jaw_gap=0.050, pair_distance=0.012, action=_grip(-0.3))
    assert _observe(_pot(), s).terms == _observe(H5.ContactGraspPotential(BOARD, 1.745, -0.175), s).terms


def test_hs6_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(10)
    for _ in range(300):
        tcp = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.03, 0.03), BOARD + rng.uniform(0.005, 0.05)])
        s = _state(
            tcp=tcp, fingertip=tcp + [rng.uniform(0.02, 0.07), rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)],
            cube=CUBE, action=rng.uniform(-1, 1, 6), both_jaws=bool(rng.integers(2)), jaw_gap=rng.uniform(0.0, 0.09),
            enclosed_fraction=rng.choice([0.0, 0.5, 1.0]), jaw_pivot=tcp + [0.02, 0, 0.08],
            pair_distance=rng.uniform(0, 0.05), slip_speed=rng.uniform(0, 0.5), cube_bottom=rng.choice([0.0, 0.03, 0.06]),
        )
        p = _observe(_pot(), s, lifted=bool(rng.integers(2)))
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())


def test_hs6_env_has_the_gripper_force_limit_and_its_own_version(hs6_config) -> None:
    from pure_rl.observation import HS5_TEACHER_ENV_VERSION, HS6_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs6") == HS6_TEACHER_ENV_VERSION != HS5_TEACHER_ENV_VERSION
    env = PureRLPickPlace20HzEnv(config_path=hs6_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    other = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_hs5.yaml", dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        gid = env.model.actuator("gripper").id
        assert np.allclose(env.model.actuator_forcerange[gid], [-0.5, 0.5])
        assert np.allclose(other.model.actuator_forcerange[gid], [-3.35, 3.35])  # MJCF value, untouched elsewhere
        assert env.environment_version == HS6_TEACHER_ENV_VERSION
        env.reset(seed=101)
        assert isinstance(env._potential, H6.GripForcePotential)
        rng = np.random.default_rng(11)
        for _ in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            st = info["stage_idx"]
            assert st / H.N_STAGES_HS1 <= info["phi"] < (st + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()
        other.close()
