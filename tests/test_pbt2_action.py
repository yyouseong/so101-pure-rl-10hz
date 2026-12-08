"""pbt2: pbt1's reward with a 4D action (xyz + absolute gripper, wrist by tilt rule), ready-pose starts, [256, 256]."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl.action import EEF_LOW, ActionInterface, tilt_rad
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config


@pytest.fixture(scope="module")
def pbt2_config():
    path = PACKAGE_DIR / "config_pbt2.yaml"
    pbt2, pbt1 = load_config(path), load_config(PACKAGE_DIR / "config_pbt1.yaml")
    assert pbt2["reward_version"] == "pbt2" and pbt2["task"]["action_mode"] == "xyz_grip4"
    assert pbt2["training"]["network_architecture"] == [256, 256] and pbt2["training"]["visited_state_resets"] is False
    for c in (pbt2, pbt1):
        c.pop("reward_version")
        c["task"].pop("action_mode", None)
        c["training"].pop("network_architecture")
        c["training"].pop("visited_state_resets")
    assert pbt2 == pbt1  # only the agreed changes
    return path


@pytest.fixture(scope="module")
def env(pbt2_config):
    e = PureRLPickPlace20HzEnv(config_path=pbt2_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    yield e
    e.close()


def _pitch(q):
    return q[1] + q[2] + q[3]


def test_tilt_ik_reaches_the_workspace(env) -> None:
    ai: ActionInterface = env.action_interface
    qpos = env.data.qpos.copy()
    qpos[ai.qadr] = env.q_ready
    for x in np.linspace(0.175, 0.40, 10):
        for y in (-0.12, 0.0, 0.12):
            for z in (EEF_LOW[2], 0.03, 0.10):
                q, err = ai._solve_ik_tilt(qpos, np.array([x, y, z]), tilt_rad(x))
                assert err < 1e-3, (x, y, z, err)
                # The rule holds unless the wrist is at its limit (high up near x 0.30: up to 15 degrees more tilt).
                at_limit = q[3] >= ai.ranges[3, 1] - 1e-9
                assert at_limit or _pitch(q) == pytest.approx(0.5 * np.pi - tilt_rad(x), abs=1e-6)
                if z <= 0.03 and not at_limit:
                    assert _pitch(q) == pytest.approx(0.5 * np.pi - tilt_rad(x), abs=1e-6)


def test_finger_axis_follows_the_pitch_sum(env) -> None:
    ai, m = env.action_interface, env.model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = np.zeros(6)
        q[:4] = rng.uniform(-1, 1, 4)
        d.qpos[ai.qadr] = q
        mujoco.mj_kinematics(m, d)
        r = d.site_xmat[ai.sid_base].reshape(3, 3).T @ d.site_xmat[ai.sid_eef].reshape(3, 3)
        assert r[2, 0] == pytest.approx(-np.sin(_pitch(q)), abs=0.05)  # finger-axis z: tilt = pi/2 - pitch sum


def test_gripper_is_absolute_and_embed(env) -> None:
    ai = env.action_interface
    lo, hi = ai.ranges[5]
    assert ai.action_dim == 4 and env.action_space.shape == (4,)
    assert ai.gripper_target(-1) == pytest.approx(lo) and ai.gripper_target(1) == pytest.approx(hi)
    assert list(ai.embed(np.array([0.1, -0.2, 0.3, -0.9]))) == pytest.approx([0.1, -0.2, 0.3, 0.0, 0.0, -0.9])


def test_env_holds_the_rule_and_starts_at_ready(env) -> None:
    ai = env.action_interface
    env.reset(seed=101)
    rng = np.random.default_rng(3)
    for k in range(200):
        a = rng.uniform(-1, 1, 4).astype(np.float32)
        a[3] = -1.0 if k >= 100 else 1.0
        obs, reward, terminated, truncated, info = env.step(a)
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        assert info["failure_reason"] in ("", "out_of_workspace")
        if terminated or truncated:
            break
        q = env.data.qpos[ai.qadr]
        if k in (99, 199):
            assert abs(q[4]) < 1e-2  # roll at 0
            x = ai.eef_base(env.data)[0]
            assert q[3] >= ai.ranges[3, 1] - 0.05 or _pitch(q) == pytest.approx(0.5 * np.pi - tilt_rad(x), abs=0.1)
            assert q[5] > ai.ranges[5, 1] - 0.15 if k == 99 else q[5] < 0.8  # opened, then closing
    assert env._prev_action.shape == (6,) and env._prev_action[3] == env._prev_action[4] == 0.0
    assert not env.stage_archive and env.reset(seed=102)[1]["reset_stage"] == "ready"
