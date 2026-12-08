"""pbt3: side-grasp 4D action and the continuous five-stage potential on pbt1's reward form."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt3 as P3
from pure_rl.action import SIDE_GRIP_OPEN_RAD, SIDE_ROLL_RAD, SIDE_TILT_RAD
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.kinematics import TARGET_XY
from pure_rl.observation import ACTOR_OBS_SIZE
from pure_rl.reward_hs1 import HS1State
from tests.test_hs13_reward import FLOOR_SLOT

DIRTY_SLOT = FLOOR_SLOT + 4  # refs: [d0 <- carried, d_lift <- peak, grip at grasp <- bonus lost, grip at place]


@pytest.fixture(scope="module")
def pbt3_config():
    path = PACKAGE_DIR / "config_pbt3.yaml"
    pbt3, pbt2 = load_config(path), load_config(PACKAGE_DIR / "config_pbt2.yaml")
    assert pbt3["reward_version"] == "pbt3" and pbt3["task"]["action_mode"] == "side4"
    for c in (pbt3, pbt2):
        c.pop("reward_version")
        c["task"].pop("action_mode")
    assert pbt3 == pbt2  # gamma, gSDE, contacts, ready starts and [256, 256] as pbt2
    return path


def _judge(lifted=False, inside=False, released=False, hold=0.0, clean=True):
    return SimpleNamespace(lifted=lifted, resting_inside=inside, released=released, hold_fraction=hold, clean=clean)


def _state(cube, mid, gap=P3.GAP_OPEN_M, both=False, between=False, bottom=0.0):
    cube, mid = np.asarray(cube, float), np.asarray(mid, float)
    half = np.array([0.0, gap / 2, 0.0])
    z3 = np.zeros(3)
    return HS1State(board_top=0.0, tcp=mid - half, fingertip=mid + half, finger_axis=z3, closing_axis=z3, cube=cube,
                    cube_rot=np.eye(3), cube_speed=0.0, cube_xy_speed=0.0, cube_bottom=bottom, grip=0.5, jaw_gap=gap,
                    between_jaws=between, both_jaws=both, enclosed_fraction=0.0, robot_cube=both, n_visible=4,
                    monitor_clear_mm=100.0, action=np.zeros(6), prev_action=np.zeros(6))


def _phi(pot, judge, s):
    return 5 * pot.observe(judge, s).value


def test_potential_is_continuous_across_stages() -> None:
    pot = P3.SideGraspPotential(0.0, 1.745, -0.175)
    c = np.array([0.30, 0.0, 0.0125])
    far = _phi(pot, _judge(), _state(c, c + [-0.15, 0, 0.05]))
    near = _phi(pot, _judge(), _state(c, c + [-0.02, 0, 0]))
    straddle = _phi(pot, _judge(), _state(c, c, between=True))
    closed = _phi(pot, _judge(), _state(c, c, gap=P3.GAP_CUBE_M, between=True))
    assert far < near < straddle < closed == pytest.approx(1.0)  # approach pays along the whole way, no wrist term
    grasped = _phi(pot, _judge(), _state(c, c, gap=P3.GAP_CUBE_M, both=True, between=True))
    assert grasped == pytest.approx(1.0)  # 0 -> 1 without a jump
    half = _phi(pot, _judge(lifted=True), _state(c, c, gap=P3.GAP_CUBE_M, both=True, between=True, bottom=0.006))
    assert half == pytest.approx(1.48)
    high = _phi(pot, _judge(lifted=True), _state(c, c, gap=P3.GAP_CUBE_M, both=True, bottom=0.02))
    assert 2.0 < high < 3.0 and pot.carried
    goal = np.array([*TARGET_XY, 0.0125])
    lowered = _phi(pot, _judge(lifted=True, inside=True), _state(goal, goal, gap=P3.GAP_CUBE_M, both=True, bottom=0.0))
    assert lowered == pytest.approx(3.0) and lowered > high  # carried to the target and set down
    released = _phi(pot, _judge(lifted=True, inside=True, released=True), _state(goal, goal, gap=P3.GAP_CUBE_M))
    assert released == pytest.approx(3.0)  # 2 -> 3 without a jump
    opened = _phi(pot, _judge(lifted=True, inside=True, released=True, hold=0.5),
                  _state(goal, goal, gap=P3.GAP_CUBE_M + P3.OPEN_MARGIN_M))
    assert opened == pytest.approx(4.5)
    dropped = _phi(pot, _judge(lifted=False), _state(c, c + [-0.05, 0, 0.05]))
    assert dropped < 1.0 and not pot.carried  # losing the cube returns the potential


def test_carry_rewards_moving_and_lowering_toward_the_target() -> None:
    def carry(e, u):
        pot = P3.SideGraspPotential(0.0, 1.745, -0.175)
        pot.carried = True
        cube = np.array([TARGET_XY[0] - e, 0.0, 0.0125 + u])
        return _phi(pot, _judge(lifted=True), _state(cube, cube, gap=P3.GAP_CUBE_M, both=True, bottom=u))
    assert carry(0.12, 0.05) < carry(0.06, 0.05) < carry(0.0, 0.05) < carry(0.0, 0.01)


def test_floor_stuck_term() -> None:
    _, t = P3.pbt3_reward(0.2, 0.2, 0.998, success=False, clean=True, failed=False, floor_stuck=True)
    assert t["floor_stuck"] == -0.1 and set(t) == {"shaping", "time", "success", "failure", "floor_stuck"}


def test_side_interface_reaches_the_pose(pbt3_config) -> None:
    env = PureRLPickPlace20HzEnv(config_path=pbt3_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        ai = env.action_interface
        assert ai.action_dim == 4 and ai.gripper_target(1.0) == pytest.approx(SIDE_GRIP_OPEN_RAD)
        env.reset(seed=101)
        for _ in range(30):  # forward and down from the ready pose, where 75 degrees is out of reach
            obs, reward, terminated, truncated, info = env.step(np.array([1, 0, -1, 1], np.float32))
            assert not info["ik_rejected"]
        q = env.data.qpos[ai.qadr]
        assert np.degrees(0.5 * np.pi - (q[1] + q[2] + q[3])) == pytest.approx(np.degrees(SIDE_TILT_RAD), abs=4)
        assert q[4] == pytest.approx(SIDE_ROLL_RAD, abs=0.02)
        rng = np.random.default_rng(1)
        for _ in range(300):
            a = rng.uniform(-1, 1, 4).astype(np.float32)
            a[2] = min(a[2], -0.5)
            obs, reward, terminated, truncated, info = env.step(a)
            j, t = env.judge, info["reward_terms"]
            assert reward == pytest.approx(sum(t.values()))
            assert t["floor_stuck"] == (-0.1 if j.floor_run > 5 else 0.0)
            assert obs[FLOOR_SLOT] == pytest.approx(2 * min(1.0, j.floor_run / 6) - 1, abs=1e-6)
            assert obs[DIRTY_SLOT] == pytest.approx(-1.0 if j.clean else 1.0, abs=1e-6)
            if terminated or truncated:
                break
        assert DIRTY_SLOT < ACTOR_OBS_SIZE + 30
    finally:
        env.close()
