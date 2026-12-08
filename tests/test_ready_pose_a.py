"""Ready pose A (task.ready_qpos, user decision 2026-12-09) and the Enter-started real trials."""

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from pure_rl.action import READY_QPOS, READY_QPOS_A
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv

ROOT = Path(__file__).resolve().parents[1]
CFG_A = ROOT / "pure_rl" / "config_pbt4_net128_readyA.yaml"


def _env(cfg):
    return PureRLPickPlace20HzEnv(config_path=cfg, dr_config=DRConfig.clean(), obs_mode="privileged", eval_mode=True)


def test_config_sets_ready_pose_a():
    task = yaml.safe_load(CFG_A.read_text(encoding="utf-8"))["task"]
    assert np.allclose(task["ready_qpos"], READY_QPOS_A)
    env = _env(CFG_A)
    try:
        assert np.allclose(env.q_ready, READY_QPOS_A)
        for seed in (100, 105, 129):
            env.reset(seed=seed)
            q = env.data.qpos[env.action_interface.qadr]
            assert np.allclose(q, READY_QPOS_A, atol=1e-9)
            c = env.mon.contacts(env.data)
            assert not (c["robot_cube"] or c["robot_obstacle"] or c["robot_floor"])
            bt = env._step_contacts.board_top
            # Folded pose: gripperframe behind the spawn area, a few cm above the board.
            g = env._gripperframe()
            assert 0.14 < g[0] < 0.18 and 0.03 < g[2] - bt < 0.06
    finally:
        env.close()


def test_default_ready_pose_unchanged():
    env = _env(ROOT / "pure_rl" / "config_pbt4_net128.yaml")
    try:
        assert np.allclose(env.q_ready, READY_QPOS)
    finally:
        env.close()


def test_invalid_ready_qpos_rejected(tmp_path):
    cfg = yaml.safe_load(CFG_A.read_text(encoding="utf-8"))
    cfg["task"]["ready_qpos"] = [0.0, -2.5, 1.4, 1.35, 1.57, 0.2]  # shoulder_lift beyond its range
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        _env(path)


def test_side4_reaches_the_spawn_area_from_ready_pose_a():
    from pure_rl.action import ACTION_SCALE_XYZ_M

    env = _env(CFG_A)
    try:
        env.reset(seed=102)  # nearest spawn (x 0.28): the longest reach in the DEV seeds 100-109
        bt = env._step_contacts.board_top
        cube = env._cube_pos().copy()
        goal = np.array([cube[0], cube[1], bt + 0.05])
        rejected = floor = 0
        for _ in range(100):
            mid = 0.5 * (env._gripperframe() + env._moving_fingertip())
            a = np.zeros(4)
            a[:3] = np.clip((goal - mid) / ACTION_SCALE_XYZ_M, -1, 1)
            a[3] = 0.5
            _, _, _, _, info = env.step(a)
            rejected += info["ik_rejected"]
            floor += info["any_robot_floor"]
        mid = 0.5 * (env._gripperframe() + env._moving_fingertip())
        assert rejected == 0 and floor == 0
        assert np.linalg.norm(goal - mid) < 0.005
    finally:
        env.close()


class _FakeRealBackend:
    """Torque-on real robot whose joints follow each target at once."""

    is_simulated = False

    def __init__(self, q0):
        self.q = np.asarray(q0, dtype=np.float64).copy()
        self.n_targets = 0

    def check_watchdog(self):
        pass

    def get_joint_positions(self):
        return self.q.copy()

    def send_joint_target(self, q6, dt_s):
        self.q = np.asarray(q6, dtype=np.float64).copy()
        self.n_targets += 1


def test_move_to_ready_and_hold_until_enter():
    from pure_rl.real_controller import PureRLRealController

    ctrl = PureRLRealController(vision=None, policy_model=object(), config_path=str(CFG_A))
    try:
        assert np.allclose(ctrl.q_ready, READY_QPOS_A)
        backend = _FakeRealBackend(READY_QPOS)
        ctrl.move_to_ready(backend)
        assert np.allclose(backend.q, READY_QPOS_A)
        stop = threading.Event()
        t = threading.Thread(target=ctrl.hold_ready, args=(backend, stop), daemon=True)
        n0 = backend.n_targets
        t.start()
        time.sleep(0.2)
        stop.set()
        t.join(timeout=1.0)
        assert not t.is_alive()
        # Held by a steady stream (100 Hz publish ticks), never older than the arm_driver 300 ms timeout.
        assert backend.n_targets - n0 >= 10
        assert np.allclose(backend.q, READY_QPOS_A)
    finally:
        ctrl.close()
