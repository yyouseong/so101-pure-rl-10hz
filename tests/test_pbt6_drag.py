"""pbt6a / pbt6b: pbt5 with the floor cost per mm of robot drag on the floor, from stage 1 on."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt6 as P6
from pure_rl.env import PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import StepFacts
from pure_rl.reward_pbt3 import pbt3_reward


@pytest.mark.parametrize("v", ["a", "b"])
def test_config_is_pbt5_with_the_pbt6_reward(v) -> None:
    pbt6, pbt5 = load_config(PACKAGE_DIR / f"config_pbt6{v}.yaml"), load_config(PACKAGE_DIR / "config_pbt5.yaml")
    assert pbt6.pop("reward_version") == f"pbt6{v}" and pbt5.pop("reward_version") == "pbt5"
    assert pbt6 == pbt5


def test_drag_cost_per_mm_from_stage_1() -> None:
    assert P6.DRAG_COST_PER_MM == {"pbt6a": 1.0, "pbt6b": 3.0}
    kw = dict(success=False, clean=True, failed=False, floor_stuck=False)
    for version, c in P6.DRAG_COST_PER_MM.items():
        _, t0 = P6.pbt6_reward(version, 0.1, 0.1, 0.998, drag_mm=5.0, stage=0, succeeded_before=False, **kw)
        assert t0["floor"] == 0.0  # no cost before the grasp until the first success (hs8 / hs12 froze in stage 0)
        _, t0 = P6.pbt6_reward(version, 0.1, 0.1, 0.998, drag_mm=5.0, stage=0, succeeded_before=True, **kw)
        assert t0["floor"] == pytest.approx(-c * 5.0)  # after the first success stage 0 is charged too
        for stage, before in ((1, False), (2, False), (3, True), (4, True)):
            r, t = P6.pbt6_reward(version, 0.3, 0.32, 0.998, drag_mm=1.7, stage=stage, succeeded_before=before, **kw)
            assert t["floor"] == pytest.approx(-c * 1.7)
            base, _ = pbt3_reward(0.3, 0.32, 0.998, **kw)
            assert r == pytest.approx(base - c * 1.7)


@pytest.fixture(scope="module")
def env():
    e = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt6a.yaml", eval_mode=True, obs_mode="privileged")
    yield e
    e.close()


def _sliding_on_the_floor(env):
    env.reset(seed=100)
    ai, m, d = env.action_interface, env.model, env.data
    q = d.qpos[ai.qadr].copy()
    q[3] = 1.3  # fingers into the board
    d.qpos[ai.qadr] = q
    d.qvel[:] = 0.0
    d.qvel[m.jnt_dofadr[m.joint("shoulder_pan").id]] = 0.5  # swing sideways along the board
    mujoco.mj_forward(m, d)
    return m, d


def test_drag_is_the_fastest_floor_touching_robot_geom_times_dt(env) -> None:
    m, d = _sliding_on_the_floor(env)
    mon = env.mon
    assert mon.contacts(d)["robot_floor"]
    v6, best = np.zeros(6), 0.0
    for i in range(int(d.ncon)):
        g0, g1 = d.contact.geom[i]
        g = g1 if g0 == mon.floor_gid and mon.is_robot[g1] else g0 if g1 == mon.floor_gid and mon.is_robot[g0] else None
        if g is not None:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, int(g), v6, 0)
            best = max(best, float(np.hypot(v6[3], v6[4])))
    assert best > 0.01
    assert mon.robot_floor_drag_mm(d) == pytest.approx(1000 * best * m.opt.timestep)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    assert mon.robot_floor_drag_mm(d) == pytest.approx(0.0, abs=1e-9)  # pressing without sliding is not drag


def test_judge_sums_the_drag_over_the_step(env) -> None:
    m, d = _sliding_on_the_floor(env)
    sc = env._step_contacts
    one = env.mon.robot_floor_drag_mm(d)
    before = sc.facts.robot_floor_drag_mm
    sc.observe_substep(d)
    sc.observe_substep(d)
    assert sc.facts.robot_floor_drag_mm == pytest.approx(before + 2 * one)
    assert StepFacts().robot_floor_drag_mm == 0.0


def test_no_drag_without_floor_contact(env) -> None:
    env.reset(seed=100)
    assert env.mon.robot_floor_drag_mm(env.data) == 0.0
    _, r, *_, info = env.step(np.zeros(4))
    terms = info["reward_terms"]
    assert terms["floor"] == 0.0 and r == pytest.approx(sum(terms.values()))


def test_first_success_latch_survives_resets(env, monkeypatch) -> None:
    import pure_rl.env as E
    seen = []
    real = E.pbt6_reward
    monkeypatch.setattr(E, "pbt6_reward", lambda *a, **k: (seen.append(k["succeeded_before"]), real(*a, **k))[1])
    env._succeeded_once = False
    env.reset(seed=100)
    env.step(np.zeros(4))
    assert seen[-1] is False
    env._succeeded_once = True  # as after a successful episode
    env.reset(seed=101)
    assert env._succeeded_once is True  # reset keeps it
    env.step(np.zeros(4))
    assert seen[-1] is True
    assert "_succeeded_once" not in E._EPISODE_ATTRS
    env._succeeded_once = False
