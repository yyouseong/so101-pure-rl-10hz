"""pbt5: pbt3 with the folded rest ready pose, no collision query, a floor cost from stage 1 and no early stop."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt5 as P5
from pure_rl.action import FRAME_SKIP
from pure_rl.env import PureRLPickPlace20HzEnv, load_config


def test_config_is_pbt3_plus_the_pbt5_settings() -> None:
    pbt5, pbt3 = load_config(PACKAGE_DIR / "config_pbt5.yaml"), load_config(PACKAGE_DIR / "config_pbt3.yaml")
    assert pbt5.pop("reward_version") == "pbt5" and pbt3.pop("reward_version") == "pbt3"
    assert pbt5["task"].pop("ready_qpos") == [0.0, -1.72, 1.66, 0.90, 0.0, 0.40]
    assert pbt5["task"].pop("collision_rejection") is False
    assert pbt5["training"].pop("early_stop") is False
    assert pbt5["training"].pop("total_timesteps") == 4_000_000 and pbt3["training"].pop("total_timesteps") == 3_000_000
    assert pbt5 == pbt3


def test_floor_cost_only_from_stage_1() -> None:
    kw = dict(success=False, clean=True, failed=False, floor_stuck=False)
    _, t0 = P5.pbt5_reward(0.1, 0.1, 0.998, floor_fraction=1.0, stage=0, **kw)
    assert t0["floor"] == 0.0  # no cost before the grasp (hs8 / hs12 froze in stage 0)
    for stage in (1, 2, 3, 4):
        _, t = P5.pbt5_reward(0.3, 0.3, 0.998, floor_fraction=7 / FRAME_SKIP, stage=stage, **kw)
        assert t["floor"] == pytest.approx(-P5.FLOOR_COST * 7 / FRAME_SKIP)
    r, t = P5.pbt5_reward(0.3, 0.3, 0.998, floor_fraction=0.0, stage=2, **kw)
    assert t["floor"] == 0.0 and r == pytest.approx(sum(v for k, v in t.items() if k != "floor"))


@pytest.fixture(scope="module")
def env():
    e = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt5.yaml", eval_mode=True, obs_mode="privileged")
    yield e
    e.close()


def test_reset_starts_at_the_rest_pose_clear_of_the_floor(env) -> None:
    env.reset(seed=100)
    q = env.data.qpos[env.action_interface.qadr]
    assert np.allclose(q, [0.0, -1.72, 1.66, 0.90, 0.0, 0.40], atol=1e-6)
    assert not env.mon.contacts(env.data)["robot_floor"]


def test_no_collision_query(env) -> None:
    ai = env.action_interface
    assert ai.collision_rejection is False
    env.reset(seed=100)
    q_floor = env.data.qpos[ai.qadr].copy()
    q_floor[3] = 1.3  # fingers into the board
    assert ai.touches_environment(env.data.qpos, q_floor)  # the geometry query itself still works
    assert not ai.path_touches_environment(env.data.qpos, env.data.qpos[ai.qadr], q_floor)  # but is not used


def test_env_reward_has_the_floor_term(env) -> None:
    env.reset(seed=100)
    _, r, *_, info = env.step(np.zeros(4))
    terms = info["reward_terms"]
    assert "floor" in terms and r == pytest.approx(sum(terms.values()))
