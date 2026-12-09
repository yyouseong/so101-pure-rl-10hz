"""pbt9: pbt8 with stage-0 drag 0.3 per mm after the first success, cube-out bootstrap and cube-out x 0.44."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_pbt9 as P9
from pure_rl.env import PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import cube_xy_in_workspace
from pure_rl.reward_pbt3 import pbt3_reward
from pure_rl.reward_pbt8 import HeightCreditPotential


def test_config_is_pbt8_plus_task_keys() -> None:
    a, b = load_config(PACKAGE_DIR / "config_pbt9.yaml"), load_config(PACKAGE_DIR / "config_pbt8.yaml")
    assert a.pop("reward_version") == "pbt9" and b.pop("reward_version") == "pbt8"
    assert a["task"].pop("cube_out_bootstraps") is True and a["task"].pop("cube_out_x_max") == 0.44
    assert a == b


@pytest.mark.parametrize("stage,before,rate", [(0, False, 0.0), (0, True, 0.3), (1, False, 1.0), (2, True, 1.0)])
def test_drag_rates(stage, before, rate) -> None:
    kw = dict(success=False, clean=True, failed=False, floor_stuck=False)
    r, t = P9.pbt9_reward(0.3, 0.4, 0.998, drag_mm=2.0, stage=stage, succeeded_before=before, **kw)
    r3, _ = pbt3_reward(0.3, 0.4, 0.998, **kw)
    assert t["floor"] == pytest.approx(-2.0 * rate) and r == pytest.approx(r3 - 2.0 * rate)


def test_cube_out_x_limit() -> None:
    assert not cube_xy_in_workspace(np.array([0.42, 0.0]))
    assert cube_xy_in_workspace(np.array([0.42, 0.0]), 0.44)
    assert not cube_xy_in_workspace(np.array([0.45, 0.0]), 0.44)


def test_env_pbt9() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt9.yaml", eval_mode=False, obs_mode="privileged")
    env.reset(seed=1000)
    assert isinstance(env._potential, HeightCreditPotential)
    assert env._step_contacts.cube_x_max == 0.44 and env._cube_out_bootstraps
    for _ in range(5):
        _, r, _, _, info = env.step(env.action_space.sample())
        assert np.isfinite(r) and "floor" in info["reward_terms"] and "episode_terms" in info
    env.close()


def test_pbt8_keeps_week11_limit() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt8.yaml", eval_mode=False, obs_mode="privileged")
    assert env._step_contacts.cube_x_max is None and not env._cube_out_bootstraps
    env.close()
