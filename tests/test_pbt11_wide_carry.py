"""pbt11: pbt10 with the stage-2 carry range 300 mm and target entropy -3."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl.env import PureRLPickPlace20HzEnv, load_config
from pure_rl.reward_pbt8 import HeightCreditPotential
from pure_rl.reward_pbt11 import WideCarryPotential


def test_config_is_pbt10_plus_entropy() -> None:
    a, b = load_config(PACKAGE_DIR / "config_pbt11.yaml"), load_config(PACKAGE_DIR / "config_pbt10.yaml")
    assert a.pop("reward_version") == "pbt11" and b.pop("reward_version") == "pbt10"
    assert a["training"].pop("target_entropy") == -3.0
    assert a["training"].pop("network_architecture") == [128, 128] and b["training"].pop("network_architecture") == [256, 256]
    assert a == b


def _carry(pot, x):
    j = SimpleNamespace(clean=True, lifted=True, resting_inside=False, released=False, hold_fraction=0.0)
    cube = np.array([x, 0.0, 0.0125 + 0.05])
    s = SimpleNamespace(tcp=cube, fingertip=cube, cube=cube, cube_bottom=0.05, both_jaws=True, between_jaws=True,
                        jaw_gap=0.0283)
    return pot.observe(j, s)


def test_far_term_reaches_300mm() -> None:
    wide = WideCarryPotential(0.0, 1.0, -0.17)
    old = HeightCreditPotential(0.0, 1.0, -0.17)
    p = _carry(wide, 0.39 - 0.20)
    assert p.stage == 2 and p.terms["far"] == pytest.approx(1.0 - 0.20 / 0.30)
    assert _carry(old, 0.39 - 0.20).terms["far"] == 0.0
    assert _carry(WideCarryPotential(0.0, 1.0, -0.17), 0.39 - 0.10).level > p.level


def test_env_pbt11_model_entropy() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt11.yaml", eval_mode=False, obs_mode="privileged")
    env.reset(seed=1000)
    assert isinstance(env._potential, WideCarryPotential) and env.action_interface.eef_high[0] == 0.45
    env.close()
