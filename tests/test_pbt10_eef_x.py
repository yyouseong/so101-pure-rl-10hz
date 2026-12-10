"""pbt10: pbt9 with the gripperframe x bound 0.45 (action box and its normalisation)."""

from __future__ import annotations

import numpy as np

from pure_rl import PACKAGE_DIR
from pure_rl.action import EEF_HIGH
from pure_rl.env import PureRLPickPlace20HzEnv, load_config


def test_config_is_pbt9_plus_eef_x_max() -> None:
    a, b = load_config(PACKAGE_DIR / "config_pbt10.yaml"), load_config(PACKAGE_DIR / "config_pbt9.yaml")
    assert a.pop("reward_version") == "pbt10" and b.pop("reward_version") == "pbt9"
    assert a["task"].pop("eef_x_max") == 0.45
    assert a == b


def test_bounds() -> None:
    env10 = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt10.yaml", eval_mode=False, obs_mode="privileged")
    env9 = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt9.yaml", eval_mode=False, obs_mode="privileged")
    assert env10.action_interface.eef_high[0] == 0.45 and env10._obs_builder.eef_high[0] == 0.45
    assert env9.action_interface.eef_high[0] == EEF_HIGH[0] == 0.40 and env9._obs_builder.eef_high[0] == 0.40
    assert np.array_equal(env10.action_interface.eef_high[1:], EEF_HIGH[1:])
    env10.close(); env9.close()


def test_gripperframe_passes_040() -> None:
    env = PureRLPickPlace20HzEnv(config_path=PACKAGE_DIR / "config_pbt10.yaml", eval_mode=True, obs_mode="privileged")
    env.reset(seed=1000)
    for _ in range(80):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0, 0.3, 1.0], dtype=np.float32))
        assert np.isfinite(r)
        if term or trunc:
            break
    assert env.action_interface.eef_base(env.data)[0] > 0.41
    env.close()


def test_config_128_is_pbt10_with_small_network() -> None:
    a, b = load_config(PACKAGE_DIR / "config_pbt10_128.yaml"), load_config(PACKAGE_DIR / "config_pbt10.yaml")
    assert a["training"].pop("network_architecture") == [128, 128]
    assert b["training"].pop("network_architecture") == [256, 256]
    assert a == b
