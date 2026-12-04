"""hs1 without the action interface's collision rejection (branch reward-hs1-nocol)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from pure_rl.action import configured_collision_rejection
from pure_rl import PACKAGE_DIR
from pure_rl.env import PureRLPickPlace20HzEnv
from pure_rl.observation import (
    ACTOR_ENV_VERSION, HS1_TEACHER_ENV_VERSION, NO_COLLISION_REJECTION_SUFFIX, expected_version_for_obs_mode,
)

NOCOL = PACKAGE_DIR / "config_hs1_nocol.yaml"


def _load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_nocol_config_differs_from_hs1_only_in_collision_rejection() -> None:
    nocol, hs1 = _load(NOCOL), _load(PACKAGE_DIR / "config_hs1.yaml")
    assert configured_collision_rejection(nocol) is False and configured_collision_rejection(hs1) is True
    del nocol["task"]["collision_rejection"]
    assert nocol == hs1
    with pytest.raises(ValueError):
        configured_collision_rejection({"task": {"collision_rejection": "no"}})


def test_nocol_policies_carry_their_own_versions() -> None:
    assert expected_version_for_obs_mode("privileged", "hs1", False) == HS1_TEACHER_ENV_VERSION + NO_COLLISION_REJECTION_SUFFIX
    assert expected_version_for_obs_mode("actor", "hs1", False) == ACTOR_ENV_VERSION + NO_COLLISION_REJECTION_SUFFIX
    for mode in ("actor", "privileged"):
        env = PureRLPickPlace20HzEnv(config_path=NOCOL, obs_mode=mode)
        try:
            assert not env.collision_rejection and not env.action_interface.collision_rejection
            assert env.environment_version == expected_version_for_obs_mode(mode, "hs1", False)
        finally:
            env.close()


def test_a_move_into_the_environment_is_executed_without_collision_rejection(monkeypatch) -> None:
    results = {}
    for name, path in (("hs1", PACKAGE_DIR / "config_hs1.yaml"), ("nocol", NOCOL)):
        env = PureRLPickPlace20HzEnv(config_path=path)
        try:
            env.reset(seed=102)
            previous = env.q_target.copy()
            monkeypatch.setattr(env.action_interface, "touches_environment", lambda *args: True)
            _, _, _, _, info = env.step(np.ones(6))
            results[name] = (info["collision_rejected"], np.array_equal(env.q_target, previous))
        finally:
            env.close()
    assert results["hs1"] == (True, True)  # Default: the move is refused, the previous target kept.
    assert results["nocol"] == (False, False)  # nocol: the policy's move goes through.


def test_nocol_rollout_runs_and_rewards_stay_non_negative() -> None:
    env = PureRLPickPlace20HzEnv(config_path=NOCOL, obs_mode="privileged")
    rng = np.random.default_rng(0)
    try:
        env.reset(seed=103)
        for _ in range(200):
            _, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6))
            assert not info["collision_rejected"] and np.isfinite(reward)
            if terminated or truncated:
                if info["failure_reason"] in ("", "floor_contact"):
                    assert reward >= 0.0
                env.reset(seed=int(rng.integers(100, 130)))
    finally:
        env.close()
