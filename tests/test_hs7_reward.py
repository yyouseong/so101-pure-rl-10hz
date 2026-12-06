"""hs7 (best progress): hs6 stages, paid only for gains over the episode-best level."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl import PACKAGE_DIR
from pure_rl import reward_hs1 as H
from pure_rl import reward_hs6 as H6
from pure_rl import reward_hs7 as H7
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.observation import ACTOR_OBS_SIZE
from tests.test_hs1_reward import _state
from tests.test_hs3_reward import BOARD, CUBE, _floor_stall, _observe
from tests.test_hs5_reward import _contact

GRASP_GRIP_SLOT = ACTOR_OBS_SIZE + 23  # privileged extra: ... d0, d_lift, grip at grasp (hs7: episode best)


def _pot() -> H7.BestProgressPotential:
    return H7.BestProgressPotential(BOARD, 1.745, -0.175)


def _grip(a: float) -> np.ndarray:
    return np.r_[np.zeros(5), a]


@pytest.fixture(scope="module")
def hs7_config():
    path = PACKAGE_DIR / "config_hs7.yaml"
    hs7, hs6 = load_config(path), load_config(PACKAGE_DIR / "config_hs6.yaml")
    assert hs7["reward_version"] == "hs7"
    assert {k: v for k, v in hs7.items() if k != "reward_version"} == {k: v for k, v in hs6.items() if k != "reward_version"}
    return path


def test_gain_pays_only_new_bests() -> None:
    pot = _pot()
    assert pot.gain(0.30) == 0.0 and pot.best == 0.30            # first step sets the best without pay
    assert pot.gain(0.30) == 0.0                                  # parking
    assert pot.gain(0.35) == pytest.approx(0.05)
    assert pot.gain(0.10) == 0.0 and pot.best == 0.35            # falling back costs nothing
    assert pot.gain(0.33) == 0.0                                  # climbing back below the best pays nothing
    assert pot.gain(0.40) == pytest.approx(0.05)
    r, terms = H7.best_progress_reward(0.05, success=False, failed=False)
    assert r == pytest.approx(H7.BEST_GAIN_SCALE * 0.05) and terms["success"] == terms["failure"] == 0.0
    assert H7.best_progress_reward(0.0, success=True, failed=False)[0] == 100.0
    assert H7.best_progress_reward(0.0, success=True, failed=False, floor_touched=True)[0] == 0.0
    assert H7.best_progress_reward(0.0, success=False, failed=True)[0] == -100.0


def test_level_counts_progress_only() -> None:
    smooth, jerky = _state(), _state(action=np.ones(6), prev_action=-np.ones(6))
    a, b = _observe(_pot(), smooth), _observe(_pot(), jerky)
    assert a.stage == b.stage and a.terms["c_smooth"] > b.terms["c_smooth"]
    assert a.value == b.value  # compliance is logged, not scored
    hs6 = _observe(H6.GripForcePotential(BOARD, 1.745, -0.175), jerky)
    assert {k: v for k, v in b.terms.items()} == hs6.terms and b.stage == hs6.stage


def test_stage_terms_are_hs6s() -> None:
    for s, lifted in ((_floor_stall(jaw_gap=0.050, pair_distance=0.012, action=_grip(-0.3)), False),
                      (_contact(action=_grip(-0.5)), False),
                      (_contact(action=_grip(-0.5), cube_bottom=0.02, cube=CUBE + [0, 0, 0.02]), True)):
        p, q = _observe(_pot(), s, lifted=lifted), _observe(H6.GripForcePotential(BOARD, 1.745, -0.175), s, lifted=lifted)
        assert p.stage == q.stage and p.terms == q.terms


def test_closing_and_contact_beat_parking() -> None:
    """Measured stage-2 parking gap 41-44 mm: closing raises the level, contact (stage 3) more."""
    levels = [_observe(_pot(), _floor_stall(jaw_gap=g, pair_distance=e)).value
              for g, e in ((0.044, 0.0136), (0.037, 0.0068), (0.030, 0.0007))]
    assert all(b > a for a, b in zip(levels, levels[1:]))
    contact = _observe(_pot(), _contact(action=_grip(-0.5))).value
    assert contact - levels[-1] > 0.5 / H.N_STAGES_HS1


def test_hs7_stages_stay_banded_and_non_negative() -> None:
    rng = np.random.default_rng(12)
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


def test_hs7_env_pays_gains_observes_the_best_and_restores_it(hs7_config) -> None:
    from pure_rl.observation import HS6_TEACHER_ENV_VERSION, HS7_TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs7") == HS7_TEACHER_ENV_VERSION != HS6_TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("actor", "hs7") == expected_version_for_obs_mode("actor")
    env = PureRLPickPlace20HzEnv(config_path=hs7_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.environment_version == HS7_TEACHER_ENV_VERSION
        assert np.allclose(env.model.actuator_forcerange[env.model.actuator("gripper").id], [-0.5, 0.5])
        env.reset(seed=101)
        assert isinstance(env._potential, H7.BestProgressPotential)
        # Holding still at the ready pose: only the servo settling moves the level, so the pay is a small
        # fraction of the hs6 stream (the level itself on every step).
        steps = [env.step(np.zeros(6, dtype=np.float32)) for _ in range(30)]
        paid, stream = sum(x[1] for x in steps), sum(x[4]["phi"] for x in steps)
        assert all(x[1] >= 0.0 for x in steps) and paid < 0.2 * stream
        rng = np.random.default_rng(13)
        best, snap = env._potential.best, None
        for k in range(60):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and np.all(np.isfinite(obs))
            if info["failure_reason"] not in ("collision", "out_of_workspace"):
                assert reward == pytest.approx(H7.BEST_GAIN_SCALE * max(0.0, info["phi"] - best), abs=1e-9)
            best = max(best, info["phi"])
            assert env._potential.best == pytest.approx(best)
            assert obs[GRASP_GRIP_SLOT] == pytest.approx(2.0 * best - 1.0, abs=1e-5)
            st = info["stage_idx"]
            assert st / H.N_STAGES_HS1 <= info["phi"] < (st + 1) / H.N_STAGES_HS1
            if k == 20:
                snap, saved_best = env._snapshot(obs), env._potential.best
            if terminated or truncated:
                break
        assert snap is not None
        env._potential.best = 0.99
        env._restore(1, snap)
        assert env._potential.best == saved_best  # a Go-Explore restart keeps the best of the saved state
    finally:
        env.close()
