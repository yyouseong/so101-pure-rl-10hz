"""hs1 (hand-set shaping, the constraint-exception reward): constants, stage gates, compliance bonus."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pure_rl.action import EEF_HIGH, EEF_LOW, READY_QPOS
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv, load_config
from pure_rl.judge import PickPlaceJudge
from pure_rl.kinematics import CUBE_HALF, SPAWN_X, SPAWN_Y, SURFACE_Z, TARGET_HALF, TARGET_XY
from pure_rl.reward import PickPlacePotential
from pure_rl import reward_hs1 as H

BOARD = SURFACE_Z
DOWN = np.array([0.0, 0.0, -1.0])
X_AXIS = np.array([1.0, 0.0, 0.0])


def _state(**kw) -> H.HS1State:
    """A stage-0 state aligned over a cube at the spawn centre, jaws 47 mm apart at the hover height."""
    cube = np.array([0.30, 0.0, BOARD + CUBE_HALF])
    mid = np.array([0.30, 0.0, BOARD + H.HOVER_H_M])
    base = dict(
        board_top=BOARD, tcp=mid - [0.0235, 0, 0], fingertip=mid + [0.0235, 0, 0],
        finger_axis=DOWN, closing_axis=X_AXIS, cube=cube, cube_rot=np.eye(3), cube_speed=0.0, cube_xy_speed=0.0,
        cube_bottom=0.0, grip=0.35, jaw_gap=0.047, between_jaws=False, both_jaws=False,
        enclosed_fraction=0.0, robot_cube=False, n_visible=0, monitor_clear_mm=100.0,
        action=np.zeros(6), prev_action=np.zeros(6),
    )
    base.update(kw)
    return H.HS1State(**base)


def _potential(h_peak: float = 0.0) -> H.HandSetPotential:
    pot = H.HandSetPotential(BOARD, 1.745, -0.175)
    pot.h_peak = h_peak
    return pot


def _observe(state: H.HS1State, *, lifted=False, resting_inside=False, hold=0.0, pot=None):
    judge = PickPlaceJudge()
    judge.lifted, judge.resting_inside = lifted, resting_inside
    judge.hold_substeps = int(round(hold * judge_hold_total()))
    return (pot or _potential()).observe(judge, state)


def judge_hold_total() -> int:
    from pure_rl.timing import HOLD_STEPS_REQUIRED
    from pure_rl.action import FRAME_SKIP
    return HOLD_STEPS_REQUIRED * FRAME_SKIP


def _shift(state, dz=0.0, dx=0.0):
    d = np.array([dx, 0.0, dz])
    return dataclasses.replace(state, tcp=state.tcp + d, fingertip=state.fingertip + d)


def test_constants_are_consistent_with_the_scene() -> None:
    assert CUBE_HALF < H.HOVER_H_M
    assert H.RELEASE_H_M < H.DROP_H_M < H.CARRY_ENTRY_M <= H.LIFT_H_M
    assert H.CARRY_BAND_M[0] <= H.CARRY_ENTRY_M and H.CARRY_BAND_M[0] < H.LIFT_H_M < H.CARRY_BAND_M[1]
    assert 2 * CUBE_HALF < H.GAP_ENTRY_M[0] <= H.GAP_BAND_M[0] < H.GAP_BAND_M[1] <= H.GAP_ENTRY_M[1]
    # Placing within the tolerance keeps the whole cube inside the PDF target square.
    assert H.PLACE_XY_TOL_M <= TARGET_HALF - CUBE_HALF
    box = H.TCP_BOX_M
    for x, y in [(SPAWN_X[0], SPAWN_Y[0]), (SPAWN_X[1], SPAWN_Y[1]), tuple(TARGET_XY)]:
        assert box[0, 0] <= x <= box[0, 1] and box[1, 0] <= y <= box[1, 1]
    assert box[0, 0] >= EEF_LOW[0] and box[0, 1] <= EEF_HIGH[0]
    assert box[2, 1] >= H.RETREAT_H_M and box[2, 1] >= H.CARRY_BAND_M[1] + CUBE_HALF
    env = PureRLPickPlace20HzEnv()
    try:
        env.reset(seed=100)
        assert np.allclose(env.get_q_meas(), READY_QPOS, atol=1e-6)
        ready_h = env._gripperframe()[2] - env._step_contacts.board_top
        assert ready_h <= box[2, 1]  # The ready pose earns the full box bonus.
    finally:
        env.close()


def test_every_stage_scores_in_its_own_band_and_rewards_stay_non_negative() -> None:
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        s = _state(
            tcp=np.array([rng.uniform(0.15, 0.45), rng.uniform(-0.15, 0.15), BOARD + rng.uniform(0, 0.2)]),
            cube_speed=rng.uniform(0, 0.3), monitor_clear_mm=rng.uniform(0, 100),
            action=rng.uniform(-1, 1, 6), prev_action=rng.uniform(-1, 1, 6),
            cube_bottom=rng.choice([0.0, rng.uniform(0, 0.1)]), enclosed_fraction=rng.choice([0.0, 0.5, 1.0]),
            between_jaws=bool(rng.integers(2)), both_jaws=bool(rng.integers(2)),
            cube=np.array([rng.choice([0.30, TARGET_XY[0]]), 0.0, BOARD + CUBE_HALF]),
        )
        p = _observe(s, lifted=bool(rng.integers(2)), resting_inside=bool(rng.integers(2)),
                     pot=_potential(h_peak=rng.choice([0.0, H.LIFT_H_M])))
        seen.add(p.stage)
        assert p.stage / H.N_STAGES_HS1 <= p.value < (p.stage + 1) / H.N_STAGES_HS1
        assert all(0.0 <= v <= 1.0 for v in p.terms.values())
    assert seen >= {0, 2, 3, 4, 5, 6}


def test_descent_needs_every_alignment_gate() -> None:
    aligned = _state()
    assert _observe(aligned).stage == 1
    tol = H.XY_ALIGN_TOL_M
    assert _observe(_shift(aligned, dx=0.9 * tol)).stage == 1 and _observe(_shift(aligned, dx=1.1 * tol)).stage == 0
    tilt = lambda deg: np.array([np.sin(np.radians(deg)), 0.0, -np.cos(np.radians(deg))])
    assert _observe(dataclasses.replace(aligned, finger_axis=tilt(H.TILT_MAX_DEG - 1))).stage == 1
    assert _observe(dataclasses.replace(aligned, finger_axis=tilt(H.TILT_MAX_DEG + 1))).stage == 0
    yaw = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
    assert _observe(dataclasses.replace(aligned, closing_axis=yaw(H.YAW_TOL_DEG - 1))).stage == 1
    assert _observe(dataclasses.replace(aligned, closing_axis=yaw(H.YAW_TOL_DEG + 1))).stage == 0
    for gap, stage in [(0.006, 0), (H.GAP_ENTRY_M[0] + 1e-3, 1), (H.GAP_ENTRY_M[1] - 1e-3, 1), (0.136, 0)]:
        assert _observe(dataclasses.replace(aligned, jaw_gap=gap)).stage == stage
    # Descending raises the score; the cube centre height is the full descent.
    hover = _observe(aligned).value
    lower = _observe(_shift(aligned, dz=-(H.HOVER_H_M - CUBE_HALF) / 2)).value
    bottom = _observe(_shift(aligned, dz=-(H.HOVER_H_M - CUBE_HALF))).value
    assert hover < lower < bottom


def test_descent_gate_has_hysteresis_and_a_fine_xy_slope() -> None:
    aligned = _state()
    pot = _potential()
    assert _observe(aligned, pot=pot).stage == 1 and pot.descending and pot.references()[0] == 1.0
    # Inside the hold tolerance the descent continues; beyond it the latch drops.
    drift = _shift(aligned, dx=0.5 * (H.XY_ALIGN_TOL_M + H.XY_HOLD_TOL_M))
    assert _observe(drift, pot=pot).stage == 1
    tilt = lambda deg: np.array([np.sin(np.radians(deg)), 0.0, -np.cos(np.radians(deg))])
    assert _observe(dataclasses.replace(aligned, finger_axis=tilt(H.TILT_MAX_DEG + 2)), pot=pot).stage == 1
    assert _observe(_shift(aligned, dx=1.1 * H.XY_HOLD_TOL_M), pot=pot).stage == 0 and not pot.descending
    assert pot.references()[0] == 0.0
    # Without the latch the same drift does not start the descent.
    assert _observe(drift, pot=pot).stage == 0
    # Stage 0 still pays for closing the last millimetres before the gate.
    t12 = _observe(_shift(aligned, dx=0.012)).terms["centre_xy"]
    t20 = _observe(_shift(aligned, dx=0.020)).terms["centre_xy"]
    assert t20 < t12 < 1.0 and t12 - t20 > 0.1
    # A grasp or a lift clears the latch.
    pot = _potential()
    _observe(aligned, pot=pot)
    _observe(dataclasses.replace(aligned, enclosed_fraction=1.0), pot=pot)
    assert not pot.descending


def test_stage0_shapes_toward_the_hover_pose_and_a_fitting_gap() -> None:
    far = _shift(_state(), dx=-0.12, dz=0.06)
    near = _shift(_state(), dx=-0.03, dz=0.01)
    assert _observe(far).stage == _observe(near).stage == 0
    assert _observe(far).value < _observe(near).value
    wide = dataclasses.replace(near, jaw_gap=0.136)
    closed = dataclasses.replace(near, jaw_gap=0.006)
    assert _observe(wide).terms["gap"] < 1.0 and _observe(closed).terms["gap"] < 1.0
    assert _observe(near).terms["gap"] == 1.0
    assert _observe(dataclasses.replace(near, finger_axis=np.array([0.84, 0, -0.54]))).terms["tilt"] < 1.0


def test_compliance_bonus_falls_off_its_limits() -> None:
    s = _shift(_state(), dx=-0.03)  # stage 0
    ref = _observe(s).terms
    assert ref["c_box"] == ref["c_floor"] == ref["c_monitor"] == ref["c_still"] == ref["c_smooth"] == 1.0
    out = _observe(dataclasses.replace(s, tcp=np.array([0.45, 0.0, BOARD + 0.05]))).terms["c_box"]
    low = _observe(dataclasses.replace(s, fingertip=np.array([0.31, 0.0, BOARD + 0.0005]))).terms["c_floor"]
    mon = _observe(dataclasses.replace(s, monitor_clear_mm=10.0)).terms["c_monitor"]
    push = _observe(dataclasses.replace(s, cube_speed=0.2)).terms["c_still"]
    jerk = _observe(dataclasses.replace(s, action=np.ones(6), prev_action=-np.ones(6))).terms["c_smooth"]
    assert max(out, low, mon, push, jerk) < 1.0
    # Compliance can never beat progress into the next stage.
    worst = _observe(dataclasses.replace(s, tcp=np.array([0.6, 0.3, BOARD + 0.5]), cube_speed=1.0,
                                         monitor_clear_mm=0.0, action=np.ones(6), prev_action=-np.ones(6)))
    assert worst.stage == 0 and worst.value < _observe(_state()).value  # stage 1 at zero descent


def test_lift_first_then_carry_at_height_then_lower() -> None:
    held = dict(between_jaws=True, both_jaws=True, enclosed_fraction=1.0)
    target_cube = lambda h: np.array([TARGET_XY[0], TARGET_XY[1], BOARD + CUBE_HALF + h])
    pot = _potential()
    # Grasped on the board: lift stage; lifting raises it; moving sideways while lifting costs.
    resting = _observe(_state(**held, cube_bottom=0.0), pot=pot)
    half = _observe(_state(**held, cube_bottom=H.LIFT_H_M / 2), lifted=True, pot=pot)
    assert resting.stage == half.stage == 3 and resting.value < half.value
    sideways = _observe(_state(**held, cube_bottom=H.LIFT_H_M / 2, cube_xy_speed=0.05), lifted=True, pot=_potential())
    assert sideways.stage == 3 and sideways.value < half.value
    # Below CARRY_ENTRY even over the target: still the lift stage (no low-drag shortcut).
    assert pot.h_peak == pytest.approx(H.LIFT_H_M / 2)
    assert _observe(_state(**held, cube=target_cube(0.02), cube_bottom=0.02), lifted=True, pot=pot).stage == 3
    # Reaching the carry height latches h_peak and opens the carry stage, reported in the d_lift slot.
    carry = _observe(_state(**held, cube_bottom=H.LIFT_H_M), lifted=True, pot=pot)
    assert carry.stage == 4 and pot.h_peak == pytest.approx(H.LIFT_H_M) and pot.references()[1] == pot.h_peak
    # Carry = height_ok x to_target: the same distance pays less as the cube sinks out of the band.
    at = lambda h: _observe(_state(**held, cube=np.array([TARGET_XY[0] - 0.05, 0.0, BOARD + CUBE_HALF + h]),
                                   cube_bottom=h), lifted=True, pot=pot)
    high, mid, low = at(H.LIFT_H_M), at(0.025), at(0.010)
    assert high.stage == mid.stage == low.stage == 4
    assert high.terms["carry"] == pytest.approx(H.soft(0.05, H.CARRY_SCALE_M))
    assert high.terms["carry"] > mid.terms["carry"] > low.terms["carry"]
    assert mid.terms["carry"] == pytest.approx(high.terms["carry"] * H.soft(0.01, H.HEIGHT_SCALE_M))
    # Closer to the target at the carry height pays more.
    near = _observe(_state(**held, cube=np.array([TARGET_XY[0] - 0.02, 0.0, BOARD + 0.06]), cube_bottom=H.LIFT_H_M),
                    lifted=True, pot=pot)
    assert near.value > high.value
    # Over the target after a high carry: lowering stage, lower pays more.
    over = _observe(_state(**held, cube=target_cube(0.03), cube_bottom=0.03), lifted=True, pot=pot)
    lower = _observe(_state(**held, cube=target_cube(0.01), cube_bottom=0.01), lifted=True, pot=pot)
    assert over.stage == lower.stage == 5 and lower.value > over.value
    # Opening high up loses the hold bonus, near the board it does not.
    opening = np.r_[np.zeros(5), 1.0]
    assert _observe(_state(**held, cube_bottom=0.03, action=opening, prev_action=opening), lifted=True,
                    pot=_potential(H.LIFT_H_M)).terms["c_hold"] == 0.0
    assert _observe(_state(**held, cube=target_cube(0.002), cube_bottom=0.002, action=opening, prev_action=opening),
                    lifted=True, pot=_potential(H.LIFT_H_M)).terms["c_hold"] == 1.0
    # Placed: release stage. Losing the lift (drop / outside) resets the peak.
    assert _observe(_state(cube=target_cube(0.0), cube_bottom=0.0), lifted=True, resting_inside=True, pot=pot).stage == 6
    _observe(_state(cube_bottom=0.0), lifted=False, pot=pot)
    assert pot.h_peak == 0.0
    # A grasp needs GRASP_FRAC of the physics samples; fewer is still closing (stage 2).
    assert _observe(_state(between_jaws=True, both_jaws=True, enclosed_fraction=0.5)).stage == 2


def test_hs1_teachers_carry_their_own_environment_version(hs1_config) -> None:
    from pure_rl.observation import HS1_TEACHER_ENV_VERSION, TEACHER_ENV_VERSION, expected_version_for_obs_mode
    assert expected_version_for_obs_mode("privileged", "hs1") == HS1_TEACHER_ENV_VERSION != TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("privileged", "v21-fit-align") == TEACHER_ENV_VERSION
    assert expected_version_for_obs_mode("actor", "hs1") == expected_version_for_obs_mode("actor")
    hs1 = PureRLPickPlace20HzEnv(config_path=hs1_config, obs_mode="privileged")
    base = PureRLPickPlace20HzEnv(obs_mode="privileged")
    try:
        assert hs1.environment_version == HS1_TEACHER_ENV_VERSION and base.environment_version == TEACHER_ENV_VERSION
    finally:
        hs1.close(); base.close()


def test_grasp_stages_drive_the_archive_check() -> None:
    assert PickPlacePotential.grasp_stages == (2,)
    assert H.HandSetPotential.grasp_stages == (3, 4, 5)


@pytest.fixture(scope="module")
def hs1_config():
    """The hs1 config shipped for training differs from config.yaml only in reward_version."""
    from pure_rl import PACKAGE_DIR
    path = PACKAGE_DIR / "config_hs1.yaml"
    hs1, base = load_config(path), load_config()
    assert hs1["reward_version"] == "hs1" and base["reward_version"] != "hs1"
    assert {k: v for k, v in hs1.items() if k != "reward_version"} == {k: v for k, v in base.items() if k != "reward_version"}
    return path


def test_hs1_env_rollout_is_finite_and_banded(hs1_config) -> None:
    env = PureRLPickPlace20HzEnv(config_path=hs1_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        assert env.reward_version == "hs1"
        rng = np.random.default_rng(1)
        obs, _ = env.reset(seed=101)
        for _ in range(80):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
            assert np.isfinite(reward) and reward >= 0.0 and np.all(np.isfinite(obs))
            s = info["stage_idx"]
            assert s / H.N_STAGES_HS1 <= info["phi"] < (s + 1) / H.N_STAGES_HS1
            if terminated or truncated:
                break
    finally:
        env.close()


def test_scripted_success_replayed_under_hs1_climbs_to_the_release_stage(hs1_config) -> None:
    """Replays the scripted success of test_20hz_reward (same seed, same actions: the reward does not
    change the physics) under hs1."""
    from tests.test_20hz_reward import SCRIPTED_SEED, _scripted_episode

    actions: list[np.ndarray] = []
    original = _scripted_episode("success", actions)
    assert original[-1][1]["is_success"]
    env = PureRLPickPlace20HzEnv(config_path=hs1_config, dr_config=DRConfig.clean(), obs_mode="privileged")
    try:
        env.reset(seed=SCRIPTED_SEED)
        stages, info = [], {}
        for a in actions:
            _, reward, terminated, truncated, info = env.step(a)
            assert reward >= 0.0
            stages.append(info["stage_idx"])
            if terminated or truncated:
                break
        assert info["is_success"]
        # The script lifts the cube to 36 mm, below CARRY_ENTRY_M, so it carries in the lift stage and
        # skips stages 4-5 (covered by test_lift_carry_lower_release); hs1 asks for the 50 mm lift.
        assert {2, 3, 6} <= set(stages) and not {4, 5} & set(stages)
        first = {k: stages.index(k) for k in (2, 3, 6)}
        assert first[2] < first[3] < first[6]
    finally:
        env.close()
