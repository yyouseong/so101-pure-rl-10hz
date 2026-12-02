"""Tests for the acceptance gates, CPU deploy loading, loopback controller and visualization."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from stable_baselines3 import SAC

import pure_rl.evaluate as evaluate_mod
import pure_rl.real_controller as rc_mod
import pure_rl.visualize as visualize_mod
from pure_rl import gates as G
from pure_rl.env import DRConfig, PureRLPickPlace20HzEnv
from pure_rl.evaluate import evaluate_policy_on_seeds, load_policy_cpu
from pure_rl.observation import OBSERVATION_SIZE
from pure_rl.real_controller import (
    PureRLControllerConfig,
    PureRLLoopbackBackend,
    PureRLRealController,
    load_policy_for_deploy,
)
from pure_rl.action import DRIVER_MAX_VEL_RAD_S
from pure_rl.timing import DT
from pure_rl.visualization import EpisodeVideoWriter, SceneRenderer, hud_lines, submission_frame
from real_deploy.hybrid_vision import VisionDetection


@pytest.fixture()
def env():
    environment = PureRLPickPlace20HzEnv(eval_mode=True)
    yield environment
    environment.close()


def _tiny_sac(environment: PureRLPickPlace20HzEnv, path: Path, version: str | None) -> Path:
    model = SAC(
        "MlpPolicy",
        environment,
        learning_starts=10,
        batch_size=16,
        buffer_size=200,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        seed=0,
        verbose=0,
    )
    if version is not None:
        model.environment_version = version
    model.save(str(path))
    return path.with_suffix(".zip")


def test_threshold_counts_match_design() -> None:
    assert G._need(30, G.CLEAN_FRAC) == 29
    assert G._need(30, G.STD_FRAC) == 28
    assert G._need(30, G.HARD_FRAC) == 25
    assert G._need(30, G.LOOPBACK_FRAC) == 28
    assert G._need(30, G.RIGID_FRAC) == 27
    assert G._need(3, G.CLEAN_FRAC) == 3


def test_gate0_zero_and_random_pass(env: PureRLPickPlace20HzEnv) -> None:
    res = G.gate0_authenticity(env, [100, 101], evaluate_policy_on_seeds)
    assert res.passed is True, res.to_dict()


def test_gate1_portability_on_standard_sac(env: PureRLPickPlace20HzEnv, tmp_path: Path) -> None:
    zip_path = _tiny_sac(env, tmp_path / "p", env.environment_version)
    res = G.gate1_portability(zip_path, env)
    by_name = {c.name: c.passed for c in res.criteria}
    assert by_name["SAC.load(device='cpu', custom_objects=None)"] is True
    assert by_name["environment_version"] is True
    assert by_name["observation space"] is True
    assert by_name["3x repeated predict bit-identical"] is True
    assert by_name["CPU vs GPU max|Δa|"] in (True, None)


def test_version_check_is_strict(env: PureRLPickPlace20HzEnv, tmp_path: Path) -> None:
    missing = _tiny_sac(env, tmp_path / "missing", None)
    wrong = _tiny_sac(env, tmp_path / "wrong", "other_env_v0")
    for path in (missing, wrong):
        with pytest.raises(ValueError):
            load_policy_cpu(path, env)
        with pytest.raises(ValueError):
            load_policy_for_deploy(path, env.environment_version)


def test_gate5_judgement() -> None:
    def row(ok: bool, t: float = 8.0, col: bool = False) -> dict:
        return {"is_success": ok, "is_success_rule": ok, "elapsed_time_s": t, "collision": col}

    good = [row(True)] * 9 + [row(False, 30.0)]
    res = G.gate5_official({"successes": 9}, good)
    assert res.passed is True
    bad = [row(True)] * 8 + [row(False, 30.0, col=True), row(False, 30.0)]
    assert G.gate5_official({"successes": 8}, bad).passed is False
    few = [row(True)] * 7 + [row(False, 30.0)] * 3
    assert G.gate5_official({"successes": 7}, few).passed is False


def test_loopback_controller_short_episode() -> None:
    class ZeroPolicy:
        def predict(self, obs, deterministic=True):
            assert obs.shape == (66,) and obs.dtype == np.float32
            return np.zeros(6, dtype=np.float32), None

    backend = PureRLLoopbackBackend(latency_ms=50.0, vel_scale=0.7)
    ctrl = PureRLRealController(
        vision=backend.vision, policy_model=ZeroPolicy(), config=PureRLControllerConfig(max_time_s=1.0)
    )
    try:
        spawn = backend.reset(100)
        res = ctrl.run_episode(backend)
        assert res.init_contour_area_px > 0.0, "cube must be detected by the stretched top camera"
        assert 110.0 <= res.effective_min_area_px <= 200.0
        assert res.n_steps == round(1.0 / DT) and not res.success
        assert res.sim_metrics["spawn"][:2] == pytest.approx(spawn[:2])
        assert res.rms_da == 0.0
    finally:
        ctrl.close()
        backend.close()


def test_visualization_frames_and_video(env: PureRLPickPlace20HzEnv, tmp_path: Path) -> None:
    _, info = env.reset(seed=100)
    renderer = SceneRenderer(env)
    try:
        top = renderer.top_view_bgr(["hello"])
        front = renderer.front_view_bgr()
        frame = submission_frame(renderer, hud_lines(trial=1, seed=100, info=info))
        assert top.shape == front.shape == (480, 640, 3)
        assert frame.shape == (480, 1280, 3)
        writer = EpisodeVideoWriter(tmp_path / "v.mp4")
        for _ in range(3):
            writer.write(frame)
        writer.close()
        cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
        cap.release()
    finally:
        renderer.close()


# =============================================================================
# Gate 2 / 3 / 4 judgement logic (fake evaluators: no physics, DEV seeds only)
# =============================================================================
DEV30 = list(range(100, 130))


def _summary(mode: str, k: int, n: int = 30, **overrides: Any) -> dict[str, Any]:
    s = {
        "mode": mode,
        "episodes": n,
        "successes": k,
        "success_rate": k / n,
        "collision_rate": 0.0,
        "monitor_hit_rate": 0.0,
        "mean_margin_mm": 8.0,
    }
    s.update(overrides)
    return s


def _dev_only_evaluate(results: dict[str, tuple[dict, list]], calls: list):
    """Fake ``evaluate_policy_on_seeds`` that refuses any sealed seed (0..9)."""

    def _evaluate(*, model, environment, seeds, mode_name, dr_config, **kwargs):
        seeds = [int(s) for s in seeds]
        assert min(seeds) >= 100, "Seed 0..9 must never be evaluated outside Gate 5"
        calls.append((mode_name, seeds, kwargs))
        return results[mode_name]

    return _evaluate


def _crit(g: G.GateResult, name: str) -> G.Criterion:
    return next(c for c in g.criteria if c.name == name)


def _run_gate2(counts=(29, 28, 25), **mode_overrides: dict) -> G.GateResult:
    results = {
        mode: (_summary(mode, k, **mode_overrides.get(mode, {})), [])
        for mode, k in zip(("clean", "std_stress", "hard_stress"), counts)
    }
    g, summaries, _ = G.gate2_performance(object(), None, DEV30, _dev_only_evaluate(results, []))
    assert set(summaries) == {"clean", "std_stress", "hard_stress"}
    return g


def test_gate2_passes_exactly_at_count_thresholds() -> None:
    assert _run_gate2().passed is True
    # Hard-Stress collisions are reported in the summary but are not a Gate 2 criterion.
    assert _run_gate2(hard_stress={"collision_rate": 0.1}).passed is True


@pytest.mark.parametrize(
    "counts, overrides, failing",
    [
        ((28, 28, 25), {}, "clean success"),
        ((29, 27, 25), {}, "std_stress success"),
        ((29, 28, 24), {}, "hard_stress success"),
        ((29, 28, 25), {"clean": {"mean_margin_mm": 5.99}}, "clean mean margin"),
        ((29, 28, 25), {"std_stress": {"collision_rate": 1 / 30}}, "std_stress collision"),
        ((29, 28, 25), {"hard_stress": {"monitor_hit_rate": 1 / 30}}, "hard_stress monitor hit"),
    ],
)
def test_gate2_fails_below_threshold(counts, overrides, failing) -> None:
    g = _run_gate2(counts, **overrides)
    assert g.passed is False
    assert [c.name for c in g.criteria if c.passed is False] == [failing]


def _run_gate3(k: int, far: int, injected: int = 9, collisions: int = 0):
    rows = [
        {
            "seed": seed,
            "is_success": i < k,
            "spawn_x": 0.32 if i < far else 0.28,
            "empty_grip_injected": i < injected,
            "collision": i < collisions,
        }
        for i, seed in enumerate(G.GATE3_SEEDS)
    ]
    calls: list = []
    g, _, _ = G.gate3_recovery(object(), None, _dev_only_evaluate({"gate3_recovery": ({"successes": k}, rows)}, calls))
    return g, calls


def test_gate3_judgement() -> None:
    g, calls = _run_gate3(k=6, far=2)
    assert g.passed is True
    assert calls == [("gate3_recovery", G.GATE3_SEEDS, {"empty_grip_disp_m": G.GATE3_DISP_M})]
    assert _run_gate3(k=5, far=2)[0].passed is False  # < 6/9
    assert _run_gate3(k=6, far=1)[0].passed is False  # < 2 far successes
    assert _run_gate3(k=9, far=9, injected=8)[0].passed is False  # displacement must hit every episode
    assert _run_gate3(k=9, far=9, collisions=1)[0].passed is False


class _FakeLoopbackBackend:
    def __init__(self, *, latency_ms: float, vel_scale: float, **_kw: Any) -> None:
        self.vision = object()
        self.seed = -1

    def reset(self, seed: int) -> tuple[float, float, float]:
        assert seed >= 100
        self.seed = int(seed)
        return (0.30, 0.0, 0.0)

    def close(self) -> None:
        pass


def _fake_controller_cls(n_fail: int = 0, rms_da: float = 0.10, **sm_extra: Any):
    class _FakeController:
        def __init__(self, *, vision: Any, policy_model: Any, config: PureRLControllerConfig) -> None:
            pass

        def run_episode(self, backend: _FakeLoopbackBackend) -> SimpleNamespace:
            ok = backend.seed >= 100 + n_fail
            sm = {
                "is_success_rule": ok,
                "abnormal_collision": False,
                "robot_floor": False,
                "monitor_hit": False,
                "elapsed_time_s": 9.0,
                "margin_mm": 8.0,
                **sm_extra,
            }
            return SimpleNamespace(
                success=ok, reason="fake", sim_metrics=sm, n_steps=90, elapsed_time_s=9.0, rms_da=rms_da
            )

        def close(self) -> None:
            pass

    return _FakeController


def _run_gate4(monkeypatch, *, clean_k: int = 30, rigid_k: int = 30, pass_clean: bool = True, **ctrl_kw: Any):
    monkeypatch.setattr(rc_mod, "PureRLLoopbackBackend", _FakeLoopbackBackend)
    monkeypatch.setattr(rc_mod, "PureRLRealController", _fake_controller_cls(**ctrl_kw))
    clean = _summary("clean", clean_k)
    results = {
        "clean": (clean, [{"mode": "clean"}] * 30),
        "gate4_rigid_q5": (_summary("gate4_rigid_q5", rigid_k), [{"mode": "gate4_rigid_q5"}] * 30),
    }
    calls: list = []
    g, summaries, rows = G.gate4_loopback(
        object(), None, DEV30, _dev_only_evaluate(results, calls), clean if pass_clean else None, log=lambda _m: None
    )
    return g, summaries, rows, calls


@pytest.mark.parametrize(
    "clean_k, rigid_k, drop_ok",
    [(30, 30, True), (30, 29, True), (30, 28, False), (29, 28, True), (29, 27, False)],
)
def test_gate4_rigid_stop_drop_allows_exactly_one_of_thirty(monkeypatch, clean_k, rigid_k, drop_ok) -> None:
    g, _, _, _ = _run_gate4(monkeypatch, clean_k=clean_k, rigid_k=rigid_k)
    assert _crit(g, "rigid-stop drop vs clean").passed is drop_ok
    assert _crit(g, "rigid-stop success").passed is (rigid_k >= 27)
    assert g.passed is (drop_ok and rigid_k >= 27)


def test_gate4_standalone_runs_and_stores_clean(monkeypatch) -> None:
    g, summaries, rows, calls = _run_gate4(monkeypatch, pass_clean=False)
    assert g.passed is True
    assert [c[0] for c in calls] == ["clean", "gate4_rigid_q5"]
    assert summaries["clean"]["successes"] == 30
    assert set(summaries) == {"gate4_loopback_50ms", "gate4_loopback_80ms", "clean", "gate4_rigid_q5"}
    assert sum(r["mode"] == "clean" for r in rows) == 30  # summaries and rows stay consistent

    _, summaries2, _, calls2 = _run_gate4(monkeypatch, pass_clean=True)
    assert [c[0] for c in calls2] == ["gate4_rigid_q5"]  # Gate 2's clean result is reused
    assert "clean" not in summaries2


def test_gate4_loopback_thresholds(monkeypatch) -> None:
    assert _run_gate4(monkeypatch, n_fail=2)[0].passed is True  # 28/30
    g, _, _, _ = _run_gate4(monkeypatch, n_fail=3)  # 27/30
    assert _crit(g, "loopback 50 ms success").passed is False
    assert _crit(g, "loopback 80 ms success").passed is False
    g, _, _, _ = _run_gate4(monkeypatch, rms_da=0.25)
    assert _crit(g, "loopback 50 ms RMS(Δa) max").passed is False


@pytest.mark.parametrize("flag", ["abnormal_collision", "robot_floor", "monitor_hit"])
def test_gate4_collision_flag_sources(monkeypatch, flag) -> None:
    g, _, rows, _ = _run_gate4(monkeypatch, **{flag: True})
    assert _crit(g, "loopback 50 ms collision").passed is False
    assert all(r["collision"] for r in rows if r["mode"].startswith("gate4_loopback"))


# =============================================================================
# Deploy config: arm_io at its default (slow) speed profile is refused
# =============================================================================
class _Forbidden:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        raise AssertionError("must not be constructed on this code path")


def test_arm_io_default_speed_is_refused() -> None:
    with pytest.raises(ValueError, match="arm_io"):
        PureRLControllerConfig(driver_mode="arm_io")
    with pytest.raises(ValueError, match="arm_io"):
        PureRLControllerConfig(driver_mode="arm_io", override_max_vel_rad_s=tuple(0.99 * DRIVER_MAX_VEL_RAD_S))
    ok = PureRLControllerConfig(driver_mode="arm_io", override_max_vel_rad_s=tuple(DRIVER_MAX_VEL_RAD_S))
    assert np.allclose(ok.effective_max_vel_rad_s, DRIVER_MAX_VEL_RAD_S)
    assert PureRLControllerConfig().driver_mode == "arm_driver"


def test_real_cli_refuses_arm_io_default_speed(monkeypatch, capsys) -> None:
    monkeypatch.setattr(rc_mod, "PureRLRealController", _Forbidden)
    assert rc_mod.main(["--dry-run", "--driver", "arm_io"]) == 2
    assert "[REFUSED]" in capsys.readouterr().out


# =============================================================================
# CLI official-seed gating (Seed 0..9 is never evaluated here)
# =============================================================================
def _forbidden_eval(**_kw: Any):
    raise AssertionError("no evaluation may run on a refused command line")


@pytest.fixture()
def dummy_policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy_best.zip"
    path.write_bytes(b"")  # never loaded: the refusal happens before load_policy_cpu
    return path


@pytest.mark.parametrize(
    "argv",
    [
        ["--gates", "5"],
        ["--gates", "2,5"],
        ["--official-seeds", "--gates", "0,5"],
        ["--official-seeds", "--gates", "2"],
        ["--gates", "6"],
    ],
)
def test_evaluate_cli_official_seed_gating(monkeypatch, dummy_policy: Path, argv: list[str]) -> None:
    monkeypatch.setattr(evaluate_mod, "PureRLPickPlace20HzEnv", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "load_policy_cpu", _Forbidden)
    monkeypatch.setattr(evaluate_mod, "evaluate_policy_on_seeds", _forbidden_eval)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--policy", str(dummy_policy), *argv])
    with pytest.raises(SystemExit) as exc:
        evaluate_mod.main()
    assert exc.value.code == 2


def test_evaluate_cli_dev_gates_use_dev_seeds_and_skip_recorder(monkeypatch, dummy_policy: Path) -> None:
    created: list[bool] = []

    class _FakeEnv:
        def __init__(self, *, eval_mode: bool, allow_official_seeds: bool = False) -> None:
            created.append(allow_official_seeds)

        def close(self) -> None:
            pass

    seen: dict[str, list[int]] = {}

    def _fake_gate2(model, environment, seeds, evaluate):
        seen["seeds"] = list(seeds)
        g = G.GateResult(2, "fake")
        g.add("ok", 1, "1", True)
        return g, {"clean": _summary("clean", len(seeds), n=len(seeds))}, []

    monkeypatch.setattr(evaluate_mod, "PureRLPickPlace20HzEnv", _FakeEnv)
    monkeypatch.setattr(evaluate_mod, "load_policy_cpu", lambda _path, _env: object())
    monkeypatch.setattr(evaluate_mod, "SubmissionRecorder", _Forbidden)
    monkeypatch.setattr(G, "gate2_performance", _fake_gate2)
    mp4 = dummy_policy.parent / "ignored.mp4"
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--policy", str(dummy_policy), "--gates", "2", "--episodes", "3", "--record-mp4", str(mp4)],
    )
    assert evaluate_mod.main() == 0
    assert seen["seeds"] == [100, 101, 102]
    assert created == [False]  # sealed seeds stay locked in the env
    assert not mp4.exists()  # no empty 0-frame MP4 when recording is ignored
    assert (dummy_policy.parent / "evaluation_final" / "gates.json").is_file()


@pytest.mark.parametrize("argv", [["--seed", "0"], ["--seed", "9"], ["--seed", "95", "--n-episodes", "10"]])
def test_sim_loopback_cli_refuses_official_seeds(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(rc_mod, "PureRLLoopbackBackend", _Forbidden)
    monkeypatch.setattr(rc_mod, "PureRLRealController", _Forbidden)
    with pytest.raises(SystemExit) as exc:
        rc_mod.main(["--sim-loopback", *argv])
    assert "dev seeds" in str(exc.value.code)


def test_visualize_cli_refuses_official_seeds(monkeypatch) -> None:
    monkeypatch.setattr(visualize_mod, "PureRLPickPlace20HzEnv", _Forbidden)
    monkeypatch.setattr(sys, "argv", ["visualize", "--no-gui", "--seed", "3"])
    with pytest.raises(SystemExit) as exc:
        visualize_mod.main()
    assert exc.value.code == 2


# =============================================================================
# 1:1 66D observation parity: PureRLPickPlace20HzEnv vs PureRLRealController
# =============================================================================
class _EnvLatchVision:
    """Vision stub reporting the env's own latch, so only the observation pipeline is compared
    (camera/pixel error is covered by the Gate 4 loopback, not by this parity test)."""

    def __init__(self, environment: PureRLPickPlace20HzEnv) -> None:
        self.env = environment
        self.latch = SimpleNamespace(min_area_px=0.0)

    def reset_latch(self) -> None:
        pass

    def _det(self) -> VisionDetection:
        xy = self.env._latched_xy
        return VisionDetection(detected=True, x_m=float(xy[0]), y_m=float(xy[1]), contour_area_px=400.0)

    def detect(self, _frame: np.ndarray, **_kw: Any) -> VisionDetection:
        return self._det()

    def update_latch(self, _det: VisionDetection, _tcp_xy: np.ndarray, *, force: bool = False):
        return self.env._latched_xy.copy(), float(self.env._latched_yaw), bool(self.env._is_latched)

    def check_cube_in_target(self, _frame: np.ndarray, *, det: VisionDetection | None = None, **_kw: Any):
        return False, -99.0, det if det is not None else self._det()


class _RecordingPolicy:
    """Replays a fixed action sequence (test stimulus only) and records every observation."""

    def __init__(self, n: int, seed: int) -> None:
        self.script = np.random.default_rng(seed).uniform(-0.6, 0.6, size=(n, 6)).astype(np.float32)
        self.seen: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        assert deterministic
        a = self.script[len(self.seen)]
        self.seen.append(np.array(obs, copy=True))
        self.actions.append(a)
        return a.copy(), None


class _LockstepEnvBackend:
    """Backend whose sensors are the env itself: every completed 5-tick 50 Hz command block
    advances the env by exactly one ``env.step`` with the action the controller just took."""

    is_simulated = True

    def __init__(self, environment: PureRLPickPlace20HzEnv, policy: _RecordingPolicy, ticks_per_step: int) -> None:
        self.env = environment
        self.policy = policy
        self.ticks_per_step = ticks_per_step
        self.armed = False
        self.ticks = 0
        self.env_obs: list[np.ndarray] = []
        self.env_q_cmd: list[np.ndarray] = []
        self.ctrl_q_to: list[np.ndarray] = []

    def reset(self, seed: int) -> None:
        obs, _ = self.env.reset(seed=seed, options={"reset_stage": "ready"})
        self.env_obs = [obs]
        self.armed = False
        self.ticks = 0

    def reset_clock(self) -> None:
        self.armed = True  # init observation done; episode t = 0 == env.reset()

    def check_watchdog(self) -> None:
        pass

    def get_joint_positions(self) -> np.ndarray:
        return self.env.get_q_meas()

    def get_time_s(self) -> float:
        return float(self.env.data.time)

    def get_camera_frame(self) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def get_yolo_detection(self):
        return False, None, 0.0

    def publish_debug_image(self, _frame: np.ndarray) -> None:
        pass

    def disable_torque(self) -> None:
        pass

    def send_joint_target(self, q6: np.ndarray, _dt_s: float) -> None:
        if not self.armed:
            return  # init-observation hold at the ready pose: the env is already there
        self.ticks += 1
        if self.ticks % self.ticks_per_step == 0:
            self.ctrl_q_to.append(np.asarray(q6, dtype=np.float64).copy())
            obs, _, _, _, _ = self.env.step(self.policy.actions[-1])
            self.env_obs.append(obs)
            self.env_q_cmd.append(self.env.q_target.copy())


@pytest.mark.parametrize("seed", [101, 117])
def test_observation_parity_env_vs_real_controller(seed: int) -> None:
    n_steps = 15
    environment = PureRLPickPlace20HzEnv(eval_mode=True, dr_config=DRConfig.clean())
    policy = _RecordingPolicy(n_steps, seed=seed)
    ctrl = PureRLRealController(
        vision=_EnvLatchVision(environment),
        policy_model=policy,
        config=PureRLControllerConfig(max_time_s=n_steps * DT),
    )
    backend = _LockstepEnvBackend(environment, policy, ctrl.config.ticks_per_step)
    try:
        backend.reset(seed)
        res = ctrl.run_episode(backend)
        assert not res.reason.startswith("aborted"), res.reason
        assert res.n_steps == n_steps

        ctrl_obs = np.asarray(policy.seen)
        env_obs = np.asarray(backend.env_obs[:n_steps])
        assert ctrl_obs.shape == env_obs.shape == (n_steps, OBSERVATION_SIZE)
        assert ctrl_obs.dtype == env_obs.dtype == np.float32
        np.testing.assert_allclose(ctrl_obs, env_obs, rtol=0.0, atol=1e-6)
        # the shared action interface produced the same joint command on both sides
        np.testing.assert_allclose(
            np.asarray(backend.ctrl_q_to), np.asarray(backend.env_q_cmd), rtol=0.0, atol=1e-9
        )
        # the stimulus must actually move the arm, otherwise the parity would be trivial
        assert float(np.max(np.abs(env_obs[-1] - env_obs[0]))) > 1e-2
    finally:
        ctrl.close()
        environment.close()
