"""Evaluate a trained 10 Hz pure-RL SAC policy (Week 11 evaluate.py equivalent + Gate 0..5).

Phase 2B: ``EvalWorkerPool`` runs deterministic evaluation episodes in ``spawn``-context worker
processes (one env + one CPU SAC policy cache per worker). Results are sorted by seed index
before aggregation, so ``rows`` / ``summary`` are bit-identical to the sequential path.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import PROJECT_ROOT
from .env import DRConfig, PureRLPickPlace10HzEnv, load_config
from .observation import OBS_MODES, expected_version_for_obs_mode

DEV_SEEDS: list[int] = list(range(100, 130))
OFFICIAL_SEEDS: list[int] = list(range(0, 10))
GATE3_SEEDS: list[int] = [100, 103, 106, 109, 112, 115, 118, 121, 124]

# Gate 3 descent-perturbation trigger (mirrors env EMPTY_GRIP_* constants).
_INJECT_Z_MAX = -0.0048495945 + 0.055
_INJECT_GRIP_MIN = 0.30


def _square_yaw_dev_deg(yaw_deg: float) -> float:
    return abs(((float(yaw_deg) + 45.0) % 90.0) - 45.0)


def resolve_run_directory(run_name: Optional[str] = "latest") -> Path:
    output_root = PROJECT_ROOT / "outputs"
    if run_name and run_name != "latest":
        run_directory = output_root / run_name
    else:
        latest = output_root / "latest_run.txt"
        if not latest.is_file():
            raise FileNotFoundError("No trained run. Run `python3 -m pure_rl.train` first.")
        run_directory = output_root / latest.read_text(encoding="utf-8").strip()
    if not run_directory.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_directory}")
    return run_directory


def resolve_policy_path(
    run_name: Optional[str] = "latest",
    explicit_policy: Optional[str] = None,
    model_name: str = "best",
) -> Path:
    if explicit_policy:
        path = Path(explicit_policy).expanduser().resolve()
    else:
        run_dir = resolve_run_directory(run_name)
        path = run_dir / f"policy_{model_name}.zip"
        if not path.is_file() and model_name == "best":
            fallback = run_dir / "policy_final.zip"
            if fallback.is_file():
                path = fallback
    if not path.is_file():
        raise FileNotFoundError(f"Policy archive not found: {path}")
    return path


def expected_version_for_env(environment: Any) -> str:
    """``environment_version`` a policy must carry to run on ``environment`` (per its ``obs_mode``).

    ``actor_66d`` -> the env's (config-driven) deploy version; ``privileged`` / ``privileged_honest``
    -> the fixed teacher versions from ``expected_version_for_obs_mode`` (cross-checked against the env).
    """
    obs_mode = str(getattr(environment, "obs_mode", "actor_66d"))
    env_ver = getattr(environment, "environment_version", None)
    if obs_mode == "actor_66d":
        return str(env_ver) if env_ver is not None else expected_version_for_obs_mode(obs_mode)
    want = expected_version_for_obs_mode(obs_mode)
    if env_ver is not None and str(env_ver) != want:
        raise ValueError(f"environment obs_mode={obs_mode!r} has environment_version={env_ver!r} != {want!r}")
    return want


def load_policy_cpu(
    policy_path: Path | str,
    environment: PureRLPickPlace10HzEnv,
    expected_version: Optional[str] = None,
) -> Any:
    """Load a standard SB3 SAC policy on CPU and verify ``environment_version``.

    ``expected_version`` defaults to ``expected_version_for_env(environment)``. A 91D teacher
    (``pure_rl_6dof_10hz_obs91_teacher_v1``) or a 76D Vision-Honest teacher
    (``pure_rl_6dof_10hz_obs76_honest_v1``) is therefore always rejected as a 66D deploy policy.
    """
    from stable_baselines3 import SAC

    want = expected_version_for_env(environment) if expected_version is None else str(expected_version)
    path = Path(policy_path).resolve()
    try:
        model = SAC.load(str(path), env=environment, device="cpu")
    except Exception as exc:
        # Cross-NumPy/Python fallback if space metadata fails unpickling
        try:
            model = SAC.load(
                str(path),
                env=environment,
                device="cpu",
                custom_objects={
                    "observation_space": environment.observation_space,
                    "action_space": environment.action_space,
                },
            )
        except Exception as exc2:  # noqa: BLE001 - surface both failures
            raise ValueError(
                f"Could not load {path} for this environment ({type(exc).__name__}: {exc}; "
                f"fallback {type(exc2).__name__}: {exc2})"
            ) from exc
    saved_ver = getattr(model, "environment_version", None)
    if saved_ver != want:
        raise ValueError(f"Policy environment_version={saved_ver!r} != {want!r}; retrain required.")
    return model


# ============================================================================ episode core
def _select_action(model: Any, obs: np.ndarray) -> np.ndarray:
    if model is None:
        return np.zeros(6, dtype=np.float32)
    if callable(model) and not hasattr(model, "predict"):
        return np.asarray(model(obs), dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    return np.asarray(action, dtype=np.float32)


def _run_episode(
    *,
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    trial_index: int,
    seed: int,
    mode_name: str,
    empty_grip_disp_m: Optional[float] = None,
    step_callback: Optional[Callable[[int, int, Optional[np.ndarray], Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """One deterministic ``ready`` episode -> row dict (shared by the sequential and worker paths)."""
    obs, info = environment.reset(seed=int(seed), options={"reset_stage": "ready"})
    if step_callback is not None:
        step_callback(trial_index, int(seed), None, info)
    q_cmd0 = environment.cmd_state.q_cmd.copy()
    max_abs_dq_cmd = 0.0
    prev_a: Optional[np.ndarray] = None
    sq_diffs: list[float] = []
    total_reward = 0.0
    ik_proj_steps = 0
    mon_clamp_steps = 0
    injected = False
    inj_rng = np.random.default_rng([int(seed), 303])
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        action = _select_action(model, obs)
        if prev_a is not None:
            sq_diffs.append(float(np.sum((action - prev_a) ** 2)))
        prev_a = action.copy()
        obs, reward, terminated, truncated, info = environment.step(action)
        total_reward += float(reward)
        steps += 1
        max_abs_dq_cmd = max(max_abs_dq_cmd, float(np.max(np.abs(environment.cmd_state.q_cmd - q_cmd0))))
        if step_callback is not None:
            step_callback(trial_index, int(seed), action, info)
        ik_proj_steps += int(bool(info.get("shield_ik_projected", False)))
        mon_clamp_steps += int(bool(info.get("shield_monitor_clamped", False)))

        if empty_grip_disp_m is not None and not injected and not info.get("has_lifted", False):
            q_m = environment.get_q_meas()
            tcp_m = environment.shield.fk_tcp(q_m)
            if (
                bool(info.get("is_latched", False))
                and tcp_m[2] <= _INJECT_Z_MAX
                and not bool(info.get("both_jaws", False))
                and q_m[5] >= _INJECT_GRIP_MIN
            ):
                injected = environment.inject_cube_displacement(float(empty_grip_disp_m), rng=inj_rng)

    n_d = len(sq_diffs)
    rms_da = math.sqrt(sum(sq_diffs) / (6 * n_d)) if n_d > 0 else 0.0
    col = bool(
        info.get("episode_collision", False)
        or info.get("episode_robot_floor", False)
        or info.get("episode_monitor_hit", False)
    )
    row: Dict[str, Any] = {
        "mode": mode_name,
        "seed": int(seed),
        "spawn_x": float(info["spawn_xy"][0]),
        "spawn_y": float(info["spawn_xy"][1]),
        "is_success": bool(info.get("is_success", False)),
        "is_success_rule": bool(info.get("is_success_rule", False)),
        "failure_reason": str(info.get("failure_reason", "")),
        "collision": col,
        "robot_floor": bool(info.get("episode_robot_floor", False)),
        "monitor_hit": bool(info.get("episode_monitor_hit", False)),
        "steps": int(steps),
        "elapsed_time_s": float(info.get("elapsed_time_s", steps * 0.10)),
        "margin_mm": float(info.get("margin_mm", -999.0)),
        "yaw_dev_deg": _square_yaw_dev_deg(float(info.get("final_yaw_deg", 45.0))),
        "min_monitor_clear_mm": float(info.get("min_monitor_clear_mm", 999.0)),
        "max_stage_reached": int(info.get("max_stage_reached", 0)),
        "reached_grasp": bool(info.get("reached_grasp", False)),
        "reached_lift": bool(info.get("reached_lift", False)),
        "reached_place": bool(info.get("reached_place", False)),
        "reached_release": bool(info.get("reached_release", False)),
        "ik_projected_rate": float(ik_proj_steps / max(1, steps)),
        "monitor_clamped_steps": int(mon_clamp_steps),
        "rms_da": float(rms_da),
        "total_reward": float(total_reward),
        "empty_grip_injected": bool(injected),
        "max_abs_dq_cmd": float(max_abs_dq_cmd),
    }
    row["failure_category"] = classify_failure(row)
    return row


FAILURE_CATEGORIES = (
    "success",
    "collision",
    "no_grasp",
    "drag_in",
    "grasp_no_lift",
    "lift_no_release",
    "release_no_hold",
)


def classify_failure(row: Dict[str, Any]) -> str:
    """Logging-only failure bucket of one evaluated episode (never feeds any success / gate decision).

    ``drag_in``: the cube ends inside the target (margin >= 0) without a valid lift, i.e. it was
    pushed / dragged in -- the anti-push rule keeps ``has_lifted`` False so Hold never starts.
    """
    if row.get("is_success"):
        return "success"
    if row.get("collision"):
        return "collision"
    if not row.get("reached_grasp"):
        return "no_grasp"
    if not row.get("reached_lift"):
        return "drag_in" if float(row.get("margin_mm", -999.0)) >= 0.0 else "grasp_no_lift"
    if not row.get("reached_release"):
        return "lift_no_release"
    return "release_no_hold"


def _summarize(mode_name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(rows))
    succ = [r for r in rows if r["is_success"]]
    valid = [r for r in rows if r["margin_mm"] > -50.0]
    return {
        "mode": mode_name,
        "episodes": len(rows),
        "successes": len(succ),
        "success_rate": len(succ) / n,
        "success_rule_rate": sum(r["is_success_rule"] for r in rows) / n,
        "collision_rate": sum(r["collision"] for r in rows) / n,
        "robot_floor_rate": sum(r["robot_floor"] for r in rows) / n,
        "monitor_hit_rate": sum(r["monitor_hit"] for r in rows) / n,
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_success_time_s": float(np.mean([r["elapsed_time_s"] for r in succ])) if succ else 0.0,
        "mean_margin_mm": float(np.mean([r["margin_mm"] for r in valid])) if valid else -99.0,
        "min_margin_mm": float(np.min([r["margin_mm"] for r in valid])) if valid else -99.0,
        "mean_yaw_dev_deg": float(np.mean([r["yaw_dev_deg"] for r in valid])) if valid else 45.0,
        "min_monitor_clear_mm": float(min(r["min_monitor_clear_mm"] for r in rows)),
        "mean_max_stage": float(np.mean([r["max_stage_reached"] for r in rows])),
        "grasp_rate": sum(r["reached_grasp"] for r in rows) / n,
        "lift_rate": sum(r["reached_lift"] for r in rows) / n,
        "place_rate": sum(r["reached_place"] for r in rows) / n,
        "release_rate": sum(r["reached_release"] for r in rows) / n,
        "mean_ik_projected_rate": float(np.mean([r["ik_projected_rate"] for r in rows])),
        "mean_rms_da": float(np.mean([r["rms_da"] for r in rows])),
        "mean_total_reward": float(np.mean([r["total_reward"] for r in rows])),
    }


# ============================================================================ worker pool
_WORKER_STATE: Dict[str, Any] = {}


def _limit_worker_threads() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001 - torch is optional for ZeroAction-only workers
        pass


def _eval_worker_init(
    config_path: Optional[str],
    eval_mode: bool,
    allow_official_seeds: bool,
    obs_mode: str,
    honest_privileged_xy: bool = False,
) -> None:
    """Worker initializer: 1 BLAS/torch thread + ONE env per worker process."""
    _limit_worker_threads()
    _WORKER_STATE.clear()
    _WORKER_STATE["env"] = PureRLPickPlace10HzEnv(
        config_path=config_path,
        eval_mode=bool(eval_mode),
        allow_official_seeds=bool(allow_official_seeds),
        obs_mode=str(obs_mode),
        honest_privileged_xy=bool(honest_privileged_xy),
    )
    _WORKER_STATE["model_key"] = None
    _WORKER_STATE["model"] = None
    _WORKER_STATE["loads"] = 0


def policy_cache_key(policy_path: Path | str) -> Tuple[str, int, int]:
    """``(resolved path, st_mtime_ns, st_size)``: workers reload only when this changes."""
    path = Path(policy_path).resolve()
    st = path.stat()
    return (str(path), int(st.st_mtime_ns), int(st.st_size))


def _worker_model(policy_path: Optional[str]) -> Any:
    if policy_path is None:
        return None
    key = policy_cache_key(policy_path)
    if _WORKER_STATE.get("model_key") != key:
        _WORKER_STATE["model"] = None
        env = _WORKER_STATE["env"]
        _WORKER_STATE["model"] = load_policy_cpu(key[0], env, expected_version=expected_version_for_env(env))
        _WORKER_STATE["model_key"] = key
        _WORKER_STATE["loads"] = int(_WORKER_STATE.get("loads", 0)) + 1
    return _WORKER_STATE["model"]


def _eval_single_seed(task: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Run ONE deterministic episode in a worker; returns ``(seed_index, row)``."""
    env: PureRLPickPlace10HzEnv = _WORKER_STATE["env"]
    model = _worker_model(task.get("policy_path"))
    env.set_dr_config(DRConfig.from_any(task["dr_config"]))
    row = _run_episode(
        model=model,
        environment=env,
        trial_index=int(task["seed_index"]),
        seed=int(task["seed"]),
        mode_name=str(task["mode_name"]),
        empty_grip_disp_m=task.get("empty_grip_disp_m"),
    )
    return int(task["seed_index"]), row


def _worker_load_count(_: int = 0) -> int:
    return int(_WORKER_STATE.get("loads", 0))


class EvalWorkerPool:
    """Reusable ``spawn``-context process pool for deterministic evaluation episodes.

    Never uses ``fork`` (MuJoCo / PyTorch / CUDA deadlocks). The executor is created lazily on the
    first evaluation, and workers are spawned on demand, so an unused pool costs nothing.
    """

    def __init__(
        self,
        n_workers: int,
        config_path: Optional[str | Path] = None,
        eval_mode: bool = True,
        allow_official_seeds: bool = False,
        obs_mode: str = "actor_66d",
        honest_privileged_xy: bool = False,
    ) -> None:
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        if bool(honest_privileged_xy) and obs_mode != "privileged":
            raise ValueError("honest_privileged_xy=True requires obs_mode='privileged'")
        self.n_workers = max(1, int(n_workers))
        self.config_path = None if config_path is None else str(Path(config_path).resolve())
        self.eval_mode = bool(eval_mode)
        self.allow_official_seeds = bool(allow_official_seeds)
        self.obs_mode = str(obs_mode)
        self.honest_privileged_xy = bool(honest_privileged_xy)
        self._executor: Optional[ProcessPoolExecutor] = None

    def _ensure_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_eval_worker_init,
                initargs=(
                    self.config_path,
                    self.eval_mode,
                    self.allow_official_seeds,
                    self.obs_mode,
                    self.honest_privileged_xy,
                ),
            )
        return self._executor

    def run_tasks(self, tasks: Sequence[Dict[str, Any]]) -> List[Tuple[int, Dict[str, Any]]]:
        """Submit tasks and return ``(seed_index, row)`` pairs sorted by ``seed_index``."""
        executor = self._ensure_executor()
        futures = [executor.submit(_eval_single_seed, dict(t)) for t in tasks]
        results = [f.result() for f in futures]
        results.sort(key=lambda item: item[0])
        return results

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> "EvalWorkerPool":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ============================================================================ public API
def evaluate_policy_on_seeds(
    *,
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    mode_name: str,
    dr_config: DRConfig,
    empty_grip_disp_m: Optional[float] = None,
    step_callback: Optional[Callable[[int, int, Optional[np.ndarray], Dict[str, Any]], None]] = None,
    episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    eval_workers: int = 1,
    policy_path: Optional[Path | str] = None,
    eval_pool: Optional[EvalWorkerPool] = None,
    obs_mode: str = "actor_66d",
    honest_privileged_xy: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run deterministic episodes on ``seeds`` (100% ``ready`` start) and return ``(summary, rows)``.

    ``honest_privileged_xy``: the Vision-Honest 91D masking of the environment. Worker envs always
    follow ``environment.honest_privileged_xy``; passing ``True`` for a non-masked environment (or a
    ``eval_pool`` whose masking differs from the environment's) raises ``ValueError``.

    ``step_callback(trial_index, seed, action_or_None, info)`` is called after reset (action None)
    and after every step (used by the MP4 recorder); ``episode_callback(row)`` after each episode.

    Parallel path (``eval_pool`` given or ``eval_workers > 1``): every seed runs in a worker that
    loads the policy from ``policy_path`` (``model is None`` -> ZeroAction). Results are sorted by
    seed index, so ``(summary, rows)`` are bit-identical to ``eval_workers=1``. The sequential path
    is used whenever callbacks are given, ``model`` is a plain Python callable, an in-memory model
    has no ``policy_path``, there is at most one seed, or no pool / ``eval_workers <= 1``.
    """
    env_honest_xy = bool(getattr(environment, "honest_privileged_xy", False))
    if bool(honest_privileged_xy) and not env_honest_xy:
        raise ValueError("honest_privileged_xy=True but environment.honest_privileged_xy is False")
    environment.set_dr_config(dr_config)
    seeds = [int(s) for s in seeds]
    is_custom_callable = model is not None and callable(model) and not hasattr(model, "predict")
    sequential = (
        step_callback is not None
        or episode_callback is not None
        or is_custom_callable
        or (eval_pool is None and int(eval_workers) <= 1)
        or len(seeds) <= 1
        or (model is not None and policy_path is None)
        or getattr(environment, "fixed_latency_ms", None) is not None
        or getattr(environment, "fixed_vel_scale", None) is not None
    )

    rows: List[Dict[str, Any]] = []
    if sequential:
        for trial_index, seed in enumerate(seeds):
            rows.append(
                _run_episode(
                    model=model,
                    environment=environment,
                    trial_index=trial_index,
                    seed=seed,
                    mode_name=mode_name,
                    empty_grip_disp_m=empty_grip_disp_m,
                    step_callback=step_callback,
                )
            )
            if episode_callback is not None:
                episode_callback(rows[-1])
        return _summarize(mode_name, rows), rows

    env_obs_mode = str(getattr(environment, "obs_mode", obs_mode))
    if obs_mode != "actor_66d" and obs_mode != env_obs_mode:
        raise ValueError(f"obs_mode={obs_mode!r} does not match environment.obs_mode={env_obs_mode!r}")
    pool = eval_pool
    owns_pool = pool is None
    if pool is None:
        pool = EvalWorkerPool(
            n_workers=min(int(eval_workers), len(seeds)),
            config_path=getattr(environment, "config_path", None),
            eval_mode=True,
            allow_official_seeds=bool(getattr(environment, "allow_official_seeds", False)),
            obs_mode=env_obs_mode,
            honest_privileged_xy=env_honest_xy,
        )
    elif pool.obs_mode != env_obs_mode:
        raise ValueError(f"eval_pool.obs_mode={pool.obs_mode!r} != environment.obs_mode={env_obs_mode!r}")
    elif bool(getattr(pool, "honest_privileged_xy", False)) != env_honest_xy:
        raise ValueError(
            f"eval_pool.honest_privileged_xy={bool(getattr(pool, 'honest_privileged_xy', False))} != "
            f"environment.honest_privileged_xy={env_honest_xy}"
        )

    path_str = None if model is None else str(Path(policy_path).resolve())  # type: ignore[arg-type]
    dr_dict = DRConfig.from_any(dr_config).to_dict()
    tasks = [
        {
            "seed_index": i,
            "seed": seed,
            "mode_name": mode_name,
            "dr_config": dr_dict,
            "empty_grip_disp_m": None if empty_grip_disp_m is None else float(empty_grip_disp_m),
            "policy_path": path_str,
        }
        for i, seed in enumerate(seeds)
    ]
    try:
        results = pool.run_tasks(tasks)
    finally:
        if owns_pool:
            pool.close()
    rows = [row for _, row in sorted(results, key=lambda item: item[0])]
    return _summarize(mode_name, rows), rows


def print_summary(summaries: Dict[str, Dict[str, Any]]) -> None:
    """One line per mode; metrics a mode did not measure (e.g. loopback yaw) are omitted."""
    fmt = (
        ("success_rule_rate", lambda v: f"rule={100.0 * v:5.1f}%"),
        ("collision_rate", lambda v: f"col={100.0 * v:4.1f}%"),
        ("mean_margin_mm", lambda v: f"margin={v:+5.2f}mm"),
        ("min_margin_mm", lambda v: f"(min {v:+5.2f})"),
        ("mean_yaw_dev_deg", lambda v: f"yaw={v:4.1f}°"),
        ("mean_max_stage", lambda v: f"stage={v:.2f}"),
        ("lift_rate", lambda v: f"lift={100.0 * v:4.1f}%"),
        ("mean_rms_da", lambda v: f"rms_da={v:.3f}"),
    )
    for mode, s in summaries.items():
        parts = [f"success={100.0 * s['success_rate']:5.1f}% ({s['successes']}/{s['episodes']})"]
        parts += [f(s[k]) for k, f in fmt if k in s]
        print(f"{mode:14s}: " + ", ".join(parts))


def write_evaluation(
    summaries: Dict[str, Dict[str, Any]],
    rows: List[Dict[str, Any]],
    directory: Path,
    gates: Optional[List[Dict[str, Any]]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if meta is not None:
        # Provenance per output file: a later --mode run may overwrite the summary / episodes while an
        # older gates.json (different policy) stays behind -- the meta records which policy wrote which.
        meta_path = directory / "evaluation_meta.json"
        try:
            per_file: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(per_file, dict):
                per_file = {}
        except (OSError, ValueError):
            per_file = {}
        record = dict(meta)
        counts: Dict[str, Dict[str, int]] = {}
        for row in rows:
            cat = row.get("failure_category")
            if cat is not None:
                mode_counts = counts.setdefault(str(row.get("mode", "")), {})
                mode_counts[str(cat)] = mode_counts.get(str(cat), 0) + 1
        record["failure_categories"] = counts
        written = ["evaluation_summary.json"] + (["evaluation_episodes.csv"] if rows else [])
        if gates is not None:
            written.append("gates.json")
        for name in written:
            per_file[name] = record
        meta_path.write_text(json.dumps(per_file, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if rows:
        fieldnames: List[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with (directory / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if gates is not None:
        (directory / "gates.json").write_text(
            json.dumps(gates, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


class SubmissionRecorder:
    """1.0x MP4 of every evaluated episode (3/4 + top view, Trial/Seed/time/Hold HUD) + summary card."""

    def __init__(self, environment: PureRLPickPlace10HzEnv, path: str | Path, title: str) -> None:
        from .visualization import EpisodeVideoWriter, SceneRenderer

        self.renderer = SceneRenderer(environment)
        self.writer = EpisodeVideoWriter(path)
        self.title = title
        self.rows: List[Dict[str, Any]] = []
        self._size: Optional[Tuple[int, int]] = None

    def on_step(self, trial_index: int, seed: int, action: Optional[np.ndarray], info: Dict[str, Any]) -> None:
        from .visualization import hud_lines, submission_frame

        frame = submission_frame(
            self.renderer,
            hud_lines(trial=trial_index + 1, seed=seed, info=info, action=action, title=self.title),
        )
        self._size = (frame.shape[1], frame.shape[0])
        self.writer.write(frame)

    def on_episode(self, row: Dict[str, Any]) -> None:
        self.rows.append(row)

    def close(self) -> None:
        from .visualization import summary_card

        if self._size is not None:
            self.writer.hold(summary_card(self.rows, self._size, f"{self.title} summary"), 5.0)
        self.writer.close()
        self.renderer.close()
        print(f"Saved MP4: {self.writer.path} ({self.writer.frames} frames @ {self.writer.fps:.0f} fps, 1.0x)")


def main() -> int:
    import torch

    from . import gates as G

    parser = argparse.ArgumentParser(description="Evaluate a Week-11-style pure-RL 10 Hz SAC policy.")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--model", choices=("best", "final", "converged"), default="best")
    parser.add_argument("--mode", choices=("clean", "std_stress", "hard_stress", "dual", "all"), default="all")
    parser.add_argument("--episodes", type=int, default=None, help="First N seeds of DEV_SEEDS")
    parser.add_argument("--official-seeds", action="store_true", help="Unlock sealed Seed 0..9 (final eval only)")
    parser.add_argument("--gates", default=None, help="Comma-separated gates to run, e.g. 0,1,2,3,4 (5 needs --official-seeds)")
    parser.add_argument("--record-mp4", default=None, help="Record evaluated episodes to this MP4 (1.0x, HUD)")
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=None,
        help="Parallel spawn-context evaluation workers (default: config evaluation.eval_workers; 1 = sequential)",
    )
    parser.add_argument(
        "--obs-mode",
        choices=OBS_MODES,
        default="actor_66d",
        help="actor_66d (deployable), privileged (91D teacher) or privileged_honest (76D Vision-Honest "
        "teacher); teachers: DEV-seed standalone eval only",
    )
    parser.add_argument(
        "--honest-privileged-xy",
        action="store_true",
        default=False,
        help="With --obs-mode privileged: Vision-Honest 91D masking (cube XY / XY vel / yaw / margin from "
        "the vision latch or the jaw pocket, never ground truth); same obs91 teacher version",
    )
    args = parser.parse_args()

    if args.honest_privileged_xy and args.obs_mode != "privileged":
        parser.error("--honest-privileged-xy requires --obs-mode privileged")
    # Teacher isolation: ANY teacher obs_mode (91D privileged / 76D privileged_honest) never touches
    # Gate 0..5 or the sealed seeds. Checked before any env / model is created.
    if args.obs_mode != "actor_66d" and (args.official_seeds or args.gates is not None):
        parser.error(
            f"--obs-mode {args.obs_mode} is a teacher-only DEV evaluation: --official-seeds/--gates are forbidden"
        )
    if args.eval_workers is not None and args.eval_workers <= 0:
        parser.error("--eval-workers must be positive")

    gate_set: set[int] = set()
    if args.gates:
        gate_set = {int(g.strip()) for g in args.gates.split(",") if g.strip()}
        if not gate_set <= {0, 1, 2, 3, 4, 5}:
            parser.error("--gates accepts 0..5")
        if 5 in gate_set and not args.official_seeds:
            parser.error("Gate 5 opens the sealed Seed 0..9: add --official-seeds explicitly")
        if args.official_seeds and gate_set - {5}:
            parser.error("--official-seeds may only be combined with Gate 5")

    torch.set_num_threads(1)
    cfg = load_config()
    eval_workers = int(
        args.eval_workers if args.eval_workers is not None else cfg.get("evaluation", {}).get("eval_workers", 1)
    )
    policy_path = resolve_policy_path(args.run, args.policy, args.model)
    run_directory = policy_path.parent if args.policy else resolve_run_directory(args.run)

    if args.official_seeds:
        seeds = list(OFFICIAL_SEEDS)
    else:
        lo, hi = cfg["evaluation"]["dev_seeds"]
        seeds = list(range(int(lo), int(hi)))
        if args.episodes is not None:
            seeds = seeds[: int(args.episodes)]
        assert all(s >= 100 for s in seeds), "Official Seed 0..9 require --official-seeds"

    env_kwargs: Dict[str, Any] = {"eval_mode": True, "allow_official_seeds": bool(args.official_seeds)}
    if args.obs_mode != "actor_66d":
        env_kwargs["obs_mode"] = args.obs_mode
    if args.honest_privileged_xy:
        env_kwargs["honest_privileged_xy"] = True
    environment = PureRLPickPlace10HzEnv(**env_kwargs)
    recorder: Optional[SubmissionRecorder] = None
    pool: Optional[EvalWorkerPool] = None
    gate_results: List[Any] = []
    try:
        # expected_version defaults to expected_version_for_env(environment) inside load_policy_cpu.
        model = load_policy_cpu(policy_path, environment)
        summaries: Dict[str, Dict[str, Any]] = {}
        all_rows: List[Dict[str, Any]] = []
        run_dev_gates = bool(gate_set) and not args.official_seeds
        if args.record_mp4 and run_dev_gates:
            # Do not even open the writer: it would otherwise leave an empty 0-frame MP4 behind.
            print("Note: --record-mp4 is ignored for Gates 0..4 (use it with a --mode run or --official-seeds).")
        elif args.record_mp4:
            title = "Official Seed 0-9 (Clean)" if args.official_seeds else f"DEV seeds {seeds[0]}-{seeds[-1]}"
            recorder = SubmissionRecorder(environment, args.record_mp4, title)
        rec_kwargs: Dict[str, Any] = (
            {"step_callback": recorder.on_step, "episode_callback": recorder.on_episode} if recorder else {}
        )

        # One shared lazily-started pool for every evaluation of this command (no MP4 recording).
        par_kwargs: Dict[str, Any] = {}
        if eval_workers > 1 and recorder is None and len(seeds) > 1:
            pool = EvalWorkerPool(
                n_workers=min(eval_workers, len(seeds)),
                config_path=None,
                eval_mode=True,
                allow_official_seeds=bool(args.official_seeds),
                obs_mode=args.obs_mode,
                honest_privileged_xy=bool(args.honest_privileged_xy),
            )
            par_kwargs = {"eval_workers": eval_workers, "eval_pool": pool, "policy_path": policy_path}
        eval_fn: Callable[..., Any] = (
            functools.partial(evaluate_policy_on_seeds, **par_kwargs) if par_kwargs else evaluate_policy_on_seeds
        )

        if run_dev_gates:
            clean_summary: Optional[Dict[str, Any]] = None
            if 0 in gate_set:
                gate_results.append(
                    G.gate0_authenticity(
                        environment,
                        seeds,
                        eval_fn,
                        eval_workers=eval_workers if par_kwargs else 1,
                        eval_pool=pool,
                    )
                )
            if 1 in gate_set:
                gate_results.append(G.gate1_portability(policy_path, environment))
            if 2 in gate_set:
                g2, s2, r2 = G.gate2_performance(model, environment, seeds, eval_fn)
                gate_results.append(g2)
                summaries.update(s2)
                all_rows.extend(r2)
                clean_summary = s2["clean"]
            if 3 in gate_set:
                g3, s3, r3 = G.gate3_recovery(model, environment, eval_fn)
                gate_results.append(g3)
                summaries["gate3_recovery"] = s3
                all_rows.extend(r3)
            if 4 in gate_set:
                # EGL loopback stays strictly sequential inside gate4; only Rigid-q5 uses the pool.
                g4, s4, r4 = G.gate4_loopback(model, environment, seeds, eval_fn, clean_summary)
                gate_results.append(g4)
                summaries.update(s4)
                all_rows.extend(r4)
        else:
            mode_map = {
                "clean": [("clean", DRConfig.clean())],
                "std_stress": [("std_stress", DRConfig.eval_standard_stress())],
                "hard_stress": [("hard_stress", DRConfig.eval_hard_stress())],
                "dual": [
                    ("clean", DRConfig.clean()),
                    ("std_stress", DRConfig.eval_standard_stress()),
                ],
                "all": [
                    ("clean", DRConfig.clean()),
                    ("std_stress", DRConfig.eval_standard_stress()),
                    ("hard_stress", DRConfig.eval_hard_stress()),
                ],
            }
            chosen = [("official_clean", DRConfig.clean())] if args.official_seeds else mode_map[args.mode]
            for mname, drc in chosen:
                sm, rm = eval_fn(
                    model=model, environment=environment, seeds=seeds, mode_name=mname, dr_config=drc, **rec_kwargs
                )
                summaries[mname] = sm
                all_rows.extend(rm)
            if args.official_seeds:
                gate_results.append(G.gate5_official(summaries["official_clean"], all_rows))

        print(
            f"Policy: {policy_path}"
            + (f" | obs_mode={args.obs_mode}" if args.obs_mode != "actor_66d" else "")
            + (" | honest_privileged_xy=True" if args.honest_privileged_xy else "")
        )
        print_summary(summaries)
        G.print_gate_report(gate_results)
        if args.official_seeds:
            out_subdir = "evaluation_official"
        elif args.obs_mode == "privileged" and args.honest_privileged_xy:
            out_subdir = "evaluation_teacher_honest_xy"
        elif args.obs_mode == "privileged":
            out_subdir = "evaluation_teacher"
        elif args.obs_mode == "privileged_honest":
            out_subdir = "evaluation_teacher_honest"
        else:
            out_subdir = "evaluation_final"
        p_stat = policy_path.stat()
        write_evaluation(
            summaries,
            all_rows,
            run_directory / out_subdir,
            gates=[g.to_dict() for g in gate_results] if gate_results else None,
            meta={
                "policy_path": str(policy_path),
                "policy_size": int(p_stat.st_size),
                "policy_mtime": float(p_stat.st_mtime),
                "model_tag": "explicit" if args.policy else args.model,
                "mode": None if gate_set else args.mode,
                "gates": sorted(gate_set) if gate_set else None,
                "seeds": [int(seeds[0]), int(seeds[-1])] if seeds else None,
                "obs_mode": args.obs_mode,
                "honest_privileged_xy": bool(args.honest_privileged_xy),
                "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
    finally:
        if pool is not None:
            pool.close()
        if recorder is not None:
            recorder.close()
        environment.close()
    return 0 if all(g.passed is True for g in gate_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
