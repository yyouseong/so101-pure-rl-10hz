"""Train a standard SB3 SAC policy from ready with camera and joint-state latency."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
import yaml

from . import PROJECT_ROOT
from .reward import configured_reward_version
from .env import DRConfig, PureRLPickPlace20HzEnv, load_config
from .evaluate import DEV_SEEDS, EvalWorkerPool, evaluate_policy_on_seeds
from .observation import OBS_MODES, expected_version_for_obs_mode

TRAIN_SEED_MIN = 20000  # Redesign plan E4, first training seed
GO_NO_GO_STEP = 1_000_000  # Redesign plan E2, teacher lift review
GO_NO_GO_LIFT_RATE = 0.10  # Redesign plan E2, minimum lift rate for the review


def _format_seconds(seconds: float) -> str:
    minutes, seconds_int = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours}h {minutes:02d}m {seconds_int:02d}s"
        if hours
        else f"{minutes}m {seconds_int:02d}s"
    )


def _compute_validation_score(clean: Dict[str, Any], latency: Dict[str, Any]) -> tuple[float, float, float]:
    """Prefer lower collision rate, higher success, then progress through the task."""
    return (
        -sum(float(result["collision_rate"]) for result in (clean, latency)),
        sum(float(result["success_rate"]) for result in (clean, latency)),
        sum(float(result["mean_max_stage"]) for result in (clean, latency)),
    )


def _worker_core(seed_offset: int) -> int | None:
    """One fixed core per training env worker, or None where affinity is unavailable.

    The workers sleep while the learner runs its gradient steps. Unpinned, the scheduler wakes
    them on other cores with cold caches, which doubled the vector step time (7 -> 17 ms for 12
    workers on the 128-core server). Training seeds are n_envs apart, so concurrent runs map to
    disjoint core blocks.
    """
    if not hasattr(os, "sched_setaffinity"):
        return None
    cores = sorted(os.sched_getaffinity(0))
    return cores[seed_offset % len(cores)]


def _parse_cores(spec: str) -> set[int]:
    """'40-47' / '12,13,20-23' -> core set."""
    cores: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        cores.update(range(int(lo), int(hi or lo) + 1))
    return cores


def _pin_process(cores: set[int]) -> None:
    """Pin every thread of this process; threads started later (the torch pool) inherit it from the main thread."""
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cores)


def _make_worker(
    config_path: str | None,
    seed_offset: int,
    obs_mode: str = "actor",
    pin_core: int | None = None,
) -> Callable[[], PureRLPickPlace20HzEnv]:
    def _init() -> PureRLPickPlace20HzEnv:
        if pin_core is not None:
            os.sched_setaffinity(0, {pin_core})
        return PureRLPickPlace20HzEnv(
            config_path=config_path,
            eval_mode=False,
            seed_offset=seed_offset,
            obs_mode=obs_mode,
        )

    return _init


def main() -> None:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    parser = argparse.ArgumentParser(description="Train Week-11-style standard SB3 SAC for 20 Hz 6-DOF Pick-and-Place.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: pure_rl/config.yaml)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--steps", type=int, default=None, help="Timesteps for THIS learn() call")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--val-offset", type=int, metavar="STEPS",
                        help="First validation target in env steps (default: one validation interval).")
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=None,
        help="Gradient steps per vector step (default: one per collected transition).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override (default: config)")
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=None,
        help="[VAL] spawn-context worker processes (default: config training.eval_workers; 1 = sequential)",
    )
    parser.add_argument(
        "--obs-mode",
        choices=OBS_MODES,
        default="actor",
        help="actor (deployable 57D) or privileged (85D teacher; DAgger-only, never deployable).",
    )
    parser.add_argument(
        "--init-ent-coef",
        type=float,
        default=None,
        help="Initial value of the auto entropy coefficient (ent_coef='auto_<v>').",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--core-offset", type=int, default=0,
                        help="Shift the pinned env-worker cores (seed + rank + offset); the seeds stay the same")
    parser.add_argument("--learner-cores", default=None,
                        help="Pin the learner (main process) to these cores after the env workers have picked theirs, "
                             "e.g. 40-47 or 12,13,14,15. Use physical cores outside the workers' (EPYC server: 8 threads "
                             "on 8 physical cores 5.7 ms/update vs 9.8 ms unpinned). Validation workers inherit them.")
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.n_envs is not None and args.n_envs <= 0:
        parser.error("--n-envs must be positive")
    if args.gradient_steps is not None and args.gradient_steps <= 0:
        parser.error("--gradient-steps must be positive")
    if args.threads is not None and args.threads <= 0:
        parser.error("--threads must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.lr is not None and not (math.isfinite(args.lr) and args.lr > 0.0):
        parser.error("--lr must be a positive finite float")
    if args.eval_workers is not None and args.eval_workers <= 0:
        parser.error("--eval-workers must be positive")
    if args.init_ent_coef is not None and not (math.isfinite(args.init_ent_coef) and args.init_ent_coef > 0.0):
        parser.error("--init-ent-coef must be a positive finite float")
    if args.run_name and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a directory name")
    config = load_config(args.config)
    try:
        reward_version = configured_reward_version(config)
    except ValueError as exc:
        parser.error(str(exc))
    training = config["training"]
    obs_mode = str(args.obs_mode)
    env_version = expected_version_for_obs_mode(obs_mode, reward_version)

    total_steps = int(args.steps or training["total_timesteps"])
    # pbt5 (user decision 2026-12-09): training.early_stop false trains every step even after a 30/30 validation.
    early_stop = bool(training.get("early_stop", True))
    seed = int(training["seed"] if args.seed is None else args.seed)
    if seed < TRAIN_SEED_MIN:
        parser.error(f"training seeds must be >= {TRAIN_SEED_MIN}")
    val_interval = int(training["validation_interval"])
    val_offset = val_interval if args.val_offset is None else args.val_offset
    if val_interval <= 0 or val_offset <= 0:
        parser.error("validation interval and --val-offset must be positive")
    device = str(args.device or training.get("device", "auto"))
    n_envs = int(args.n_envs if args.n_envs is not None else training["n_envs"])
    threads = int(args.threads if args.threads is not None else training.get("threads", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else training["batch_size"])
    learning_rate = float(args.lr if args.lr is not None else training["learning_rate"])
    eval_workers = int(args.eval_workers if args.eval_workers is not None else training["eval_workers"])
    # Week11 uses one gradient step per transition with one environment.
    gradient_steps = args.gradient_steps or n_envs
    learning_starts = int(training["learning_starts"])
    ent_coef_cfg: Any = training["ent_coef"]
    if args.init_ent_coef is not None:
        ent_coef_cfg = (
            f"auto_{float(args.init_ent_coef)}"
            if str(ent_coef_cfg).startswith("auto")
            else float(args.init_ent_coef)
        )
    effective_gamma = float(training["gamma"])  # Same discount as the environment reward
    net_arch = [int(size) for size in training["network_architecture"]]

    torch.set_num_threads(threads)

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = PROJECT_ROOT / "outputs"
    run_directory = output_root / run_name
    if run_directory.exists():
        raise FileExistsError(f"Run already exists: {run_directory}")
    run_directory.mkdir(parents=True)
    checkpoints = run_directory / "checkpoints"
    tensorboard = run_directory / "tensorboard"
    checkpoints.mkdir()
    tensorboard.mkdir()

    (run_directory / "run_config.yaml").write_text(
        yaml.safe_dump(
            {
                "environment_version": env_version,
                "task": config["task"],
                "reward_version": reward_version,
                "training": training,
                "effective": {
                    "total_timesteps": total_steps,
                    "buffer_size": total_steps,  # week11 config.yaml buffer size / training steps = 1
                    "seed": seed,
                    "device": device,
                    "n_envs": n_envs,
                    "gradient_steps": gradient_steps,
                    "utd_ratio": gradient_steps / max(1, n_envs),
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "lr_override": args.lr is not None,
                    "eval_workers": eval_workers,
                    "val_offset": val_offset,
                    "obs_mode": obs_mode,
                    "environment_version": env_version,
                    "init_ent_coef": None if args.init_ent_coef is None else float(args.init_ent_coef),
                    "gamma": effective_gamma,
                    "threads": threads,
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    info_keywords = (
        "is_success",
        "is_success_rule",
        "failure_reason",
        "reset_stage",
        "max_stage_reached",
        "reached_grasp",
        "reached_lift",
        "reached_place",
        "reached_release",
        "floor_touch_steps",
        "max_floor_run",
    )
    if n_envs == 1:
        raw_env = PureRLPickPlace20HzEnv(
            config_path=args.config,
            eval_mode=False,
            seed_offset=seed,
            obs_mode=obs_mode,
        )
        environment: Any = Monitor(
            raw_env,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )
    else:
        pin = bool(training.get("pin_env_workers", False))
        fns = [
            _make_worker(args.config, seed + rank, obs_mode, _worker_core(seed + rank + args.core_offset) if pin else None)
            for rank in range(n_envs)
        ]
        # fork: workers share the already imported torch pages instead of importing torch again
        # (about 500 MB per worker with SB3's default forkserver). Nothing has touched CUDA or a
        # torch thread pool yet, and the main process holds no MuJoCo model at this point.
        vec_raw = SubprocVecEnv(fns, start_method="fork")
        if args.learner_cores:
            learner = _parse_cores(args.learner_cores)
            workers = {c for c in (_worker_core(seed + rank + args.core_offset) for rank in range(n_envs)) if c is not None} if pin else set()
            if learner & workers:
                print(f"WARNING: learner cores {sorted(learner & workers)} are also env-worker cores", flush=True)
            _pin_process(learner)
            print(f"Learner pinned to cores {sorted(learner)} (env workers: {sorted(workers) or 'unpinned'})", flush=True)
        environment = VecMonitor(
            vec_raw,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )

    evaluation_environment = PureRLPickPlace20HzEnv(
        config_path=args.config,
        eval_mode=True,
        obs_mode=obs_mode,
    )
    assert evaluation_environment.environment_version == env_version

    eval_pool: Optional[EvalWorkerPool] = None

    class StageMonitorCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.completed = deque(maxlen=100)  # Existing TensorBoard reporting window

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.completed.append(info)
            if self.completed and any(self.locals["dones"]):
                self.logger.record("stage/max_stage_mean", float(np.mean([
                    info["max_stage_reached"] for info in self.completed
                ])))
                for name, key in (
                    ("grasp", "reached_grasp"), ("lift", "reached_lift"), ("place", "reached_place"),
                    ("release", "reached_release"), ("success", "is_success"),
                ):
                    self.logger.record(f"stage/{name}_rate", float(np.mean([
                        info[key] for info in self.completed
                    ])))
                # Episode diagnostics (env.py episode_*): peak cube height while grasped, robot floor drag, and the
                # per-episode sum of each reward term, so a collapse like pbt7's shows in the log, not only in probes.
                done_infos = [info for info in self.completed if "episode_terms" in info]
                if done_infos:
                    heights = [info["episode_h_peak_mm"] for info in done_infos]
                    self.logger.record("episode/h_peak_mm_mean", float(np.mean(heights)))
                    self.logger.record("episode/h_peak_ge40_rate", float(np.mean([h >= 40.0 for h in heights])))
                    self.logger.record("episode/drag_mm_mean", float(np.mean([info["episode_drag_mm"] for info in done_infos])))
                    for key in sorted({k for info in done_infos for k in info["episode_terms"]}):
                        self.logger.record(f"episode/r_{key}", float(np.mean([
                            info["episode_terms"].get(key, 0.0) for info in done_infos
                        ])))
            return True

    class ProgressCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.started = time.monotonic()
            cfg_interval = int(training.get("progress_interval", 10000))
            self.interval = max(1, min(cfg_interval, max(1000, total_steps // 2)))
            self._last_step = 0

        def _on_training_start(self) -> None:
            self.started = time.monotonic()
            self._last_step = self.num_timesteps

        def _on_step(self) -> bool:
            done = int(self.num_timesteps)
            if self.num_timesteps - self._last_step < self.interval and done < total_steps:
                return True
            self._last_step = self.num_timesteps
            elapsed = time.monotonic() - self.started
            rate = done / max(elapsed, 1.0e-9)
            eta = max(0.0, (total_steps - done) / max(rate, 1.0e-9))
            print(
                f"Progress {done}/{total_steps} "
                f"({100.0 * done / total_steps:5.1f}%) | "
                f"fps={rate:.0f} | elapsed {_format_seconds(elapsed)} | ETA {_format_seconds(eta)}",
                flush=True,
            )
            return True

    class PeriodicCheckpointCallback(BaseCallback):
        """Checkpoint every ``interval`` env timesteps (delta-based; safe for any ``n_envs``)."""

        def __init__(self, interval: int, save_dir: Path, prefix: str = "sac_pick_place") -> None:
            super().__init__()
            self.interval = max(1, int(interval))
            self.save_dir = save_dir
            self.prefix = prefix
            self._last_step = 0

        def _on_training_start(self) -> None:
            self._last_step = self.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps - self._last_step >= self.interval:
                self._last_step = self.num_timesteps
                self.model.save(str(self.save_dir / f"{self.prefix}_{self.num_timesteps}_steps"))
            return True

    class ValidationCallback(BaseCallback):
        modes = {"clean": DRConfig.clean(), "latency": DRConfig.latency()}
        metrics = {
            "success": "success_rate",
            "lift_rate": "lift_rate",
            "collision": "collision_rate",
            "robot_floor_rate": "robot_floor_rate",
            "grasp_rate": "grasp_rate",
            "enclosed_grasp_rate": "enclosed_grasp_rate",
            "same_sample_enclosed_grasp_rate": "same_sample_enclosed_grasp_rate",
            "airborne_grasp_rate": "airborne_grasp_rate",
            "peak_airborne_grasp_frac": "mean_peak_airborne_grasp_frac",
            "both_jaw_substep_frac": "mean_both_jaw_substep_frac",
            "grasp_depth_m": "mean_grasp_depth_m",
            "release_displacement_m": "mean_release_displacement_m",
            "margin_mm": "mean_margin_mm",
            "max_stage": "mean_max_stage",
            "rms_da": "mean_rms_da",
        }

        def __init__(self) -> None:
            super().__init__()
            self.next_validation = val_offset
            self.go_no_go_pending = True
            self.best_score: tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
            self.best_step: int | None = None
            self.best_lift_score: tuple[float, ...] | None = None
            self.best_lift_step: int | None = None
            self.stop_step: int | None = None
            self.excluded_validation_seconds = 0.0
            self.csv_path = run_directory / "evaluations" / "history.csv"
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([
                    "timesteps", "validation_target", "go_no_go_check",
                    *(f"{mode}_{metric}" for mode in self.modes for metric in self.metrics),
                    "saved_best", "saved_best_lift",
                ])

        def run_validation(self, target: int, go_no_go: bool) -> bool:
            t0 = time.monotonic()
            tmp_zip = self.csv_path.with_name("_val_tmp.zip")
            parallel = {}
            try:
                if eval_pool is not None:
                    # The workers share the same policy snapshot across both conditions.
                    self.model.save(str(tmp_zip))
                    parallel = {"eval_workers": eval_workers, "eval_pool": eval_pool, "policy_path": tmp_zip}
                results = {
                    mode: evaluate_policy_on_seeds(
                        model=self.model, environment=evaluation_environment, seeds=DEV_SEEDS,
                        mode_name=mode, dr_config=dr_config, **parallel,
                    )[0]
                    for mode, dr_config in self.modes.items()
                }
            finally:
                tmp_zip.unlink(missing_ok=True)
                # The spawn workers (about 500 MB each) idle ~85 % of the run between validations; release them.
                # The pool respawns on the next validation (a few seconds); results do not depend on the pool.
                if eval_pool is not None and bool(training.get("release_eval_workers", True)):
                    eval_pool.close()

            score = _compute_validation_score(results["clean"], results["latency"])
            improved = score > self.best_score
            if improved:
                self.best_score = score
                self.best_step = self.num_timesteps
                self.model.save(str(run_directory / "policy_best"))

            # Keep the exact evaluated teacher with the strongest lift signal for diagnosis.
            # A collision-free model can win policy_best before any policy has learned the task.
            saved_best_lift = False
            if obs_mode == "privileged":
                lift_rates = [float(result["lift_rate"]) for result in results.values()]
                total_lift = sum(lift_rates)
                lift_score = (min(lift_rates), total_lift, *score)
                if total_lift > 0 and (self.best_lift_score is None or lift_score > self.best_lift_score):
                    self.model.save(str(run_directory / "policy_best_lift"))
                    self.best_lift_score = lift_score
                    self.best_lift_step = self.num_timesteps
                    saved_best_lift = True

            values = []
            descriptions = []
            for mode, result in results.items():
                for name, key in self.metrics.items():
                    value = result[key]
                    values.append(value)
                    if value is not None:
                        self.logger.record(f"eval/{mode}_{name}", value)
                descriptions.append(
                    f"{mode} success={result['successes']}/{result['episodes']} "
                    f"lift={result['lift_rate']:.1%} collision={result['collision_rate']:.1%}"
                )
            with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([
                    self.num_timesteps, target, int(go_no_go), *values, int(improved), int(saved_best_lift),
                ])
            self.logger.dump(self.num_timesteps)

            elapsed = time.monotonic() - t0
            self.excluded_validation_seconds += elapsed
            print(f"  [VAL @{self.num_timesteps} target={target}] {' | '.join(descriptions)} ({elapsed:.1f}s)",
                  flush=True)
            if go_no_go and any(result["lift_rate"] < GO_NO_GO_LIFT_RATE for result in results.values()):
                flag = (f"[GO/NO-GO @{self.num_timesteps}] lift below {GO_NO_GO_LIFT_RATE:.0%}: "
                        f"{' | '.join(descriptions)}")
                self.csv_path.with_name("go_no_go.flag").write_text(flag + "\n", encoding="utf-8")
                print(f"  {flag}", flush=True)

            if early_stop and all(result["successes"] == result["episodes"] == len(DEV_SEEDS) for result in results.values()):
                self.stop_step = self.num_timesteps
                self.model.save(str(run_directory / "policy_converged"))
                print(f"  [EARLY STOP] Both conditions passed {len(DEV_SEEDS)}/{len(DEV_SEEDS)}.", flush=True)
                return False
            return True

        def _on_step(self) -> bool:
            scheduled = self.num_timesteps >= self.next_validation
            go_no_go = self.go_no_go_pending and self.num_timesteps >= GO_NO_GO_STEP
            if not (scheduled or go_no_go):
                return True
            target = self.next_validation if scheduled else GO_NO_GO_STEP
            if scheduled:
                # Anchor future validations to the requested targets, even when vector steps overshoot.
                passed_intervals = (self.num_timesteps - self.next_validation) // val_interval
                self.next_validation += (passed_intervals + 1) * val_interval
            if go_no_go:
                self.go_no_go_pending = False
            return self.run_validation(target, go_no_go)

    # Standard SB3 SAC("MlpPolicy", ...) — Week 11 5-API pattern
    model = SAC(
        "MlpPolicy",
        environment,
        learning_rate=learning_rate,
        buffer_size=total_steps,  # week11 config.yaml, one slot per training step
        learning_starts=learning_starts,
        batch_size=batch_size,
        gamma=effective_gamma,
        tau=float(training["tau"]),
        ent_coef=ent_coef_cfg,
        # pbt11: optional target entropy (SB3 default -action_dim)
        **({"target_entropy": float(training["target_entropy"])} if training.get("target_entropy") is not None else {}),
        train_freq=int(training["train_freq"]),
        gradient_steps=gradient_steps,
        policy_kwargs={"net_arch": net_arch},
        # pbt1: generalized state-dependent exploration (Raffin et al. 2022), off unless configured.
        use_sde=bool(training.get("use_sde", False)),
        sde_sample_freq=int(training.get("sde_sample_freq", -1)),
        tensorboard_log=str(tensorboard),
        seed=seed,
        device=device,
        verbose=1,
    )
    model.environment_version = env_version

    validation_callback = ValidationCallback()
    callbacks = CallbackList([
        StageMonitorCallback(),
        ProgressCallback(),
        validation_callback,
        PeriodicCheckpointCallback(int(training["checkpoint_frequency"]), checkpoints),
    ])

    if eval_workers > 1:
        eval_pool = EvalWorkerPool(
            n_workers=min(eval_workers, len(DEV_SEEDS)),
            config_path=args.config,
            eval_mode=True,
            allow_official_seeds=False,
            obs_mode=obs_mode,
        )

    started = time.monotonic()
    try:
        print(
            f"Run: {run_name} | Device: {model.device} | n_envs={n_envs} | "
            f"steps={total_steps} | batch={batch_size} | grad_steps={gradient_steps} "
            f"(UTD={gradient_steps / max(1, n_envs):.2f}) | lr={learning_rate:g} | "
            f"obs_mode={obs_mode} | val_workers={eval_workers} | val_offset={val_offset}",
            flush=True,
        )
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            log_interval=int(training["log_interval"]),
            tb_log_name="sac_pick_place",
        )
        model.save(str(run_directory / "policy_final"))
        (output_root / "latest_run.txt").write_text(run_name, encoding="utf-8")
        elapsed = time.monotonic() - started
        pure_training_seconds = max(elapsed - validation_callback.excluded_validation_seconds, 0.0)
        metrics = {
            "run_name": run_name,
            "environment_version": env_version,
            "total_timesteps": total_steps,
            "steps_completed": int(model.num_timesteps),
            "training_seconds": elapsed,
            "pure_training_seconds": pure_training_seconds,
            "validation_seconds": validation_callback.excluded_validation_seconds,
            "steps_per_second": int(model.num_timesteps) / max(elapsed, 1.0e-9),
            "gradient_updates": int(model._n_updates),
            "stopped_early": validation_callback.stop_step is not None,
            "stop_step": validation_callback.stop_step,
            "best_step": validation_callback.best_step,
            "best_score": list(validation_callback.best_score) if validation_callback.best_step is not None else None,
            "best_lift_step": validation_callback.best_lift_step,
            "obs_mode": obs_mode,
            "eval_workers": eval_workers,
            "gamma": float(model.gamma),
            "policy_best": (
                str(run_directory / "policy_best.zip")
                if (run_directory / "policy_best.zip").is_file()
                else None
            ),
            "policy_final": str(run_directory / "policy_final.zip"),
        }
        (run_directory / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if (run_directory / "policy_best.zip").is_file():
            print(f"Saved: {run_directory / 'policy_best.zip'}", flush=True)
        print(f"Saved: {run_directory / 'policy_final.zip'}", flush=True)
        print(f"Training time: {_format_seconds(elapsed)} | updates={metrics['gradient_updates']}", flush=True)
    finally:
        if eval_pool is not None:
            eval_pool.close()
        environment.close()
        evaluation_environment.close()


if __name__ == "__main__":
    main()
