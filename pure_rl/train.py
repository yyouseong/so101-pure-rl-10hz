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
from .reward import REWARD_VERSION
from .env import DRConfig, PureRLPickPlace20HzEnv, load_config
from .gates import PASS_FRAC
from .evaluate import EvalWorkerPool, evaluate_policy_on_seeds
from .observation import OBS_MODES, expected_version_for_obs_mode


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


def _make_worker(
    config_path: str | None,
    seed_offset: int,
    obs_mode: str = "actor",
) -> Callable[[], PureRLPickPlace20HzEnv]:
    def _init() -> PureRLPickPlace20HzEnv:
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
        help="actor (deployable 57D) or privileged (76D teacher; DAgger-only, never deployable).",
    )
    parser.add_argument(
        "--init-ent-coef",
        type=float,
        default=None,
        help="Initial value of the auto entropy coefficient (ent_coef='auto_<v>').",
    )
    parser.add_argument(
        "--target-entropy",
        type=float,
        default=None,
        help="SAC target entropy. Default: config training.target_entropy.",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-early-stop", action="store_true")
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
    if args.target_entropy is not None and not math.isfinite(args.target_entropy):
        parser.error("--target-entropy must be a finite float")
    if args.run_name and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a directory name")
    config = load_config(args.config)
    training = config["training"]
    obs_mode = str(args.obs_mode)
    env_version = expected_version_for_obs_mode(obs_mode)

    total_steps = int(args.steps or training["total_timesteps"])
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = str(args.device or training.get("device", "auto"))
    n_envs = int(args.n_envs if args.n_envs is not None else training.get("n_envs", 48))
    threads = int(args.threads if args.threads is not None else training.get("threads", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else training["batch_size"])
    learning_rate = float(args.lr if args.lr is not None else training.get("learning_rate", 3e-4))
    eval_workers = int(args.eval_workers if args.eval_workers is not None else training.get("eval_workers", 1))
    # Week11 uses one gradient step per transition with one environment.
    gradient_steps = args.gradient_steps or n_envs * int(training["gradient_steps"])
    learning_starts = int(training["learning_starts"])
    target_entropy_raw = training.get("target_entropy", "auto")
    target_entropy: Any = target_entropy_raw if str(target_entropy_raw) == "auto" else float(target_entropy_raw)
    if args.target_entropy is not None:
        target_entropy = float(args.target_entropy)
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

    train_seed_base = int(training.get("train_seed_base", 20000)) + (seed % 1000) * 64
    assert train_seed_base >= 20000, "Training seeds must be >= 20000 (Seed 0..9 sealed)"

    val_lo, val_hi = training.get("validation_seeds", [100, 130])
    val_seeds = list(range(int(val_lo), int(val_hi)))
    assert len(val_seeds) > 0 and all(s >= 100 for s in val_seeds), "Seed 0..9 forbidden in validation"

    (run_directory / "run_config.yaml").write_text(
        yaml.safe_dump(
            {
                "environment_version": env_version,
                "task": config["task"],
                "reward_version": REWARD_VERSION,
                "training": training,
                "effective": {
                    "total_timesteps": total_steps,
                    "seed": seed,
                    "train_seed_base": train_seed_base,
                    "device": device,
                    "n_envs": n_envs,
                    "gradient_steps": gradient_steps,
                    "utd_ratio": gradient_steps / max(1, n_envs),
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "lr_override": args.lr is not None,
                    "eval_workers": eval_workers,
                    "obs_mode": obs_mode,
                    "environment_version": env_version,
                    "init_ent_coef": None if args.init_ent_coef is None else float(args.init_ent_coef),
                    "target_entropy": target_entropy if isinstance(target_entropy, float) else str(target_entropy),
                    "target_entropy_override": args.target_entropy is not None,
                    "gamma": effective_gamma,
                    "threads": threads,
                    "early_stop": not args.no_early_stop,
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
    )
    if n_envs == 1:
        raw_env = PureRLPickPlace20HzEnv(
            config_path=args.config,
            eval_mode=False,
            seed_offset=train_seed_base,
            obs_mode=obs_mode,
        )
        environment: Any = Monitor(
            raw_env,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )
    else:
        fns = [
            _make_worker(args.config, train_seed_base + rank * 1000, obs_mode)
            for rank in range(n_envs)
        ]
        vec_raw = SubprocVecEnv(fns)
        vec_raw.seed(train_seed_base)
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
        def __init__(self) -> None:
            super().__init__()
            self.val_interval = max(1, int(training.get("validation_interval", 25000)))
            self._last_step = 0
            self.best_score: tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
            self.best_step: int | None = None
            self.stopped_early = False
            self.stop_step: int | None = None
            self.excluded_validation_seconds = 0.0
            self.early_stop_enabled = not args.no_early_stop
            self.csv_path = run_directory / "evaluations" / "history.csv"
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [
                        "timesteps",
                        "clean_success",
                        "clean_collision",
                        "clean_margin_mm",
                        "clean_max_stage",
                        "clean_lift_rate",
                        "stress_success",
                        "stress_collision",
                        "stress_margin_mm",
                        "stress_max_stage",
                        "stress_lift_rate",
                        "score_0",
                        "score_2",
                        "saved_best",
                    ]
                )

        def _on_training_start(self) -> None:
            self._last_step = self.num_timesteps

        def run_validation(self) -> bool:
            t0 = time.monotonic()
            pool = eval_pool
            par: Dict[str, Any] = {}
            tmp_zip = run_directory / "evaluations" / "_val_tmp.zip"
            try:
                if pool is not None:
                    # Workers reload the CPU policy once per [VAL] (cache key: path, mtime_ns, size).
                    self.model.save(str(tmp_zip))
                    par = {"eval_workers": eval_workers, "eval_pool": pool, "policy_path": tmp_zip}
                c_res, _ = evaluate_policy_on_seeds(
                    model=self.model,
                    environment=evaluation_environment,
                    seeds=val_seeds,
                    mode_name="clean",
                    dr_config=DRConfig.clean(),
                    **par,
                )
                s_res, _ = evaluate_policy_on_seeds(
                    model=self.model,
                    environment=evaluation_environment,
                    seeds=val_seeds,
                    mode_name="latency",
                    dr_config=DRConfig.latency(),
                    **par,
                )
            finally:
                if pool is not None:
                    tmp_zip.unlink(missing_ok=True)
            score = _compute_validation_score(c_res, s_res)
            improved = score > self.best_score
            if improved:
                self.best_score = score
                self.best_step = int(self.num_timesteps)
                self.model.save(str(run_directory / "policy_best"))

            with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [
                        int(self.num_timesteps),
                        c_res["success_rate"],
                        c_res["collision_rate"],
                        c_res["mean_margin_mm"],
                        c_res["mean_max_stage"],
                        c_res["lift_rate"],
                        s_res["success_rate"],
                        s_res["collision_rate"],
                        s_res["mean_margin_mm"],
                        s_res["mean_max_stage"],
                        s_res["lift_rate"],
                        score[0],
                        score[2],
                        int(improved),
                    ]
                )

            for tag, res in (("clean", c_res), ("stress", s_res)):
                self.logger.record(f"eval/{tag}_success", float(res["success_rate"]))
                self.logger.record(f"eval/{tag}_collision", float(res["collision_rate"]))
                self.logger.record(f"eval/{tag}_margin_mm", float(res["mean_margin_mm"]))
                self.logger.record(f"eval/{tag}_max_stage", float(res["mean_max_stage"]))
                self.logger.record(f"eval/{tag}_lift_rate", float(res["lift_rate"]))
                self.logger.record(f"eval/{tag}_rms_da", float(res["mean_rms_da"]))
            self.logger.record("eval/score_0", float(score[0]))
            self.logger.record("eval/score_2", float(score[2]))
            self.logger.dump(int(self.num_timesteps))

            dt_val = time.monotonic() - t0
            self.excluded_validation_seconds += dt_val
            print(
                f"  [VAL @{self.num_timesteps:7d}] "
                f"Clean={100*c_res['success_rate']:5.1f}% col={100*c_res['collision_rate']:4.1f}% "
                f"M={c_res['mean_margin_mm']:+5.2f} stg={c_res['mean_max_stage']:.2f} lift={100*c_res['lift_rate']:4.1f}% | "
                f"Latency={100*s_res['success_rate']:5.1f}% col={100*s_res['collision_rate']:4.1f}% "
                f"M={s_res['mean_margin_mm']:+5.2f} stg={s_res['mean_max_stage']:.2f} lift={100*s_res['lift_rate']:4.1f}% | "
                f"score={score} ({dt_val:.1f}s){' *NEW BEST*' if improved else ''}",
                flush=True,
            )

            # Stop on a validation plateau once both modes reach the PDF's full-credit band.
            should_stop = self.early_stop_enabled and not improved and all(
                result["success_rate"] >= PASS_FRAC and result["collision_rate"] == 0.0
                for result in (c_res, s_res)
            )
            if should_stop:
                self.stopped_early = True
                self.stop_step = int(self.num_timesteps)
                self.model.save(str(run_directory / "policy_converged"))
                print(f"  [EARLY STOP] Converged at {self.num_timesteps} steps!", flush=True)
                return False
            return True

        def _on_step(self) -> bool:
            if self.num_timesteps - self._last_step < self.val_interval:
                return True
            self._last_step = self.num_timesteps
            return self.run_validation()

    # Standard SB3 SAC("MlpPolicy", ...) — Week 11 5-API pattern
    model = SAC(
        "MlpPolicy",
        environment,
        learning_rate=learning_rate,
        buffer_size=int(training["buffer_size"]),
        learning_starts=learning_starts,
        batch_size=batch_size,
        gamma=effective_gamma,
        tau=float(training["tau"]),
        ent_coef=ent_coef_cfg,
        target_entropy=target_entropy,
        train_freq=int(training["train_freq"]),
        gradient_steps=gradient_steps,
        policy_kwargs={"net_arch": net_arch},
        tensorboard_log=str(tensorboard),
        seed=seed,
        device=device,
        verbose=1,
    )
    model.environment_version = env_version
    # Ensure worker seeds stay >= 20000 after SAC(seed=...) (Seed 0..9 sealed).
    model.get_env().seed(train_seed_base)

    validation_callback = ValidationCallback()
    callbacks = CallbackList([
        StageMonitorCallback(),
        ProgressCallback(),
        validation_callback,
        PeriodicCheckpointCallback(int(training["checkpoint_frequency"]), checkpoints),
    ])

    if eval_workers > 1:
        eval_pool = EvalWorkerPool(
            n_workers=min(eval_workers, len(val_seeds)),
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
            f"obs_mode={obs_mode} | val_workers={eval_workers}",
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
            "stopped_early": validation_callback.stopped_early,
            "stop_step": validation_callback.stop_step,
            "best_step": validation_callback.best_step,
            "best_score": list(validation_callback.best_score) if validation_callback.best_step is not None else None,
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
