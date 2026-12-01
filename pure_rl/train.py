"""Train and save the 10 Hz 6-DOF Pick-and-Place pure-RL SAC policy (Week 11 train.py style).

Uses 100% standard Stable-Baselines3 ``SAC("MlpPolicy", ...)`` with no demos, no BC warmstart,
and no custom policy/algorithm subclasses. Exploration across the 9-step pick-and-place chain
is driven by the environment-internal Mixed-Stage Reverse Reset curriculum + gradual DR ramp.
"""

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
from typing import Any, Callable, Dict

import numpy as np
import yaml

from . import PROJECT_ROOT
from .env import DRConfig, PureRLPickPlace10HzEnv, compute_curriculum_schedule, load_config
from .evaluate import evaluate_policy_on_seeds


def _format_seconds(seconds: float) -> str:
    minutes, seconds_int = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours}h {minutes:02d}m {seconds_int:02d}s"
        if hours
        else f"{minutes}m {seconds_int:02d}s"
    )


def _compute_validation_score(c: Dict[str, Any], s: Dict[str, Any]) -> tuple[float, float, float]:
    c_succ, s_succ = float(c["success_rate"]), float(s["success_rate"])
    c_col, s_col = float(c["collision_rate"]), float(s["collision_rate"])
    return (
        round(c_succ + s_succ - 2.0 * (c_col + s_col), 4),
        round(-(c_col + s_col), 4),
        round(
            0.5 * (float(c["mean_margin_mm"]) + float(s["mean_margin_mm"]))
            - 0.1 * (float(c["mean_yaw_dev_deg"]) + float(s["mean_yaw_dev_deg"]))
            - 2.0 * (float(c["mean_rms_da"]) + float(s["mean_rms_da"])),
            3,
        ),
    )


def _make_worker(config_path: str | None, seed_offset: int, curriculum_enabled: bool) -> Callable[[], PureRLPickPlace10HzEnv]:
    def _init() -> PureRLPickPlace10HzEnv:
        return PureRLPickPlace10HzEnv(
            config_path=config_path,
            eval_mode=False,
            curriculum_enabled=curriculum_enabled,
            seed_offset=seed_offset,
        )

    return _init


def main() -> None:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    parser = argparse.ArgumentParser(description="Train Week-11-style standard SB3 SAC for 10 Hz 6-DOF Pick-and-Place.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: pure_rl/config.yaml)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--gradient-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--no-early-stop", action="store_true")
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.n_envs is not None and args.n_envs <= 0:
        parser.error("--n-envs must be positive")
    if args.threads is not None and args.threads <= 0:
        parser.error("--threads must be positive")
    if args.run_name and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a directory name")

    config = load_config(args.config)
    training = config["training"]
    curriculum_cfg = config.get("curriculum", {})
    env_version = str(config.get("environment_version", "pure_rl_6dof_10hz_obs66_v1"))

    total_steps = int(args.steps or training["total_timesteps"])
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = str(args.device or training.get("device", "auto"))
    n_envs = int(args.n_envs if args.n_envs is not None else training.get("n_envs", 16))
    threads = int(args.threads if args.threads is not None else training.get("threads", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else training.get("batch_size", 512))
    curriculum_enabled = (not args.no_curriculum) and bool(curriculum_cfg.get("enabled", True))

    if args.gradient_steps is not None:
        gradient_steps = int(args.gradient_steps)
    elif args.n_envs is not None:
        gradient_steps = 1 if n_envs == 1 else max(1, int(round(0.5 * n_envs)))
    else:
        gradient_steps = int(training.get("gradient_steps", 8))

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
                "reward": config["reward"],
                "curriculum": curriculum_cfg,
                "training": training,
                "effective": {
                    "total_timesteps": total_steps,
                    "seed": seed,
                    "train_seed_base": train_seed_base,
                    "device": device,
                    "n_envs": n_envs,
                    "gradient_steps": gradient_steps,
                    "batch_size": batch_size,
                    "threads": threads,
                    "curriculum_enabled": curriculum_enabled,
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
        raw_env = PureRLPickPlace10HzEnv(
            config_path=args.config,
            eval_mode=False,
            curriculum_enabled=curriculum_enabled,
            seed_offset=train_seed_base,
        )
        environment: Any = Monitor(
            raw_env,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )
        is_vec = False
    else:
        fns = [
            _make_worker(args.config, train_seed_base + rank * 1000, curriculum_enabled)
            for rank in range(n_envs)
        ]
        vec_raw = SubprocVecEnv(fns)
        vec_raw.seed(train_seed_base)
        environment = VecMonitor(
            vec_raw,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )
        is_vec = True

    evaluation_environment = PureRLPickPlace10HzEnv(config_path=args.config, eval_mode=True)

    # Shared status dict for ProgressCallback + StageMonitorCallback
    live_status: Dict[str, Any] = {
        "phase": "PhaseA" if curriculum_enabled else "Fixed",
        "ready_prob": 0.30 if curriculum_enabled else 1.0,
        "dr_scale": 0.0,
        "ready_max_stage": 0.0,
        "ready_lift_rate": 0.0,
        "ready_succ_rate": 0.0,
    }

    class CurriculumCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.update_interval = max(1, int(curriculum_cfg.get("update_interval_steps", 1000)))
            self._next_update = 0

        def _push_progress(self, progress: float) -> None:
            if not curriculum_enabled:
                return
            phase, probs, _, dr_scale = compute_curriculum_schedule(progress, curriculum_cfg)
            if is_vec:
                self.training_env.env_method("set_curriculum_state", progress)
            else:
                raw_env.set_curriculum_state(progress)
            live_status["phase"] = phase
            live_status["ready_prob"] = float(probs["ready"])
            live_status["dr_scale"] = float(dr_scale)
            self.logger.record("curriculum/progress", float(progress))
            self.logger.record("curriculum/ready_prob", float(probs["ready"]))
            self.logger.record("curriculum/dr_scale", float(dr_scale))

        def _on_training_start(self) -> None:
            self._push_progress(0.0)
            self._next_update = self.update_interval

        def _on_step(self) -> bool:
            if self.num_timesteps >= self._next_update:
                while self._next_update <= self.num_timesteps:
                    self._next_update += self.update_interval
                progress = min(1.0, float(self.num_timesteps) / max(1, total_steps))
                self._push_progress(progress)
            return True

    class StageMonitorCallback(BaseCallback):
        """Records per-stage progression (all episodes & ready-start episodes) to TensorBoard."""

        def __init__(self, window: int = 100) -> None:
            super().__init__()
            self.all_max_stage: deque[int] = deque(maxlen=window)
            self.all_grasp: deque[float] = deque(maxlen=window)
            self.all_lift: deque[float] = deque(maxlen=window)
            self.all_place: deque[float] = deque(maxlen=window)
            self.all_release: deque[float] = deque(maxlen=window)
            self.all_succ: deque[float] = deque(maxlen=window)
            self.ready_max_stage: deque[int] = deque(maxlen=window)
            self.ready_grasp: deque[float] = deque(maxlen=window)
            self.ready_lift: deque[float] = deque(maxlen=window)
            self.ready_succ: deque[float] = deque(maxlen=window)

        def _on_step(self) -> bool:
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")
            if dones is None or infos is None:
                return True
            updated = False
            for done, info in zip(dones, infos):
                if not done:
                    continue
                updated = True
                ms = int(info.get("max_stage_reached", 0))
                gr = float(bool(info.get("reached_grasp", False)))
                lf = float(bool(info.get("reached_lift", False)))
                pl = float(bool(info.get("reached_place", False)))
                rl = float(bool(info.get("reached_release", False)))
                sc = float(bool(info.get("is_success", False)))
                self.all_max_stage.append(ms)
                self.all_grasp.append(gr)
                self.all_lift.append(lf)
                self.all_place.append(pl)
                self.all_release.append(rl)
                self.all_succ.append(sc)
                if info.get("reset_stage") == "ready":
                    self.ready_max_stage.append(ms)
                    self.ready_grasp.append(gr)
                    self.ready_lift.append(lf)
                    self.ready_succ.append(sc)
            if updated and self.all_max_stage:
                self.logger.record("stage/max_stage_mean", float(np.mean(self.all_max_stage)))
                self.logger.record("stage/grasp_rate", float(np.mean(self.all_grasp)))
                self.logger.record("stage/lift_rate", float(np.mean(self.all_lift)))
                self.logger.record("stage/place_rate", float(np.mean(self.all_place)))
                self.logger.record("stage/release_rate", float(np.mean(self.all_release)))
                self.logger.record("stage/success_rate", float(np.mean(self.all_succ)))
            if updated and self.ready_max_stage:
                rm = float(np.mean(self.ready_max_stage))
                rl_f = float(np.mean(self.ready_lift))
                rs = float(np.mean(self.ready_succ))
                live_status["ready_max_stage"] = rm
                live_status["ready_lift_rate"] = rl_f
                live_status["ready_succ_rate"] = rs
                self.logger.record("stage_ready/max_stage_mean", rm)
                self.logger.record("stage_ready/grasp_rate", float(np.mean(self.ready_grasp)))
                self.logger.record("stage_ready/lift_rate", rl_f)
                self.logger.record("stage_ready/success_rate", rs)
            return True

    class ProgressCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.started = time.monotonic()
            cfg_interval = int(training.get("progress_interval", 10000))
            self.interval = min(cfg_interval, max(1000, total_steps // 2))
            self.next_step = self.interval

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_step and self.num_timesteps < total_steps:
                return True
            elapsed = time.monotonic() - self.started
            rate = self.num_timesteps / max(elapsed, 1.0e-9)
            eta = max(0.0, (total_steps - self.num_timesteps) / max(rate, 1.0e-9))
            print(
                f"Progress {self.num_timesteps}/{total_steps} "
                f"({100.0 * self.num_timesteps / total_steps:5.1f}%) | "
                f"{live_status['phase']} ready_p={live_status['ready_prob']:.2f} dr={live_status['dr_scale']:.2f} | "
                f"ready_stg={live_status['ready_max_stage']:.2f} lift={100.0*live_status['ready_lift_rate']:4.1f}% "
                f"succ={100.0*live_status['ready_succ_rate']:4.1f}% | "
                f"fps={rate:.0f} | elapsed {_format_seconds(elapsed)} | ETA {_format_seconds(eta)}",
                flush=True,
            )
            while self.next_step <= self.num_timesteps:
                self.next_step += self.interval
            return True

    class ValidationCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.val_interval = int(training.get("validation_interval", 25000))
            self.next_val = self.val_interval
            self.best_score: tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
            self.best_step: int | None = None
            self.stopped_early = False
            self.stop_step: int | None = None
            self.excluded_validation_seconds = 0.0
            self.early_stop_enabled = not args.no_early_stop
            self.early_after = float(training.get("early_stop_after_progress", 0.75))
            self.early_clean = float(training.get("early_stop_clean_success", 0.967))
            self.early_stress = float(training.get("early_stop_stress_success", 0.933))
            self.early_max_col = float(training.get("early_stop_max_collision", 0.0))
            self.csv_path = run_directory / "evaluations" / "history.csv"
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [
                        "timesteps",
                        "phase",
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

        def run_validation(self) -> bool:
            t0 = time.monotonic()
            c_res, _ = evaluate_policy_on_seeds(
                model=self.model,
                environment=evaluation_environment,
                seeds=val_seeds,
                mode_name="clean",
                dr_config=DRConfig.clean(),
            )
            s_res, _ = evaluate_policy_on_seeds(
                model=self.model,
                environment=evaluation_environment,
                seeds=val_seeds,
                mode_name="std_stress",
                dr_config=DRConfig.eval_standard_stress(),
            )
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
                        live_status["phase"],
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
                f"  [VAL @{self.num_timesteps:7d} {live_status['phase']}] "
                f"Clean={100*c_res['success_rate']:5.1f}% col={100*c_res['collision_rate']:4.1f}% "
                f"M={c_res['mean_margin_mm']:+5.2f} stg={c_res['mean_max_stage']:.2f} lift={100*c_res['lift_rate']:4.1f}% | "
                f"Stress={100*s_res['success_rate']:5.1f}% col={100*s_res['collision_rate']:4.1f}% "
                f"M={s_res['mean_margin_mm']:+5.2f} stg={s_res['mean_max_stage']:.2f} lift={100*s_res['lift_rate']:4.1f}% | "
                f"score={score} ({dt_val:.1f}s){' *NEW BEST*' if improved else ''}",
                flush=True,
            )

            progress = float(self.num_timesteps) / max(1, total_steps)
            should_stop = (
                self.early_stop_enabled
                and progress >= self.early_after
                and c_res["success_rate"] >= self.early_clean
                and s_res["success_rate"] >= self.early_stress
                and c_res["collision_rate"] <= self.early_max_col
                and s_res["collision_rate"] <= self.early_max_col
            )
            if should_stop:
                self.stopped_early = True
                self.stop_step = int(self.num_timesteps)
                self.model.save(str(run_directory / "policy_converged"))
                print(f"  [EARLY STOP] Converged at {self.num_timesteps} steps!", flush=True)
            return not should_stop

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_val:
                return True
            while self.next_val <= self.num_timesteps:
                self.next_val += self.val_interval
            return self.run_validation()

    validation_callback = ValidationCallback()
    ckpt_freq = max(1, int(training.get("checkpoint_frequency", 50000)) // n_envs)

    # Standard SB3 SAC("MlpPolicy", ...) — Week 11 5-API pattern
    model = SAC(
        "MlpPolicy",
        environment,
        learning_rate=float(training["learning_rate"]),
        buffer_size=int(training["buffer_size"]),
        learning_starts=int(training["learning_starts"]),
        batch_size=batch_size,
        gamma=float(training["gamma"]),
        tau=float(training["tau"]),
        ent_coef=training["ent_coef"],
        target_entropy=training.get("target_entropy", "auto"),
        train_freq=int(training["train_freq"]),
        gradient_steps=gradient_steps,
        policy_kwargs={
            "net_arch": [int(size) for size in training["network_architecture"]],
            "n_critics": int(training.get("n_critics", 2)),
        },
        tensorboard_log=str(tensorboard),
        seed=seed,
        device=device,
        verbose=1,
    )
    model.environment_version = env_version
    if is_vec:
        environment.venv.seed(train_seed_base)  # ensure worker seeds stay >= 20000 after SAC(seed=...)

    callbacks = CallbackList(
        [
            CurriculumCallback(),
            StageMonitorCallback(),
            ProgressCallback(),
            validation_callback,
            CheckpointCallback(
                save_freq=ckpt_freq,
                save_path=str(checkpoints),
                name_prefix="sac_pick_place",
            ),
        ]
    )

    started = time.monotonic()
    try:
        print(
            f"Run: {run_name} | Device: {model.device} | n_envs={n_envs} | "
            f"steps={total_steps} | batch={batch_size} | grad_steps={gradient_steps} | "
            f"curriculum={curriculum_enabled}",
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
        environment.close()
        evaluation_environment.close()


if __name__ == "__main__":
    main()
