"""Train and save the 10 Hz 6-DOF Pick-and-Place pure-RL SAC policy (Week 11 train.py style).

Uses 100% standard Stable-Baselines3 ``SAC("MlpPolicy", ...)`` with no demos, no BC warmstart,
and no custom policy/algorithm subclasses. Every episode starts from the empty-gripper ``ready``
pose; the performance-gated DR curriculum ``pure_rl.curriculum.GatedCurriculum`` moves the training
envs L4 ReadyClean -> L5 PhaseB_DR (DR ramp) -> L6 PhaseC_ExtDR.

Training additions (all callbacks only; the saved artifact stays a plain SAC ``.zip``):
- ``EntropyFloorCallback``: clamps SAC's ``log_ent_coef`` to ``log(floor)``; floor = 0.02 before
  ``PHASE_C_LEVEL``, linearly annealed 0.02 -> 0.005 over the remaining budget once it starts.
  ``--max-ent-coef m`` (or ``training.max_ent_coef``) also clamps ``log_ent_coef <= log(m)``.
- ``GatedCurriculumCallback``: rolling success/lift gates; broadcasts ``set_curriculum_override``
  to every vectorized env on each level/sub-step advance.
- Every periodic trigger uses ``num_timesteps - last >= interval`` (``num_timesteps`` advances
  by ``n_envs`` per callback call, so ``% interval == 0`` would silently skip triggers).
- Persistent spawn-context ``EvalWorkerPool`` for ``[VAL]`` (Clean + Std-Stress in parallel).
- n_envs 48 / gradient_steps 24 / batch 1024 defaults; ``--n-envs`` auto-scales gradient steps
  to ``round(0.75 * n_envs)``.
- ``--obs-mode privileged``: 91D teacher (``pure_rl_6dof_10hz_obs91_teacher_v1``, never deployable).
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
from typing import Any, Callable, Dict, Optional

import numpy as np
import yaml
from stable_baselines3.common.callbacks import BaseCallback

from . import PROJECT_ROOT
from .curriculum import FIRST_LEVEL, LEVELS, PHASE_B_LEVEL, PHASE_C_LEVEL, GatedCurriculum, entropy_floor
from .env import RESET_STAGES, DRConfig, PureRLPickPlace10HzEnv, load_config
from .evaluate import EvalWorkerPool, evaluate_policy_on_seeds
from .observation import OBS_MODES, TEACHER_ENV_VERSION, expected_version_for_obs_mode  # noqa: F401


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


def resolve_gradient_steps(
    n_envs: int,
    cli_n_envs: Optional[int],
    cli_gradient_steps: Optional[int],
    cfg_gradient_steps: int,
) -> int:
    """Gradient steps per vec-env step.

    1. explicit ``--gradient-steps`` wins;
    2. else ``--n-envs`` given -> ``1`` if ``n_envs == 1`` else ``max(1, round(0.75 * n_envs))``;
    3. else the config value (24 for the default ``n_envs = 48``).
    """
    if cli_gradient_steps is not None:
        return int(cli_gradient_steps)
    if cli_n_envs is not None:
        n = int(n_envs)
        if n == 1:
            return 1
        return max(1, int(round(0.75 * n)))
    return int(cfg_gradient_steps)


class EntropyFloorCallback(BaseCallback):
    """Keeps SAC's auto entropy coefficient inside ``[floor, max_ent_coef]`` (plain tensor clamp).

    ``floor = entropy_floor(num_timesteps, phase_c_start_fn(), end_step_fn(), min_ent_coef,
    min_ent_coef_final)``: ``min_ent_coef`` before Phase C, then linearly annealed to
    ``min_ent_coef_final``. ``max_ent_coef`` (optional, ``> 0`` and ``>= min_ent_coef``) adds an upper
    clamp ``log_ent_coef <= log(max_ent_coef)`` so a low-entropy (e.g. DAgger ``log_std = -2.2``) policy
    cannot drive ``ent_coef`` up and blur itself. ``None`` (default) = floor only (pre-fix behaviour).

    The clamp runs on every callback step (after ``learning_starts``) and once more in
    ``_on_training_end`` (the last ``SAC.train()`` runs after the last callback step), so the saved
    ``.zip`` respects the bounds. Only ``log_ent_coef.data`` changes: still a plain SB3 ``SAC``.

    ``phase_c_start_fn`` / ``end_step_fn``: zero-arg callables (default: no Phase C anneal / the
    model's ``_total_timesteps``). Logs ``train/ent_coef_floor``, ``train/ent_coef_current`` and (when
    set) ``train/ent_coef_ceil`` every ``log_interval_steps`` timesteps.
    """

    def __init__(
        self,
        min_ent_coef: float = 0.02,
        min_ent_coef_final: float = 0.005,
        max_ent_coef: Optional[float] = None,
        phase_c_start_fn: Optional[Callable[[], Optional[int]]] = None,
        end_step_fn: Optional[Callable[[], int]] = None,
        log_interval_steps: int = 1000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.min_ent_coef = float(min_ent_coef)
        self.min_ent_coef_final = float(min_ent_coef_final)
        if max_ent_coef is not None:
            max_ent_coef = float(max_ent_coef)
            if not (math.isfinite(max_ent_coef) and max_ent_coef > 0.0):
                raise ValueError(f"max_ent_coef must be a positive finite float, got {max_ent_coef!r}")
            if max_ent_coef < self.min_ent_coef:
                raise ValueError(
                    f"max_ent_coef ({max_ent_coef:g}) must be >= min_ent_coef ({self.min_ent_coef:g})"
                )
        self.max_ent_coef: Optional[float] = max_ent_coef
        self.phase_c_start_fn = phase_c_start_fn
        self.end_step_fn = end_step_fn
        self.log_interval = max(1, int(log_interval_steps))
        self._last_log = 0
        self._floor = float(self.min_ent_coef)

    def _phase_c_start(self) -> Optional[int]:
        return None if self.phase_c_start_fn is None else self.phase_c_start_fn()

    def _end_step(self) -> int:
        if self.end_step_fn is not None:
            return int(self.end_step_fn())
        return int(getattr(self.model, "_total_timesteps", self.num_timesteps))

    def _clamp(self) -> Any:
        """Applies the floor / ceiling; returns ``log_ent_coef`` (or ``None`` if nothing was done)."""
        import torch

        log_ent = getattr(self.model, "log_ent_coef", None)
        if log_ent is None or self.num_timesteps < self.model.learning_starts:
            return None
        self._floor = float(
            entropy_floor(
                self.num_timesteps,
                self._phase_c_start(),
                self._end_step(),
                self.min_ent_coef,
                self.min_ent_coef_final,
            )
        )
        lo = math.log(self._floor)
        with torch.no_grad():
            if self.max_ent_coef is None:
                log_ent.data.clamp_(min=lo)
            else:
                hi = math.log(self.max_ent_coef)
                log_ent.data.clamp_(min=min(lo, hi), max=hi)
        return log_ent

    def _on_training_start(self) -> None:
        self._last_log = self.num_timesteps

    def _on_step(self) -> bool:
        import torch

        log_ent = self._clamp()
        if log_ent is None:
            return True
        if self.num_timesteps - self._last_log >= self.log_interval:
            self._last_log = self.num_timesteps
            self.logger.record("train/ent_coef_floor", float(self._floor))
            if self.max_ent_coef is not None:
                self.logger.record("train/ent_coef_ceil", float(self.max_ent_coef))
            self.logger.record("train/ent_coef_current", float(torch.exp(log_ent.detach()).item()))
        return True

    def _on_training_end(self) -> None:
        self._clamp()


def _make_worker(
    config_path: str | None,
    seed_offset: int,
    obs_mode: str = "actor_66d",
) -> Callable[[], PureRLPickPlace10HzEnv]:
    def _init() -> PureRLPickPlace10HzEnv:
        return PureRLPickPlace10HzEnv(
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

    parser = argparse.ArgumentParser(description="Train Week-11-style standard SB3 SAC for 10 Hz 6-DOF Pick-and-Place.")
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
        help="Gradient steps per vec-env step. Default: config value (24 for n_envs=48); if --n-envs "
        "is given and this flag is not, gradient_steps = 1 for n_envs=1 else round(0.75 * n_envs).",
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
        default="actor_66d",
        help="actor_66d (deployable 66D) or privileged (91D teacher; DAgger-only, never deployable).",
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
    parser.add_argument(
        "--max-ent-coef",
        type=float,
        default=None,
        help="Upper clamp of the auto entropy coefficient (EntropyFloorCallback: log_ent_coef <= log(m)). "
        "Default: config training.max_ent_coef, else no ceiling. Must be >= min_ent_coef.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Discount factor override (0 < gamma <= 1). Default: config training.gamma.",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument(
        "--start-level",
        type=int,
        default=FIRST_LEVEL,
        choices=list(LEVELS),
        help=f"Gated-curriculum level to start from (default L{FIRST_LEVEL} ReadyClean; L{PHASE_B_LEVEL} = "
        f"Phase B DR, L{PHASE_C_LEVEL} = Phase C ext. DR); applied to all envs before the first reset.",
    )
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
    if args.max_ent_coef is not None and not (math.isfinite(args.max_ent_coef) and args.max_ent_coef > 0.0):
        parser.error("--max-ent-coef must be a positive finite float")
    if args.gamma is not None and not (math.isfinite(args.gamma) and 0.0 < args.gamma <= 1.0):
        parser.error("--gamma must be in (0, 1]")
    if args.run_name and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a directory name")
    config = load_config(args.config)
    training = config["training"]
    curriculum_cfg = config.get("curriculum", {})
    obs_mode = str(args.obs_mode)
    if obs_mode == "actor_66d":
        env_version = str(config.get("environment_version", expected_version_for_obs_mode(obs_mode)))
    else:
        env_version = expected_version_for_obs_mode(obs_mode)  # obs91 teacher (never deployable)

    total_steps = int(args.steps or training["total_timesteps"])
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = str(args.device or training.get("device", "auto"))
    n_envs = int(args.n_envs if args.n_envs is not None else training.get("n_envs", 48))
    threads = int(args.threads if args.threads is not None else training.get("threads", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else training.get("batch_size", 1024))
    learning_rate = float(args.lr if args.lr is not None else training.get("learning_rate", 3e-4))
    eval_workers = int(args.eval_workers if args.eval_workers is not None else training.get("eval_workers", 1))
    gradient_steps = resolve_gradient_steps(
        n_envs, args.n_envs, args.gradient_steps, int(training.get("gradient_steps", 24))
    )
    learning_starts = int(training["learning_starts"])
    min_ent_coef = float(training.get("min_ent_coef", 0.02))
    min_ent_coef_final = float(training.get("min_ent_coef_final", 0.005))
    max_ent_coef_raw = args.max_ent_coef if args.max_ent_coef is not None else training.get("max_ent_coef", None)
    max_ent_coef: Optional[float] = None if max_ent_coef_raw is None else float(max_ent_coef_raw)
    if max_ent_coef is not None:
        if not (math.isfinite(max_ent_coef) and max_ent_coef > 0.0):
            parser.error(f"max_ent_coef must be a positive finite float, got {max_ent_coef!r}")
        if max_ent_coef < min_ent_coef:
            parser.error(f"max_ent_coef ({max_ent_coef:g}) must be >= min_ent_coef ({min_ent_coef:g})")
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
    gamma_override: Optional[float] = None if args.gamma is None else float(args.gamma)
    effective_gamma = float(gamma_override if gamma_override is not None else training["gamma"])
    net_arch =[int(size) for size in training["network_architecture"]]
    n_critics = int(training.get("n_critics", 3))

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
                    "min_ent_coef": min_ent_coef,
                    "min_ent_coef_final": min_ent_coef_final,
                    "max_ent_coef": max_ent_coef,
                    "gamma": effective_gamma,
                    "gamma_override": gamma_override is not None,
                    "threads": threads,
                    "start_level": int(args.start_level),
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
        "curriculum_level_id",
        "max_stage_reached",
        "reached_grasp",
        "reached_lift",
        "reached_place",
        "reached_release",
    )
    raw_env: Optional[PureRLPickPlace10HzEnv] = None
    if n_envs == 1:
        raw_env = PureRLPickPlace10HzEnv(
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
        is_vec = False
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
        is_vec = True

    def env_call(method: str, *call_args: Any, **call_kwargs: Any) -> None:
        """Call an env method on every training env (all args are plain picklable values)."""
        if is_vec:
            environment.env_method(method, *call_args, **call_kwargs)
        else:
            assert raw_env is not None
            getattr(raw_env, method)(*call_args, **call_kwargs)

    evaluation_environment = PureRLPickPlace10HzEnv(
        config_path=args.config,
        eval_mode=True,
        obs_mode=obs_mode,
    )
    assert evaluation_environment.environment_version == env_version

    gated = GatedCurriculum(curriculum_cfg, start_level=int(args.start_level))
    # Apply the start level BEFORE learn()'s first env.reset() so no episode uses another level.
    env_call("set_curriculum_override", **gated.override())

    # Shared status dict for ProgressCallback + StageMonitorCallback + curriculum callbacks
    live_status: Dict[str, Any] = {
        "phase": f"L{gated.level}.{gated.substep} {gated.level_name}",
        "ready_prob": float(gated.stage_probs()["ready"]),
        "dr_scale": float(gated.dr_scale()),
        "ready_max_stage": 0.0,
        "ready_lift_rate": 0.0,
        "ready_succ_rate": 0.0,
    }

    # Persistent [VAL] worker pool (created right before learn(), closed in the final ``finally``).
    eval_pool: Optional[EvalWorkerPool] = None

    class GatedCurriculumCallback(BaseCallback):
        """Performance-gated DR curriculum (Levels L4..L6).

        Every finished episode is recorded under its ``reset_stage`` and the ``curriculum_level_id``
        it started under.
        """

        def __init__(self, curriculum: GatedCurriculum) -> None:
            super().__init__()
            self.cur = curriculum

        def _publish(self) -> None:
            ov = self.cur.override()
            env_call("set_curriculum_override", **ov)
            live_status["phase"] = f"L{self.cur.level}.{self.cur.substep} {self.cur.level_name}"
            live_status["ready_prob"] = float(ov["stage_probs"]["ready"])
            live_status["dr_scale"] = float(ov["dr_scale"])

        def _record(self) -> None:
            self.logger.record("curriculum/level", float(self.cur.level))
            self.logger.record("curriculum/substep", float(self.cur.substep))
            self.logger.record("curriculum/dr_scale", float(self.cur.dr_scale()))
            self.logger.record("curriculum/ready_prob", float(self.cur.stage_probs()["ready"]))
            self.logger.record("curriculum/level_steps", float(self.cur.level_steps(self.num_timesteps)))

        def _on_training_start(self) -> None:
            self.cur.start(self.num_timesteps)
            self._publish()  # idempotent re-broadcast of the start level
            self._record()

        def _on_step(self) -> bool:
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")
            if dones is not None and infos is not None:
                for done, info in zip(dones, infos):
                    if done:
                        self.cur.record_episode(
                            str(info.get("reset_stage", "")),
                            bool(info.get("is_success", False)),
                            bool(info.get("reached_lift", False)),
                            level_id=int(info.get("curriculum_level_id", -1)),
                        )
            prev = (self.cur.level, self.cur.substep, self.cur.level_name)
            if self.cur.maybe_advance(self.num_timesteps):
                self._publish()
                print(
                    f"  [CURRICULUM @{self.num_timesteps:7d}] L{prev[0]}.{prev[1]} {prev[2]} -> "
                    f"L{self.cur.level}.{self.cur.substep} {self.cur.level_name} "
                    f"(ready_p={live_status['ready_prob']:.2f} dr={live_status['dr_scale']:.2f})",
                    flush=True,
                )
            self._record()
            return True

    class StageMonitorCallback(BaseCallback):
        """Per-stage progression (all episodes, ready-start episodes, and per reset stage)."""

        def __init__(self, window: int = 100, stage_window: int = 40) -> None:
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
            self.by_reset_succ: Dict[str, deque[float]] = {st: deque(maxlen=stage_window) for st in RESET_STAGES}
            self.by_reset_lift: Dict[str, deque[float]] = {st: deque(maxlen=stage_window) for st in RESET_STAGES}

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
                st = info.get("reset_stage")
                if st in self.by_reset_succ:
                    self.by_reset_succ[st].append(sc)
                    self.by_reset_lift[st].append(lf)
                if st == "ready":
                    self.ready_max_stage.append(ms)
                    self.ready_grasp.append(gr)
                    self.ready_lift.append(lf)
                    self.ready_succ.append(sc)
            if not updated:
                return True
            if self.all_max_stage:
                self.logger.record("stage/max_stage_mean", float(np.mean(self.all_max_stage)))
                self.logger.record("stage/grasp_rate", float(np.mean(self.all_grasp)))
                self.logger.record("stage/lift_rate", float(np.mean(self.all_lift)))
                self.logger.record("stage/place_rate", float(np.mean(self.all_place)))
                self.logger.record("stage/release_rate", float(np.mean(self.all_release)))
                self.logger.record("stage/success_rate", float(np.mean(self.all_succ)))
            if self.ready_max_stage:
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
            for st in RESET_STAGES:
                if self.by_reset_succ[st]:
                    self.logger.record(f"stage_by_reset/{st}_success", float(np.mean(self.by_reset_succ[st])))
                    self.logger.record(f"stage_by_reset/{st}_lift", float(np.mean(self.by_reset_lift[st])))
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
                f"{live_status['phase']} ready_p={live_status['ready_prob']:.2f} dr={live_status['dr_scale']:.2f} | "
                f"ready_stg={live_status['ready_max_stage']:.2f} lift={100.0*live_status['ready_lift_rate']:4.1f}% "
                f"succ={100.0*live_status['ready_succ_rate']:4.1f}% | "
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
                    mode_name="std_stress",
                    dr_config=DRConfig.eval_standard_stress(),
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

            progress = int(self.num_timesteps) / max(1, total_steps)
            # Only a PHASE_C_LEVEL (Phase C ext. DR) policy may stop early.
            level_ok = gated.level >= PHASE_C_LEVEL
            should_stop = (
                self.early_stop_enabled
                and level_ok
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
        policy_kwargs={"net_arch": list(net_arch), "n_critics": int(n_critics)},
        tensorboard_log=str(tensorboard),
        seed=seed,
        device=device,
        verbose=1,
    )
    model.environment_version = env_version
    # Ensure worker seeds stay >= 20000 after SAC(seed=...) (Seed 0..9 sealed).
    model.get_env().seed(train_seed_base)

    validation_callback = ValidationCallback()
    callback_items: list[Any] = [GatedCurriculumCallback(gated)]
    callback_items += [
        StageMonitorCallback(),
        EntropyFloorCallback(
            min_ent_coef=min_ent_coef,
            min_ent_coef_final=min_ent_coef_final,
            max_ent_coef=max_ent_coef,
            phase_c_start_fn=lambda: gated.phase_c_start_step,
            end_step_fn=lambda: total_steps,
            log_interval_steps=int(training.get("ent_floor_log_interval", 1000)),
        ),
        ProgressCallback(),
        validation_callback,
        PeriodicCheckpointCallback(int(training.get("checkpoint_frequency", 50000)), checkpoints),
    ]
    callbacks = CallbackList(callback_items)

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
            f"curriculum start=L{gated.level} {gated.level_name} | obs_mode={obs_mode} | val_workers={eval_workers}"
            + (f" | max_ent_coef={max_ent_coef:g}" if max_ent_coef is not None else "")
            + (f" | gamma={float(model.gamma):g}" if gamma_override is not None else ""),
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
            "max_ent_coef": max_ent_coef,
            "gamma": float(model.gamma),
            "gamma_override": gamma_override,
            "curriculum_final_level": int(gated.level),
            "curriculum_final_substep": int(gated.substep),
            "curriculum_history": [list(h) for h in gated.history],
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
