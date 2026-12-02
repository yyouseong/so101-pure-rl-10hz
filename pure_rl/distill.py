"""Plan B (Phase 2B): online DAgger distillation of a privileged TEACHER into a 66D STUDENT.

- Teacher (auto-detected by ``load_teacher`` from ``environment_version`` + obs shape):
  * standard SB3 ``SAC`` trained with ``--obs-mode privileged``
    (``environment_version = "pure_rl_6dof_10hz_obs91_teacher_v1"``, obs ``(91,)``), or
  * the Vision-Honest teacher trained with ``--obs-mode privileged_honest``
    (``environment_version = "pure_rl_6dof_10hz_obs76_honest_v1"``, obs ``(76,)``: 66D actor obs +
    contacts / cube height / v_z / judge phase flags, NO GT cube xy / yaw / target margin).
  Rollout envs, the DAgger dataset and the critic distillation follow the detected teacher obs mode.
  A teacher is NEVER deployable: it only labels actions in simulation.
- Student: a 100% standard ``SAC("MlpPolicy", env_66d)`` whose ACTOR is regressed onto the teacher's
  deterministic actions on states visited by a beta-mixture of teacher / student (DAgger). The
  saved student is a plain SAC ``.zip`` with ``environment_version = "pure_rl_6dof_10hz_obs66_v1"``
  that loads with ``SAC.load(..., device="cpu")`` and ``custom_objects=None`` (Gate 1 compatible).
- Rollouts use training seeds ``>= 30000`` only; validation uses ``DEV_SEEDS`` (100..129).
  Sealed Seed 0..9 are never touched.

DAgger v2 (Stage B-3):
- Phase C DR follows ``--config`` (``curriculum.phase_c_*`` via ``phase_c_dr_from_config``);
  ``--dr-mode polish_mix`` = 25% Clean / 25% Std (Phase B Train DR) / 35% Phase C (config) /
  15% Clean-EmptyGrip (nominal DR + empty-grip perturbation on every episode: Gate 3 recovery data).
- ``--keep-failed-steps K``: failed episodes contribute only their FIRST K labelled steps
  (successful episodes are kept in full; ``K = 0`` keeps everything) -> no failure-outlier flooding.
- Cosine-annealed distillation lr (``--lr`` -> ``--lr-end``) and an outlier-robust
  ``0.5 * MSE + 0.5 * SmoothL1(beta=0.1)`` actor loss with a ``log_std -> -2.2`` anchor.

Joint Actor + Critic distillation:
- ``DAggerDataset`` stores the FULL teacher ``obs_priv`` (91D or 76D; the actor input is the
  bit-identical prefix ``obs_priv[:, :66]``; no duplicate 66D storage).
- After the DAgger actor loop, ``distill_student_critic`` regresses ONLY ``student.policy.critic``
  (all ``n_critics`` heads) onto the teacher's critic on 3 action distributions per state
  (teacher action / ``clip(a + 0.25 N)`` / ``U(-1, 1)``), syncs ``critic_target`` and copies the
  teacher's ``gamma``. The distilled critic is written into BOTH ``policy_final.zip`` and
  ``policy_best.zip`` (the latter keeps its winning actor weights bit-identically), so an SAC
  fine-tune resumed from either zip starts with a calibrated critic.

Run: ``python3 -m pure_rl.distill --teacher outputs/<teacher_run>/policy_best.zip --run-name <name>``
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import yaml

from . import PROJECT_ROOT
from .env import DRConfig, PureRLPickPlace10HzEnv, load_config, phase_c_dr_from_config
from .evaluate import DEV_SEEDS, EvalWorkerPool, evaluate_policy_on_seeds
from .observation import (
    ACTOR_ENV_VERSION,
    HONEST_OBS_SIZE,
    HONEST_TEACHER_ENV_VERSION,
    OBSERVATION_SIZE,
    PRIVILEGED_OBS_SIZE,
    TEACHER_ENV_VERSION,
)
from .train import _compute_validation_score

DR_MODES = ("clean", "train_mix", "phase_c", "polish_mix")
# Ordered per-episode DR mixtures of the mixed modes (sampled by cumulative probability, in order):
# - "clean": DRConfig.clean() (nominal), "phase_b_std": Phase B Train DR,
# - "phase_c_ext": Phase C DR (from --config), "clean_empty_grip": nominal + empty-grip perturbation
#   on every episode (Gate 3 autonomous unlatch + re-grasp trajectories from the teacher).
DR_MIX_PROBS: Dict[str, Tuple[Tuple[str, float], ...]] = {
    # 40% Clean / 40% Std / 20% Phase C
    "train_mix": (("clean", 0.40), ("phase_b_std", 0.40), ("phase_c_ext", 0.20)),
    # 25% Clean / 25% Std / 35% Phase C (polish) / 15% Clean-EmptyGrip
    "polish_mix": (("clean", 0.25), ("phase_b_std", 0.25), ("phase_c_ext", 0.35), ("clean_empty_grip", 0.15)),
}

# Teacher auto-detection: environment_version -> (obs_mode, obs_dim). Anything else (including a 66D
# student / deploy policy) is refused as a teacher.
TEACHER_SPECS: Dict[str, Tuple[str, int]] = {
    TEACHER_ENV_VERSION: ("privileged", PRIVILEGED_OBS_SIZE),  # 91D privileged teacher
    HONEST_TEACHER_ENV_VERSION: ("privileged_honest", HONEST_OBS_SIZE),  # 76D Vision-Honest teacher
}
TEACHER_OBS_DIMS = tuple(sorted({dim for _, dim in TEACHER_SPECS.values()}))  # (76, 91)
TEACHER_OBS_MODE_TO_VERSION: Dict[str, str] = {mode: ver for ver, (mode, _) in TEACHER_SPECS.items()}
ROLLOUT_SEED_BASE = 30000
ACTION_DIM = 6
STD_ANCHOR_LOG_STD = -2.2  # std ~= 0.11
STD_ANCHOR_COEF = 0.01
SMOOTH_L1_BETA = 0.1
KEEP_FAILED_STEPS_DEFAULT = 80
LR_END_DEFAULT = 3e-5
OBS_SIZE = OBSERVATION_SIZE  # 66D actor obs == obs_priv[:, :OBS_SIZE] (bit-identical prefix, 76D or 91D)

# Critic distillation (runs once after the DAgger actor loop).
CRITIC_EPOCHS_DEFAULT = 40
CRITIC_LR_DEFAULT = 3e-4
CRITIC_LR_END_DEFAULT = 3e-5
CRITIC_BATCH_SIZE_DEFAULT = 512
CRITIC_NOISE_STD = 0.25
CRITIC_GRAD_CLIP = 5.0
CRITIC_HUBER_BETA = 1.0
CRITIC_EVAL_MAX_ROWS = 16384
CRITIC_METRIC_KEYS = (
    "critic_distill_loss",
    "critic_rmse",
    "critic_q_mean_teacher",
    "critic_q_mean_rand",
    "critic_q_gap_rand",
)


# ============================================================================ helpers
def dagger_beta(k: int, iterations: int, beta_start: float, beta_end: float) -> float:
    """Linear teacher-mixing schedule: ``beta_start`` at k=0 -> ``beta_end`` at k=iterations-1."""
    if int(iterations) <= 1:
        return float(beta_start)
    frac = max(0.0, 1.0 - float(k) / float(max(1, int(iterations) - 1)))
    return float(beta_end + (beta_start - beta_end) * frac)


def dagger_selection_score(
    clean: Dict[str, Any], stress: Dict[str, Any], collision_weight: float = 2.0
) -> Tuple[float, float, float]:
    """Best-iteration score: ``train._compute_validation_score`` with a configurable collision weight
    in ``score[0] = succ_c + succ_s - collision_weight * (col_c + col_s)`` (2.0 = identical to legacy)."""
    base = _compute_validation_score(clean, stress)
    if float(collision_weight) == 2.0:
        return base
    succ = float(clean["success_rate"]) + float(stress["success_rate"])
    col = float(clean["collision_rate"]) + float(stress["collision_rate"])
    return (round(succ - float(collision_weight) * col, 4), base[1], base[2])


def cosine_lr(k: int, iterations: int, lr: float, lr_end: float) -> float:
    """Cosine-annealed distillation lr: ``lr`` at k=0 -> ``lr_end`` at k=iterations-1."""
    if int(iterations) <= 1:
        return float(lr)
    t = min(1.0, max(0.0, float(k) / float(int(iterations) - 1)))
    return float(lr_end + 0.5 * (float(lr) - float(lr_end)) * (1.0 + math.cos(math.pi * t)))


def phase_c_dr_for_config(config_path: Optional[str | Path] = None) -> DRConfig:
    """Phase C DR from ``curriculum.phase_c_*`` of ``config_path`` (default config -> stock Phase C)."""
    config = load_config(config_path)
    return phase_c_dr_from_config(config.get("curriculum") or {})


def sample_dr_config(
    rng: np.random.Generator, dr_mode: str, phase_c_dr: Optional[DRConfig] = None
) -> Tuple[str, DRConfig]:
    """Per-episode rollout DR.

    - ``clean``: nominal;
    - ``phase_c``: 100% Phase C DR;
    - ``train_mix``: 40% Clean / 40% Std (Phase B Train DR) / 20% Phase C;
    - ``polish_mix``: 25% Clean / 25% Std (Phase B Train DR) / 35% Phase C /
      15% Clean-EmptyGrip (``clean_empty_grip_dr()``: nominal physics, empty-grip perturbation armed
      on every episode -> abundant Gate 3 unlatch + re-grasp teacher trajectories).

    ``phase_c_dr`` is the ``--config`` Phase C DR (``phase_c_dr_for_config``); ``None`` -> the stock
    ``DRConfig.phase_c_ext()``. A fresh copy is returned every call (no aliasing between envs).
    """
    if dr_mode not in DR_MODES:
        raise ValueError(f"dr_mode must be one of {DR_MODES}, got {dr_mode!r}")
    if dr_mode == "clean":
        return "clean", DRConfig.clean()
    phase_c = phase_c_dr if phase_c_dr is not None else DRConfig.phase_c_ext()
    if dr_mode == "phase_c":
        return "phase_c_ext", dataclasses.replace(phase_c)
    makers: Dict[str, Callable[[], DRConfig]] = {
        "clean": DRConfig.clean,
        "phase_b_std": DRConfig.phase_b_std,
        "phase_c_ext": lambda: dataclasses.replace(phase_c),
        "clean_empty_grip": clean_empty_grip_dr,
    }
    mix = DR_MIX_PROBS[dr_mode]
    u = float(rng.random())
    cum = 0.0
    for name, p in mix:
        cum += float(p)
        if u < cum:
            return name, makers[name]()
    name = mix[-1][0]  # u in [cum, 1) only through float rounding of the fractions
    return name, makers[name]()


def clean_empty_grip_dr() -> DRConfig:
    """Clean-EmptyGrip: nominal physics / sensing, empty-grip perturbation armed on every episode."""
    return DRConfig(enabled=True, empty_grip_prob=1.0)


def parse_net_arch(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, str):
        arch = [int(tok) for tok in text.replace(" ", "").split(",") if tok]
    else:
        arch = [int(v) for v in text]
    if not arch or any(v <= 0 for v in arch):
        raise ValueError(f"invalid net_arch: {text!r}")
    return arch


class DAggerDataset:
    """Ring buffer of ``(obs_priv, target_action)`` pairs capped at ``capacity``.

    ``obs_priv`` (``(capacity, obs_dim)`` float32) is the FULL teacher observation -- ``obs_dim = 91``
    (privileged teacher, default) or ``76`` (Vision-Honest teacher); the student's 66D actor input is
    its bit-identical prefix ``obs_priv[:, :OBS_SIZE]`` (exposed as the zero-copy view ``obs_66d``), so
    nothing is stored twice. ``target_actions`` (``(capacity, 6)`` float32) are the teacher's actions in
    the policy's scaled ``[-1, 1]`` space. ``obs`` / ``obs_91d`` (legacy name, holds ``obs_dim`` columns)
    / ``act`` are zero-copy aliases of ``obs_priv`` / ``target_actions`` (same arrays).
    """

    def __init__(self, capacity: int, obs_dim: int = PRIVILEGED_OBS_SIZE, act_dim: int = ACTION_DIM) -> None:
        if int(capacity) <= 0:
            raise ValueError("capacity must be positive")
        if int(obs_dim) < OBS_SIZE:
            raise ValueError(f"obs_dim must be >= {OBS_SIZE} (the 66D actor obs is its prefix)")
        if int(act_dim) <= 0:
            raise ValueError("act_dim must be positive")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_priv = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.target_actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        # Per-row sampling weight (1 = uniform) and "row (i + 1) % capacity is this episode's next step".
        self.weights = np.ones(self.capacity, dtype=np.float32)
        self.next_ok = np.zeros(self.capacity, dtype=bool)
        self.ptr = 0
        self.size = 0
        self.total_added = 0

    # Zero-copy aliases (legacy names).
    @property
    def obs(self) -> np.ndarray:
        return self.obs_priv

    @property
    def obs_91d(self) -> np.ndarray:
        """Legacy alias of ``obs_priv`` (``obs_dim`` columns: 91 or 76)."""
        return self.obs_priv

    @property
    def act(self) -> np.ndarray:
        return self.target_actions

    @property
    def obs_66d(self) -> np.ndarray:
        """View (no copy) of the 66D actor observations: ``obs_priv[:, :OBS_SIZE]``."""
        return self.obs_priv[:, :OBS_SIZE]

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        weights: Optional[np.ndarray] = None,
        next_ok: Optional[np.ndarray] = None,
    ) -> None:
        """Append ``n`` rows. ``weights`` (default 1) / ``next_ok`` (default False) are per row; a whole
        episode should be added in one call with ``next_ok = [True] * (n - 1) + [False]``."""
        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]
        if act.ndim == 1:
            act = act[None, :]
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs must have shape (n, {self.obs_dim}), got {obs.shape}")
        if act.ndim != 2 or act.shape[1] != self.act_dim:
            raise ValueError(f"act must have shape (n, {self.act_dim}), got {act.shape}")
        if obs.shape[0] != act.shape[0]:
            raise ValueError(f"obs / act batch sizes differ: {obs.shape[0]} != {act.shape[0]}")
        n = int(obs.shape[0])
        if n == 0:
            return
        w = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32).reshape(-1)
        nx = np.zeros(n, dtype=bool) if next_ok is None else np.asarray(next_ok, dtype=bool).reshape(-1)
        if w.shape != (n,) or nx.shape != (n,):
            raise ValueError(f"weights / next_ok must have shape ({n},)")
        if not (np.all(np.isfinite(w)) and np.all(w > 0.0)):
            raise ValueError("weights must be finite and > 0")
        nx = nx.copy()
        nx[-1] = False  # a batch never links past its own last row
        self.total_added += n
        if n >= self.capacity:
            obs, act = obs[-self.capacity :], act[-self.capacity :]
            w, nx = w[-self.capacity :], nx[-self.capacity :]
            n = self.capacity
        idx = (self.ptr + np.arange(n)) % self.capacity
        # Ring consistency: the row before ``idx[0]`` is the previous batch's last row (next_ok False by
        # contract) and every new row's successor is either a new row or flagged False -> no row ever
        # points at a foreign episode, even when older episodes are overwritten.
        self.obs_priv[idx] = obs
        self.target_actions[idx] = act
        self.weights[idx] = w
        self.next_ok[idx] = nx
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = int(min(self.capacity, self.size + n))


def _make_rollout_env_fn(
    config_path: Optional[str],
    seed_offset: int,
    max_steps: int,
    obs_mode: str = "privileged",
    honest_privileged_xy: bool = False,
) -> Callable[[], PureRLPickPlace10HzEnv]:
    def _init() -> PureRLPickPlace10HzEnv:
        return PureRLPickPlace10HzEnv(
            config_path=config_path,
            eval_mode=False,
            curriculum_enabled=False,
            seed_offset=seed_offset,
            obs_mode=obs_mode,
            override_max_steps=int(max_steps),
            honest_privileged_xy=bool(honest_privileged_xy),
        )

    return _init


def make_rollout_vec_env(
    config_path: Optional[str],
    n_envs: int,
    max_steps: int,
    seed: int,
    obs_mode: str = "privileged",
    honest_privileged_xy: bool = False,
) -> Any:
    """``DummyVecEnv`` for ``n_envs == 1`` else ``SubprocVecEnv`` (``spawn``) of TEACHER-obs envs.

    ``obs_mode``: ``"privileged"`` (91D) or ``"privileged_honest"`` (76D) -- the auto-detected teacher's.
    ``honest_privileged_xy`` (91D ``privileged`` only): Vision-Honest XY masking of the rollout envs.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    if obs_mode not in TEACHER_OBS_MODE_TO_VERSION:
        raise ValueError(f"rollout obs_mode must be a teacher mode {tuple(TEACHER_OBS_MODE_TO_VERSION)}, got {obs_mode!r}")
    if bool(honest_privileged_xy) and obs_mode != "privileged":
        raise ValueError(f"honest_privileged_xy=True requires the 'privileged' teacher obs_mode, got {obs_mode!r}")
    base = ROLLOUT_SEED_BASE + (int(seed) % 1000) * 1000
    fns = [
        _make_rollout_env_fn(config_path, base + rank, max_steps, obs_mode, bool(honest_privileged_xy))
        for rank in range(int(n_envs))
    ]
    if int(n_envs) == 1:
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")


def collect_dagger_episodes(
    *,
    vec_env: Any,
    teacher: Any,
    student: Any,
    n_episodes: int,
    beta: float,
    rng: np.random.Generator,
    dr_mode: str,
    seed_start: int,
    dataset: DAggerDataset,
    keep_failed_steps: int = KEEP_FAILED_STEPS_DEFAULT,
    phase_c_dr: Optional[DRConfig] = None,
    lift_weight: float = 1.0,
) -> Dict[str, Any]:
    """Collect ``n_episodes`` full ``ready`` episodes; label every visited state with the teacher.

    ``lift_weight`` (>= 1): sampling weight of the grasp -> lift window, i.e. steps whose resulting
    state has ``stage_idx >= 1`` (grasp reached) while ``has_lifted`` is still False -- the window of
    the dominant student failures (grasp without valid lift / drag-in). 1.0 = uniform (legacy).

    Each step: ``a_teacher = teacher(obs_priv)``, ``a_student = student(obs_priv[:, :66])``; the executed
    action is ``a_teacher`` with probability ``beta`` (per env, per step), else ``a_student``.
    ``obs_priv`` is the teacher observation of width ``dataset.obs_dim`` (91D privileged or 76D
    Vision-Honest); every reset / step observation is validated against it.

    Labelled ``(obs_priv, target_action)`` pairs (full teacher obs; the actor input is its
    ``[:66]`` prefix) are buffered PER ENV / PER EPISODE and only written to
    ``dataset`` when that episode finishes: a successful episode (``info["is_success"]``) contributes
    ALL of its steps; a failed one contributes all steps if ``keep_failed_steps <= 0`` else only its
    FIRST ``keep_failed_steps`` steps (the rest are counted as ``steps_dropped``). The per-env buffer
    is cleared on ``done`` and on every reset, so consecutive episodes never bleed together.
    """
    if int(seed_start) < ROLLOUT_SEED_BASE:
        raise ValueError(f"DAgger rollout seeds must be >= {ROLLOUT_SEED_BASE} (Seed 0..9 sealed)")
    obs_dim = int(dataset.obs_dim)
    if obs_dim not in TEACHER_OBS_DIMS:
        raise ValueError(f"DAgger dataset must store a full teacher obs {TEACHER_OBS_DIMS}, got {obs_dim}")
    keep_failed = int(keep_failed_steps)
    lift_w = float(lift_weight)
    if not (math.isfinite(lift_w) and lift_w >= 1.0):
        raise ValueError(f"lift_weight must be a finite float >= 1, got {lift_weight!r}")
    n_envs = int(vec_env.num_envs)
    obs = np.zeros((n_envs, obs_dim), dtype=np.float32)
    ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_act: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_w: list[list[float]] = [[] for _ in range(n_envs)]
    lift_window_steps = 0
    next_seed = int(seed_start)
    episodes_done = 0
    steps = 0
    steps_kept = 0
    steps_dropped = 0
    teacher_steps = 0
    successes = 0
    episode_lengths: list[int] = []
    episode_successes: list[bool] = []
    dr_counts: Dict[str, int] = {}
    while episodes_done < int(n_episodes):
        n_active = min(n_envs, int(n_episodes) - episodes_done)
        active = np.zeros(n_envs, dtype=bool)
        for i in range(n_active):
            dr_name, dr = sample_dr_config(rng, dr_mode, phase_c_dr)
            dr_counts[dr_name] = dr_counts.get(dr_name, 0) + 1
            vec_env.env_method("set_dr_config", dr, indices=[i])
            o, _info = vec_env.env_method(
                "reset", seed=int(next_seed), options={"reset_stage": "ready"}, indices=[i]
            )[0]
            next_seed += 1
            o_arr = np.asarray(o, dtype=np.float32)
            if o_arr.shape != (obs_dim,):
                raise ValueError(f"rollout env obs shape {o_arr.shape} != dataset obs_dim ({obs_dim},)")
            obs[i] = o_arr
            ep_obs[i] = []
            ep_act[i] = []
            ep_w[i] = []
            active[i] = True
        while active.any():
            obs_66d = np.ascontiguousarray(obs[:, :OBSERVATION_SIZE])
            a_teacher = np.asarray(teacher.predict(obs, deterministic=True)[0], dtype=np.float32).reshape(n_envs, -1)
            a_student = np.asarray(student.predict(obs_66d, deterministic=True)[0], dtype=np.float32).reshape(
                n_envs, -1
            )
            use_teacher = rng.random(n_envs) < float(beta)
            actions = np.where(use_teacher[:, None], a_teacher, a_student).astype(np.float32)
            # Targets in the policy's scaled [-1, 1] space (identity for Box(-1, 1, (6,))).
            targets = np.asarray(student.policy.scale_action(a_teacher), dtype=np.float32).reshape(n_envs, -1)
            for i in np.flatnonzero(active):
                ep_obs[i].append(np.array(obs[i], dtype=np.float32, copy=True))  # full obs_priv
                ep_act[i].append(np.array(targets[i], dtype=np.float32, copy=True))
            steps += int(active.sum())
            teacher_steps += int((use_teacher & active).sum())
            new_obs, _rew, dones, infos = vec_env.step(actions)
            for i in np.flatnonzero(active):
                # Weight of the state just labelled, from the state its action led to (one-step lag).
                in_window = int(infos[i].get("stage_idx", 0)) >= 1 and not bool(infos[i].get("has_lifted", False))
                lift_window_steps += int(in_window)
                ep_w[i].append(lift_w if in_window else 1.0)
            for i in range(n_envs):
                if active[i] and bool(dones[i]):
                    active[i] = False
                    episodes_done += 1
                    success = bool(infos[i].get("is_success", False))
                    successes += int(success)
                    n_ep = len(ep_obs[i])
                    n_keep = n_ep if (success or keep_failed <= 0) else min(n_ep, keep_failed)
                    if n_keep > 0:
                        dataset.add_batch(
                            np.stack(ep_obs[i][:n_keep]),
                            np.stack(ep_act[i][:n_keep]),
                            weights=np.asarray(ep_w[i][:n_keep], dtype=np.float32),
                            next_ok=np.arange(n_keep) < n_keep - 1,
                        )
                    steps_kept += n_keep
                    steps_dropped += n_ep - n_keep
                    episode_lengths.append(n_ep)
                    episode_successes.append(success)
                    ep_obs[i] = []
                    ep_act[i] = []
                    ep_w[i] = []
            new_obs_arr = np.asarray(new_obs, dtype=np.float32)
            if new_obs_arr.shape != (n_envs, obs_dim):
                raise ValueError(f"rollout env obs shape {new_obs_arr.shape} != ({n_envs}, {obs_dim})")
            obs = new_obs_arr
    return {
        "episodes": int(episodes_done),
        "steps": int(steps),
        "steps_kept": int(steps_kept),
        "steps_dropped": int(steps_dropped),
        "success_episodes": int(successes),
        "failed_episodes": int(episodes_done - successes),
        "episode_lengths": episode_lengths,
        "episode_successes": episode_successes,
        "teacher_action_frac": float(teacher_steps / max(1, steps)),
        "rollout_success_rate": float(successes / max(1, episodes_done)),
        "lift_window_frac": float(lift_window_steps / max(1, steps)),
        "dr_counts": dr_counts,
        "next_seed": int(next_seed),
    }


def train_student_actor(
    *,
    student: Any,
    optimizer: Any,
    dataset: DAggerDataset,
    epochs: int,
    batch_size: int,
    generator_seed: int,
    smooth_coef: float = 0.0,
) -> float:
    """Regress ``tanh(mean)`` of the SB3 SAC actor onto the teacher actions (+ log-std anchor).

    ``loss = 0.5 * MSE + 0.5 * SmoothL1(beta=0.1) + STD_ANCHOR_COEF * MSE(log_std, STD_ANCHOR_LOG_STD)``
    (the SmoothL1 half is linear beyond 0.1, i.e. robust to the remaining outlier labels)
    ``+ smooth_coef * mean((tanh(mean(o_{t+1})) - tanh(mean(o_t)))^2)`` over rows whose successor is the
    same episode's next step (``dataset.next_ok``) -- the deployment RMS(Δa) metric squared.

    Rows are drawn uniformly (``randperm``, legacy) unless ``dataset.weights`` is non-uniform, in which
    case each epoch draws ``size`` rows with replacement proportional to the weights.
    """
    import torch
    import torch.nn.functional as F

    if dataset.size == 0 or int(epochs) <= 0:
        return float("nan")
    smooth = float(smooth_coef)
    if not (math.isfinite(smooth) and smooth >= 0.0):
        raise ValueError(f"smooth_coef must be a finite float >= 0, got {smooth_coef!r}")
    actor = student.policy.actor
    device = student.device
    n = int(dataset.size)
    # 66D actor obs == obs_91d[:, :OBS_SIZE] (bit-identical prefix of the stored privileged obs).
    obs_all = torch.as_tensor(np.ascontiguousarray(dataset.obs[:n, :OBS_SIZE]), device=device)
    act_all = torch.as_tensor(dataset.act[:n], device=device)
    weights_np = np.asarray(getattr(dataset, "weights", np.ones(dataset.capacity, np.float32))[:n], dtype=np.float64)
    weighted = bool(np.any(weights_np != weights_np[0]))
    weights_t = torch.as_tensor(weights_np, dtype=torch.float64) if weighted else None
    next_ok_t = (
        torch.as_tensor(np.asarray(dataset.next_ok[:n], dtype=bool), device=device) if smooth > 0.0 else None
    )
    bs = max(1, int(batch_size))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(generator_seed))
    student.policy.set_training_mode(True)
    last_epoch_losses: list[float] = []
    try:
        for _epoch in range(int(epochs)):
            if weights_t is not None:
                perm = torch.multinomial(weights_t, n, replacement=True, generator=gen).to(device)
            else:
                perm = torch.randperm(n, generator=gen).to(device)
            last_epoch_losses = []
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                obs_t = obs_all[idx]
                target_act_t = act_all[idx]
                mean_actions, log_std, _ = actor.get_action_dist_params(obs_t)
                pred_det = torch.tanh(mean_actions)
                loss = (
                    0.5 * F.mse_loss(pred_det, target_act_t)
                    + 0.5 * F.smooth_l1_loss(pred_det, target_act_t, beta=SMOOTH_L1_BETA)
                    + STD_ANCHOR_COEF * F.mse_loss(log_std, torch.full_like(log_std, STD_ANCHOR_LOG_STD))
                )
                if next_ok_t is not None:
                    sel = idx[next_ok_t[idx]]
                    if sel.numel() > 0:
                        # next_ok rows always have their successor inside [0, n) (ring wraps only when full).
                        nxt = (sel + 1) % n
                        mean_next, _, _ = actor.get_action_dist_params(obs_all[nxt])
                        mean_cur, _, _ = actor.get_action_dist_params(obs_all[sel])
                        loss = loss + smooth * torch.mean((torch.tanh(mean_next) - torch.tanh(mean_cur)) ** 2)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()
                last_epoch_losses.append(float(loss.detach().cpu().item()))
    finally:
        student.policy.set_training_mode(False)
    return float(np.mean(last_epoch_losses)) if last_epoch_losses else float("nan")


def _critic_action_triplet(obs91_t: Any, a_t: Any, gen: Any) -> Tuple[Any, Any]:
    """``(obs91_3, act_3)``: each state paired with ``a_t``, ``clip(a_t + 0.25 N, -1, 1)`` and ``U(-1, 1)``.

    Noise is drawn from the CPU ``gen`` (deterministic for a given seed) and moved to ``a_t.device``.
    """
    import torch

    noise = torch.randn(tuple(a_t.shape), generator=gen, dtype=a_t.dtype).to(a_t.device)
    a_noisy = torch.clamp(a_t + CRITIC_NOISE_STD * noise, -1.0, 1.0)
    a_rand = torch.empty(tuple(a_t.shape), dtype=a_t.dtype).uniform_(-1.0, 1.0, generator=gen).to(a_t.device)
    obs91_3 = torch.cat([obs91_t, obs91_t, obs91_t], dim=0)
    act_3 = torch.cat([a_t, a_noisy, a_rand], dim=0)
    return obs91_3, act_3


def _teacher_q_targets(teacher: Any, obs91_3: Any, act_3: Any, n_student: int, n_teacher: int) -> Any:
    """Teacher critic targets ``(3B, n_student)``; min-over-heads broadcast if the head counts differ."""
    import torch

    with torch.no_grad():
        t_dev = teacher.device
        q_targ = torch.cat(teacher.policy.critic(obs91_3.to(t_dev), act_3.to(t_dev)), dim=1)
        if int(n_student) != int(n_teacher):
            q_targ = q_targ.min(dim=1, keepdim=True).values.expand(-1, int(n_student))
        return q_targ.to(obs91_3.device)


def distill_student_critic(
    student: Any,
    teacher: Any,
    dataset: DAggerDataset,
    epochs: int,
    batch_size: int = CRITIC_BATCH_SIZE_DEFAULT,
    lr: float = CRITIC_LR_DEFAULT,
    lr_end: float = CRITIC_LR_END_DEFAULT,
    seed: int = 42,
) -> Dict[str, float]:
    """Regress ONLY ``student.policy.critic`` (66D obs) onto the teacher critic (91D or 76D).

    Works identically on a 91D privileged or a 76D Vision-Honest ``dataset.obs_priv`` (``obs91`` below
    stands for whichever teacher obs; ``dataset.obs_dim`` must match the teacher's observation width).
    Per minibatch ``(obs91_t, a_t)`` the critic sees ``3B`` pairs (teacher action / Gaussian-perturbed
    teacher action / uniform random action) and minimises
    ``SmoothL1(cat(Q_student(obs91[:, :66], a)), cat(Q_teacher(obs91, a)), beta=1.0)`` with Adam,
    cosine lr ``lr -> lr_end`` over ``epochs`` and grad-norm clip 5.0. The actor is never touched
    (only critic parameters are in the optimizer; a shared actor/critic parameter is refused).

    Afterwards: ``critic.eval()``, ``critic_target <- critic`` and ``student.gamma = teacher.gamma``.
    Returns ``critic_distill_loss`` (final-epoch mean), ``critic_rmse``, ``critic_q_mean_teacher``,
    ``critic_q_mean_rand``, ``critic_q_gap_rand`` (evaluated deterministically on <= 16384 rows).
    """
    import torch
    import torch.nn.functional as F

    epochs = int(epochs)
    if epochs < 1:
        raise ValueError("critic distillation epochs must be >= 1")
    if int(batch_size) < 1:
        raise ValueError("critic distillation batch_size must be >= 1")
    if not (math.isfinite(float(lr)) and float(lr) > 0.0):
        raise ValueError("critic lr must be a positive finite float")
    if not (math.isfinite(float(lr_end)) and float(lr_end) >= 0.0):
        raise ValueError("critic lr_end must be a finite float >= 0")
    if int(dataset.size) <= 0:
        raise ValueError("critic distillation needs a non-empty dataset")
    if int(dataset.obs_dim) not in TEACHER_OBS_DIMS:
        raise ValueError(f"critic distillation needs a teacher obs {TEACHER_OBS_DIMS}, dataset has {dataset.obs_dim}")
    teacher_space = getattr(teacher, "observation_space", None)
    if teacher_space is not None and tuple(teacher_space.shape) != (int(dataset.obs_dim),):
        raise ValueError(
            f"teacher observation shape {tuple(teacher_space.shape)} != dataset obs_dim ({int(dataset.obs_dim)},)"
        )

    critic = student.policy.critic
    critic_params = list(critic.parameters())
    actor_param_ids = {id(p) for p in student.policy.actor.parameters()}
    if any(id(p) in actor_param_ids for p in critic_params):
        raise ValueError("student critic shares parameters with the actor (share_features_extractor?)")
    n_student = int(critic.n_critics)
    n_teacher = int(teacher.policy.critic.n_critics)
    device = student.device
    n = int(dataset.size)
    bs = max(1, int(batch_size))
    obs_all = torch.as_tensor(dataset.obs_priv[:n], device=device)
    act_all = torch.as_tensor(dataset.target_actions[:n], device=device)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    optimizer = torch.optim.Adam(critic_params, lr=float(lr))
    teacher.policy.eval()
    critic.train()
    last_epoch_losses: list[float] = []
    try:
        for epoch in range(epochs):
            lr_e = cosine_lr(epoch, epochs, float(lr), float(lr_end))
            for group in optimizer.param_groups:
                group["lr"] = lr_e
            perm = torch.randperm(n, generator=gen).to(device)
            last_epoch_losses = []
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                obs91_3, act_3 = _critic_action_triplet(obs_all[idx], act_all[idx], gen)
                q_targ = _teacher_q_targets(teacher, obs91_3, act_3, n_student, n_teacher)
                q_pred = torch.cat(critic(obs91_3[:, :OBS_SIZE], act_3), dim=1)
                loss = F.smooth_l1_loss(q_pred, q_targ, beta=CRITIC_HUBER_BETA)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, CRITIC_GRAD_CLIP)
                optimizer.step()
                last_epoch_losses.append(float(loss.detach().cpu().item()))
    finally:
        critic.eval()
        optimizer.zero_grad(set_to_none=True)

    # Target network == distilled critic; teacher discount (the critic's Q scale depends on it).
    student.policy.critic_target.load_state_dict(critic.state_dict())
    student.gamma = float(teacher.gamma)

    # ---- deterministic evaluation summary (<= CRITIC_EVAL_MAX_ROWS rows).
    eval_gen = torch.Generator(device="cpu")
    eval_gen.manual_seed(int(seed) + 7919)
    if n > CRITIC_EVAL_MAX_ROWS:
        rows = torch.sort(torch.randperm(n, generator=eval_gen)[:CRITIC_EVAL_MAX_ROWS]).values
    else:
        rows = torch.arange(n)
    rows = rows.to(device)
    sq_sum = 0.0
    sq_count = 0
    q_teacher_sum = 0.0
    q_rand_sum = 0.0
    n_eval = 0
    with torch.no_grad():
        for start in range(0, int(rows.shape[0]), bs):
            idx = rows[start : start + bs]
            b = int(idx.shape[0])
            obs91_3, act_3 = _critic_action_triplet(obs_all[idx], act_all[idx], eval_gen)
            q_targ = _teacher_q_targets(teacher, obs91_3, act_3, n_student, n_teacher)
            q_pred = torch.cat(critic(obs91_3[:, :OBS_SIZE], act_3), dim=1)
            sq_sum += float(((q_pred - q_targ) ** 2).double().sum().item())
            sq_count += int(q_pred.numel())
            q_min = q_pred.min(dim=1).values.double()
            q_teacher_sum += float(q_min[:b].sum().item())
            q_rand_sum += float(q_min[2 * b :].sum().item())
            n_eval += b
    q_mean_teacher = q_teacher_sum / max(1, n_eval)
    q_mean_rand = q_rand_sum / max(1, n_eval)
    return {
        "critic_distill_loss": float(np.mean(last_epoch_losses)) if last_epoch_losses else float("nan"),
        "critic_rmse": float(math.sqrt(sq_sum / max(1, sq_count))),
        "critic_q_mean_teacher": float(q_mean_teacher),
        "critic_q_mean_rand": float(q_mean_rand),
        "critic_q_gap_rand": float(q_mean_teacher - q_mean_rand),
        "critic_epochs": int(epochs),
        "critic_eval_rows": int(n_eval),
        "critic_n_critics_student": int(n_student),
        "critic_n_critics_teacher": int(n_teacher),
        "gamma": float(student.gamma),
    }


def apply_distilled_critic_to_zip(
    zip_path: Path, source: Any, gamma: float, env_66d: PureRLPickPlace10HzEnv, device: str
) -> None:
    """Re-save ``zip_path`` with ``source``'s critic / critic_target and ``gamma``.

    Only the critic, critic_target, ``gamma`` and ``environment_version`` change: the zip's actor
    (e.g. the winning DAgger iteration of ``policy_best.zip``) is preserved bit-identically.
    """
    from stable_baselines3 import SAC

    target = SAC.load(str(zip_path), env=env_66d, device=device)  # custom_objects=None
    target.policy.critic.load_state_dict(source.policy.critic.state_dict())
    target.policy.critic_target.load_state_dict(source.policy.critic_target.state_dict())
    target.gamma = float(gamma)
    target.environment_version = ACTOR_ENV_VERSION
    target.save(str(zip_path))


def evaluate_student(
    *,
    student: Any,
    env_66d: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    eval_pool: Optional[EvalWorkerPool],
    eval_workers: int,
    tmp_zip: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    par: Dict[str, Any] = {}
    try:
        if eval_pool is not None:
            student.save(str(tmp_zip))
            par = {"eval_workers": int(eval_workers), "eval_pool": eval_pool, "policy_path": tmp_zip}
        clean, _ = evaluate_policy_on_seeds(
            model=student, environment=env_66d, seeds=seeds, mode_name="clean", dr_config=DRConfig.clean(), **par
        )
        stress, _ = evaluate_policy_on_seeds(
            model=student,
            environment=env_66d,
            seeds=seeds,
            mode_name="std_stress",
            dr_config=DRConfig.eval_standard_stress(),
            **par,
        )
    finally:
        if eval_pool is not None:
            tmp_zip.unlink(missing_ok=True)
    return clean, stress


def detect_teacher_obs_mode(teacher: Any) -> Tuple[str, int]:
    """``(teacher_obs_mode, teacher_obs_dim)`` from a loaded teacher's version + observation shape.

    - ``pure_rl_6dof_10hz_obs91_teacher_v1`` with obs ``(91,)`` -> ``("privileged", 91)``;
    - ``pure_rl_6dof_10hz_obs76_honest_v1`` with obs ``(76,)`` -> ``("privileged_honest", 76)``.

    Any other version (including the 66D student / deploy version) or a version/shape mismatch raises
    ``ValueError``; the action space must be ``(6,)``.
    """
    ver = getattr(teacher, "environment_version", None)
    if ver not in TEACHER_SPECS:
        raise ValueError(
            f"Teacher environment_version={ver!r} is not a teacher version {tuple(TEACHER_SPECS)}"
        )
    obs_mode, obs_dim = TEACHER_SPECS[str(ver)]
    obs_shape = tuple(teacher.observation_space.shape)
    if obs_shape != (obs_dim,):
        raise ValueError(f"Teacher ({ver}) observation shape {obs_shape} != ({obs_dim},)")
    if tuple(teacher.action_space.shape) != (ACTION_DIM,):
        raise ValueError(f"Teacher action shape {tuple(teacher.action_space.shape)} != ({ACTION_DIM},)")
    return obs_mode, int(obs_dim)


def load_teacher(teacher_path: Path | str, device: str) -> Tuple[Any, str, int]:
    """Plain ``SAC.load`` (custom_objects=None) + strict teacher version/shape auto-detection.

    Returns ``(teacher, teacher_obs_mode, teacher_obs_dim)``: ``("privileged", 91)`` for the 91D
    privileged teacher or ``("privileged_honest", 76)`` for the 76D Vision-Honest teacher
    (``detect_teacher_obs_mode``). Anything else -- e.g. a 66D student -- raises ``ValueError``.
    """
    from stable_baselines3 import SAC

    teacher = SAC.load(str(Path(teacher_path).resolve()), device=device)
    teacher_obs_mode, teacher_obs_dim = detect_teacher_obs_mode(teacher)
    return teacher, teacher_obs_mode, teacher_obs_dim


def verify_student_zip(path: Path, env_66d: PureRLPickPlace10HzEnv) -> Dict[str, Any]:
    """Gate-1-style check: ``SAC.load(path, env=env_66d, device="cpu")`` with custom_objects=None."""
    from stable_baselines3 import SAC

    model = SAC.load(str(path), env=env_66d, device="cpu")  # custom_objects=None
    ver = getattr(model, "environment_version", None)
    if ver != ACTOR_ENV_VERSION:
        raise ValueError(f"Student {path.name} environment_version={ver!r} != {ACTOR_ENV_VERSION!r}")
    if tuple(model.observation_space.shape) != (OBSERVATION_SIZE,):
        raise ValueError(f"Student {path.name} observation shape {tuple(model.observation_space.shape)} != (66,)")
    if type(model.policy).__module__.split(".")[0] != "stable_baselines3":
        raise ValueError(f"Student {path.name} policy class is not a standard SB3 policy")
    return {
        "path": str(path),
        "environment_version": ver,
        "policy_class": type(model.policy).__name__,
        "gamma": float(model.gamma),
    }


# ============================================================================ main loop
def run_distillation(
    *,
    teacher_path: Path | str,
    run_name: str,
    config_path: Optional[str | Path] = None,
    iterations: int = 8,
    episodes_per_iter: int = 80,
    epochs_per_iter: int = 25,
    batch_size: int = 512,
    lr: float = 3e-4,
    lr_end: float = LR_END_DEFAULT,
    keep_failed_steps: int = KEEP_FAILED_STEPS_DEFAULT,
    beta_start: float = 0.8,
    beta_end: float = 0.0,
    dr_mode: str = "train_mix",
    n_envs: int = 16,
    eval_workers: int = 15,
    eval_episodes: int = 30,
    n_critics: int = 3,
    net_arch: Sequence[int] | str = (256, 256),
    device: str = "auto",
    seed: int = 42,
    max_dataset: int = 300_000,
    max_steps: int = 300,
    critic_epochs: int = CRITIC_EPOCHS_DEFAULT,
    critic_lr: float = CRITIC_LR_DEFAULT,
    critic_lr_end: float = CRITIC_LR_END_DEFAULT,
    output_root: Optional[Path | str] = None,
    verbose: bool = True,
    honest_privileged_xy: bool = False,
    lift_weight: float = 1.0,
    smooth_coef: float = 0.0,
    collision_weight: float = 2.0,
    phase_c_latency_ms: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Online DAgger: teacher (auto-detected 91D privileged or 76D Vision-Honest) -> standard 66D SB3
    SAC student. Returns the metrics dict (incl. ``teacher_obs_mode`` / ``teacher_obs_dim``).

    ``honest_privileged_xy`` (91D ``privileged`` teacher only, else ``ValueError`` before anything is
    written): the rollout envs use the Vision-Honest 91D masking (cube XY / XY velocity / yaw / margin
    from the vision latch or the jaw pocket), so the teacher labels states it saw honestly.

    ``critic_epochs > 0``: after the actor loop the student critic is distilled from the teacher
    critic (``distill_student_critic``) and written into BOTH ``policy_final.zip`` and
    ``policy_best.zip``; ``critic_epochs = 0`` disables critic distillation.
    """
    import torch
    from stable_baselines3 import SAC

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    # ---------------------------------------------------------------- validation
    if Path(str(run_name)).name != str(run_name) or not str(run_name):
        raise ValueError("run_name must be a plain directory name")
    if int(iterations) < 1 or int(episodes_per_iter) < 1 or int(epochs_per_iter) < 0:
        raise ValueError("iterations/episodes_per_iter must be >= 1 and epochs_per_iter >= 0")
    if not (1 <= int(eval_episodes) <= len(DEV_SEEDS)):
        raise ValueError(f"eval_episodes must be in [1, {len(DEV_SEEDS)}] (DEV_SEEDS only)")
    if dr_mode not in DR_MODES:
        raise ValueError(f"dr_mode must be one of {DR_MODES}")
    if not (0.0 <= float(beta_start) <= 1.0 and 0.0 <= float(beta_end) <= 1.0):
        raise ValueError("beta_start / beta_end must be in [0, 1]")
    if int(n_envs) < 1 or int(eval_workers) < 1 or int(max_steps) < 1 or int(max_dataset) < 1:
        raise ValueError("n_envs, eval_workers, max_steps and max_dataset must be >= 1")
    if not (math.isfinite(float(lr)) and float(lr) > 0.0) or int(batch_size) < 1:
        raise ValueError("lr must be positive and batch_size >= 1")
    if not (math.isfinite(float(lr_end)) and float(lr_end) >= 0.0):
        raise ValueError("lr_end must be a finite float >= 0")
    if int(keep_failed_steps) < 0:
        raise ValueError("keep_failed_steps must be >= 0 (0 = keep every step of failed episodes)")
    if int(critic_epochs) < 0:
        raise ValueError("critic_epochs must be >= 0 (0 = no critic distillation)")
    if not (math.isfinite(float(critic_lr)) and float(critic_lr) > 0.0):
        raise ValueError("critic_lr must be a positive finite float")
    if not (math.isfinite(float(critic_lr_end)) and float(critic_lr_end) >= 0.0):
        raise ValueError("critic_lr_end must be a finite float >= 0")
    if not (math.isfinite(float(lift_weight)) and float(lift_weight) >= 1.0):
        raise ValueError("lift_weight must be a finite float >= 1")
    if not (math.isfinite(float(smooth_coef)) and float(smooth_coef) >= 0.0):
        raise ValueError("smooth_coef must be a finite float >= 0")
    if not (math.isfinite(float(collision_weight)) and float(collision_weight) >= 0.0):
        raise ValueError("collision_weight must be a finite float >= 0")
    arch = parse_net_arch(net_arch)
    cfg_path = None if config_path is None else str(Path(config_path).resolve())
    # Phase C DR of THIS run's --config (every curriculum.phase_c_* key; stock values if omitted).
    phase_c_dr = phase_c_dr_for_config(cfg_path)
    if phase_c_latency_ms is not None:
        lo_ms, hi_ms = (float(v) for v in phase_c_latency_ms)
        if not (0.0 <= lo_ms <= hi_ms <= 200.0):
            raise ValueError("phase_c_latency_ms must satisfy 0 <= lo <= hi <= 200")
        phase_c_dr = dataclasses.replace(phase_c_dr, latency_ms_range=(lo_ms, hi_ms))
    eval_seeds = list(DEV_SEEDS[: int(eval_episodes)])
    assert all(s >= 100 for s in eval_seeds), "Seed 0..9 forbidden in distillation validation"

    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "outputs"
    out_dir = root / str(run_name)
    if out_dir.exists():
        raise FileExistsError(f"Run already exists: {out_dir}")
    # Strict teacher isolation check + obs auto-detection BEFORE anything is written.
    teacher, teacher_obs_mode, teacher_obs_dim = load_teacher(teacher_path, device)
    teacher_version = TEACHER_OBS_MODE_TO_VERSION[teacher_obs_mode]
    honest_privileged_xy = bool(honest_privileged_xy)
    if honest_privileged_xy and teacher_obs_mode != "privileged":
        raise ValueError(
            f"honest_privileged_xy=True requires a 91D 'privileged' teacher, got teacher_obs_mode={teacher_obs_mode!r}"
        )
    out_dir.mkdir(parents=True)

    settings = {
        "teacher": str(Path(teacher_path).resolve()),
        "run_name": str(run_name),
        "config": cfg_path,
        "iterations": int(iterations),
        "episodes_per_iter": int(episodes_per_iter),
        "epochs_per_iter": int(epochs_per_iter),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "lr_end": float(lr_end),
        "lr_schedule": "cosine(lr -> lr_end over iterations)",
        "keep_failed_steps": int(keep_failed_steps),
        "beta_start": float(beta_start),
        "beta_end": float(beta_end),
        "dr_mode": str(dr_mode),
        "phase_c_dr": phase_c_dr.to_dict(),
        "n_envs": int(n_envs),
        "eval_workers": int(eval_workers),
        "eval_episodes": int(eval_episodes),
        "eval_seeds": [int(eval_seeds[0]), int(eval_seeds[-1]) + 1],
        "n_critics": int(n_critics),
        "net_arch": arch,
        "device": str(device),
        "seed": int(seed),
        "max_dataset": int(max_dataset),
        "max_steps": int(max_steps),
        "rollout_seed_base": ROLLOUT_SEED_BASE,
        "teacher_environment_version": teacher_version,
        "teacher_obs_mode": teacher_obs_mode,
        "teacher_obs_dim": int(teacher_obs_dim),
        "honest_privileged_xy": honest_privileged_xy,
        "student_environment_version": ACTOR_ENV_VERSION,
        "lift_weight": float(lift_weight),
        "smooth_coef": float(smooth_coef),
        "collision_weight": float(collision_weight),
        "loss": (
            f"0.5 * mse(tanh(mean), a_teacher) + 0.5 * smooth_l1(tanh(mean), a_teacher, beta={SMOOTH_L1_BETA}) "
            f"+ {STD_ANCHOR_COEF} * mse(log_std, {STD_ANCHOR_LOG_STD})"
            + (f" + {float(smooth_coef)} * mean((tanh(mean_t+1) - tanh(mean_t))^2)" if float(smooth_coef) > 0 else "")
            + (f"; grasp->lift window sampled x{float(lift_weight)}" if float(lift_weight) != 1.0 else "")
        ),
        "critic_epochs": int(critic_epochs),
        "critic_lr": float(critic_lr),
        "critic_lr_end": float(critic_lr_end),
        "critic_batch_size": int(batch_size),
        "critic_loss": (
            f"smooth_l1(cat(Q_student(obs{int(teacher_obs_dim)}[:, :{OBS_SIZE}], a)), "
            f"cat(Q_teacher(obs{int(teacher_obs_dim)}, a)), "
            f"beta={CRITIC_HUBER_BETA}); a in {{a_teacher, clip(a_teacher + {CRITIC_NOISE_STD} N, -1, 1), "
            f"U(-1, 1)}}; cosine lr critic_lr -> critic_lr_end over critic_epochs; clip_grad_norm "
            f"{CRITIC_GRAD_CLIP}; min-over-heads target if n_critics differ"
        ),
        "teacher_gamma": float(teacher.gamma),
    }

    def write_run_config() -> None:
        (out_dir / "run_config.yaml").write_text(
            yaml.safe_dump({"distillation": settings}, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    write_run_config()

    # ---------------------------------------------------------------- models / envs
    env_66d = PureRLPickPlace10HzEnv(config_path=cfg_path, eval_mode=True)
    if env_66d.environment_version != ACTOR_ENV_VERSION:
        env_66d.close()
        raise ValueError(f"66D env version {env_66d.environment_version!r} != {ACTOR_ENV_VERSION!r}")
    vec_env: Any = None
    eval_pool: Optional[EvalWorkerPool] = None
    history: list[Dict[str, Any]] = []
    best_score: Tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
    best_iteration: Optional[int] = None
    steps_kept_total = 0
    steps_dropped_total = 0
    started = time.monotonic()
    try:
        student = SAC(
            "MlpPolicy",
            env_66d,
            policy_kwargs={"net_arch": list(arch), "n_critics": int(n_critics)},
            ent_coef="auto_0.2",
            target_entropy=-3.0,
            buffer_size=1000,  # the student never uses its replay buffer during distillation
            device=device,
            seed=int(seed),
            verbose=0,
        )
        student.environment_version = ACTOR_ENV_VERSION
        optimizer = torch.optim.Adam(student.policy.actor.parameters(), lr=float(lr))

        vec_env = make_rollout_vec_env(
            cfg_path,
            int(n_envs),
            int(max_steps),
            int(seed),
            obs_mode=teacher_obs_mode,
            honest_privileged_xy=honest_privileged_xy,
        )
        vec_env.reset()  # every worker holds a valid episode before env_method resets
        if int(eval_workers) > 1 and len(eval_seeds) > 1:
            eval_pool = EvalWorkerPool(
                n_workers=min(int(eval_workers), len(eval_seeds)),
                config_path=cfg_path,
                eval_mode=True,
                allow_official_seeds=False,
                obs_mode="actor_66d",
            )

        dataset = DAggerDataset(capacity=int(max_dataset), obs_dim=int(teacher_obs_dim))
        rng = np.random.default_rng([int(seed), 0xDA66])
        next_seed = ROLLOUT_SEED_BASE + (int(seed) % 1000) * 100_000
        csv_path = out_dir / "distill_history.csv"
        columns = [
            "iteration",
            "beta",
            "lr",
            "episodes",
            "rollout_steps",
            "steps_kept",
            "steps_dropped",
            "teacher_action_frac",
            "rollout_success_rate",
            "dataset_size",
            "train_loss",
            "clean_success",
            "clean_collision",
            "clean_margin_mm",
            "clean_rms_da",
            "stress_success",
            "stress_collision",
            "stress_margin_mm",
            "stress_rms_da",
            "score_0",
            "score_1",
            "score_2",
            "saved_best",
            "seconds",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(columns)

        log(
            f"DAgger: teacher={Path(teacher_path).name} ({teacher_obs_mode}, {int(teacher_obs_dim)}D"
            + (", honest_privileged_xy" if honest_privileged_xy else "")
            + ") "
            f"-> 66D student {arch} | iters={iterations} "
            f"eps/iter={episodes_per_iter} epochs={epochs_per_iter} dr={dr_mode} n_envs={n_envs} "
            f"eval={len(eval_seeds)} DEV seeds x2 (workers={eval_workers}) | device={student.device} | "
            f"lr={float(lr):g}->{float(lr_end):g} (cosine) keep_failed={int(keep_failed_steps)} "
            f"max_steps={int(max_steps)} | critic_epochs={int(critic_epochs)} "
            f"critic_lr={float(critic_lr):g}->{float(critic_lr_end):g}"
        )
        for k in range(int(iterations)):
            t0 = time.monotonic()
            beta = dagger_beta(k, int(iterations), float(beta_start), float(beta_end))
            lr_k = cosine_lr(k, int(iterations), float(lr), float(lr_end))
            for group in optimizer.param_groups:
                group["lr"] = lr_k
            roll = collect_dagger_episodes(
                vec_env=vec_env,
                teacher=teacher,
                student=student,
                n_episodes=int(episodes_per_iter),
                beta=beta,
                rng=rng,
                dr_mode=dr_mode,
                seed_start=next_seed,
                dataset=dataset,
                keep_failed_steps=int(keep_failed_steps),
                phase_c_dr=phase_c_dr,
                lift_weight=float(lift_weight),
            )
            next_seed = int(roll["next_seed"])
            steps_kept_total += int(roll["steps_kept"])
            steps_dropped_total += int(roll["steps_dropped"])
            loss = train_student_actor(
                student=student,
                optimizer=optimizer,
                dataset=dataset,
                epochs=int(epochs_per_iter),
                batch_size=int(batch_size),
                generator_seed=int(seed) * 1000 + k,
                smooth_coef=float(smooth_coef),
            )
            clean, stress = evaluate_student(
                student=student,
                env_66d=env_66d,
                seeds=eval_seeds,
                eval_pool=eval_pool,
                eval_workers=int(eval_workers),
                tmp_zip=out_dir / "_eval_tmp.zip",
            )
            score = dagger_selection_score(clean, stress, float(collision_weight))
            improved = score > best_score
            if improved:
                best_score = score
                best_iteration = k
                student.save(str(out_dir / "policy_best"))
            dt = time.monotonic() - t0
            rec = {
                "iteration": k,
                "beta": beta,
                "lr": lr_k,
                "episodes": roll["episodes"],
                "rollout_steps": roll["steps"],
                "steps_kept": roll["steps_kept"],
                "steps_dropped": roll["steps_dropped"],
                "teacher_action_frac": roll["teacher_action_frac"],
                "rollout_success_rate": roll["rollout_success_rate"],
                "dataset_size": dataset.size,
                "train_loss": loss,
                "clean_success": clean["success_rate"],
                "clean_collision": clean["collision_rate"],
                "clean_margin_mm": clean["mean_margin_mm"],
                "clean_rms_da": clean["mean_rms_da"],
                "stress_success": stress["success_rate"],
                "stress_collision": stress["collision_rate"],
                "stress_margin_mm": stress["mean_margin_mm"],
                "stress_rms_da": stress["mean_rms_da"],
                "score_0": score[0],
                "score_1": score[1],
                "score_2": score[2],
                "saved_best": int(improved),
                "seconds": dt,
            }
            history.append({**rec, "dr_counts": roll["dr_counts"]})
            with csv_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([rec[c] for c in columns])
            log(
                f"  [DAgger {k + 1}/{iterations}] beta={beta:.2f} lr={lr_k:.2e} steps={roll['steps']} "
                f"kept={roll['steps_kept']} dropped={roll['steps_dropped']} "
                f"teacher_frac={roll['teacher_action_frac']:.2f} roll_succ={100 * roll['rollout_success_rate']:4.1f}% "
                f"lift_win={100 * roll['lift_window_frac']:4.1f}% "
                f"|D|={dataset.size} loss={loss:.5f} | Clean={100 * clean['success_rate']:5.1f}% "
                f"col={100 * clean['collision_rate']:4.1f}% rms_da={float(clean['mean_rms_da']):.4f} | "
                f"Stress={100 * stress['success_rate']:5.1f}% col={100 * stress['collision_rate']:4.1f}% "
                f"rms_da={float(stress['mean_rms_da']):.4f} | score={score} ({dt:.1f}s)"
                + (" *NEW BEST*" if improved else "")
            )

        # ---------------------------------------------------------------- critic distillation
        critic_metrics: Dict[str, Any] = {key: None for key in CRITIC_METRIC_KEYS}
        critic_applied_to: list[str] = []
        critic_seconds = 0.0
        if int(critic_epochs) > 0 and dataset.size > 0:
            t_c = time.monotonic()
            critic_metrics = distill_student_critic(
                student=student,
                teacher=teacher,
                dataset=dataset,
                epochs=int(critic_epochs),
                batch_size=int(batch_size),
                lr=float(critic_lr),
                lr_end=float(critic_lr_end),
                seed=int(seed),
            )
            critic_seconds = time.monotonic() - t_c
            log(
                f"  [Critic distill] epochs={int(critic_epochs)} lr={float(critic_lr):g}->{float(critic_lr_end):g} "
                f"|D|={dataset.size} loss={critic_metrics['critic_distill_loss']:.5f} "
                f"rmse={critic_metrics['critic_rmse']:.5f} Q(a_teacher)={critic_metrics['critic_q_mean_teacher']:.4f} "
                f"Q(a_rand)={critic_metrics['critic_q_mean_rand']:.4f} gap={critic_metrics['critic_q_gap_rand']:.4f} "
                f"gamma={float(student.gamma):g} ({critic_seconds:.1f}s)"
            )
        elif int(critic_epochs) > 0:
            log("  [Critic distill] skipped: empty DAgger dataset")

        final_zip = out_dir / "policy_final.zip"
        best_zip = out_dir / "policy_best.zip"
        student.environment_version = ACTOR_ENV_VERSION
        student.save(str(out_dir / "policy_final"))
        if critic_metrics["critic_distill_loss"] is not None:
            critic_applied_to.append(final_zip.name)
            # policy_best.zip holds the WINNING iteration's actor (the in-memory student holds the
            # final one): transplant only critic / critic_target / gamma, keep its actor bit-identical.
            if best_zip.is_file() and best_zip.resolve() != final_zip.resolve():
                apply_distilled_critic_to_zip(best_zip, student, float(teacher.gamma), env_66d, str(device))
                critic_applied_to.append(best_zip.name)
        verified = [verify_student_zip(final_zip, env_66d)]
        if best_zip.is_file():
            verified.append(verify_student_zip(best_zip, env_66d))
        critic_summary: Dict[str, Any] = {
            "critic_epochs": int(critic_epochs),
            "critic_lr": float(critic_lr),
            "critic_lr_end": float(critic_lr_end),
            **{key: critic_metrics.get(key) for key in CRITIC_METRIC_KEYS},
            "critic_applied_to": critic_applied_to,
            "critic_seconds": float(critic_seconds),
            "gamma": float(student.gamma),
        }
        settings.update(critic_summary)
        write_run_config()
        elapsed = time.monotonic() - started
        metrics: Dict[str, Any] = {
            "run_name": str(run_name),
            "environment_version": ACTOR_ENV_VERSION,
            "teacher": str(Path(teacher_path).resolve()),
            "teacher_environment_version": teacher_version,
            "teacher_obs_mode": teacher_obs_mode,
            "teacher_obs_dim": int(teacher_obs_dim),
            "honest_privileged_xy": honest_privileged_xy,
            "iterations": int(iterations),
            "dataset_size": int(dataset.size),
            "dataset_total_added": int(dataset.total_added),
            "steps_kept_total": int(steps_kept_total),
            "steps_dropped_total": int(steps_dropped_total),
            "keep_failed_steps": int(keep_failed_steps),
            "dr_mode": str(dr_mode),
            "lr": float(lr),
            "lr_end": float(lr_end),
            "best_iteration": best_iteration,
            "best_score": list(best_score) if best_iteration is not None else None,
            "policy_best": str(best_zip) if best_zip.is_file() else None,
            "policy_final": str(final_zip),
            "verified_cpu_load": verified,
            **critic_summary,
            "teacher_gamma": float(teacher.gamma),
            "seconds": elapsed,
            "history": history,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        log(
            f"Saved: {final_zip}" + (f" | best: {best_zip} (iter {best_iteration})" if best_zip.is_file() else "")
            + f" | steps kept={steps_kept_total} dropped={steps_dropped_total}"
            + (
                f" | critic distilled into {', '.join(critic_applied_to)} "
                f"(critic_epochs={int(critic_epochs)} loss={critic_summary['critic_distill_loss']:.5f} "
                f"rmse={critic_summary['critic_rmse']:.5f} q_teacher={critic_summary['critic_q_mean_teacher']:.4f} "
                f"q_rand={critic_summary['critic_q_mean_rand']:.4f} gap={critic_summary['critic_q_gap_rand']:.4f})"
                if critic_applied_to
                else f" | critic distillation off (critic_epochs={int(critic_epochs)})"
            )
        )
        return metrics
    finally:
        if eval_pool is not None:
            eval_pool.close()
        if vec_env is not None:
            vec_env.close()
        env_66d.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Online DAgger: privileged 91D / Vision-Honest 76D SAC teacher -> standard 66D SB3 SAC "
        "student (Plan B)."
    )
    parser.add_argument(
        "--teacher",
        required=True,
        help="Teacher .zip, auto-detected: obs91_teacher_v1 (91D) or obs76_honest_v1 (76D)",
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: pure_rl/config.yaml)")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--episodes-per-iter", type=int, default=80)
    parser.add_argument("--epochs-per-iter", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4, help="Distillation lr at iteration 0")
    parser.add_argument(
        "--lr-end", type=float, default=LR_END_DEFAULT, help="Cosine-annealed lr at the last iteration"
    )
    parser.add_argument(
        "--keep-failed-steps",
        type=int,
        default=KEEP_FAILED_STEPS_DEFAULT,
        help="Failed episodes contribute only their first K labelled steps (0 = keep all); "
        "successful episodes are always kept in full.",
    )
    parser.add_argument("--beta-start", type=float, default=0.8)
    parser.add_argument("--beta-end", type=float, default=0.0)
    parser.add_argument(
        "--dr-mode",
        choices=DR_MODES,
        default="train_mix",
        help="clean | train_mix (40/40/20 Clean/Std/PhaseC) | phase_c (100%% PhaseC) | "
        "polish_mix (25/25/35/15 Clean/Std/PhaseC/Clean-EmptyGrip); Phase C DR comes from --config "
        "curriculum.phase_c_*",
    )
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=15)
    parser.add_argument("--eval-episodes", type=int, default=30, help="First N DEV seeds (100..129)")
    parser.add_argument("--n-critics", type=int, default=3)
    parser.add_argument("--net-arch", default="256,256")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dataset", type=int, default=300_000)
    parser.add_argument("--max-steps", type=int, default=300, help="Rollout episode horizon (<= 300)")
    parser.add_argument(
        "--critic-epochs",
        type=int,
        default=CRITIC_EPOCHS_DEFAULT,
        help="Epochs of teacher->student critic distillation after the DAgger loop (0 = disabled)",
    )
    parser.add_argument("--critic-lr", type=float, default=CRITIC_LR_DEFAULT, help="Critic distillation lr (epoch 0)")
    parser.add_argument(
        "--critic-lr-end", type=float, default=CRITIC_LR_END_DEFAULT, help="Cosine-annealed critic lr at the last epoch"
    )
    parser.add_argument(
        "--honest-privileged-xy",
        action="store_true",
        default=False,
        help="91D privileged teacher only: rollout envs use the Vision-Honest 91D masking (cube XY / XY vel / "
        "yaw / margin from the vision latch or the jaw pocket, never ground truth)",
    )
    parser.add_argument(
        "--lift-weight",
        type=float,
        default=1.0,
        help="Sampling weight (>= 1) of grasp->lift window states (stage>=1, not yet lifted); 1 = uniform",
    )
    parser.add_argument(
        "--smooth-coef",
        type=float,
        default=0.0,
        help="Weight of mean((tanh(mean_t+1) - tanh(mean_t))^2) over consecutive steps (0 = off)",
    )
    parser.add_argument(
        "--collision-weight",
        type=float,
        default=2.0,
        help="Collision penalty in the best-iteration score[0] (2.0 = legacy validation score)",
    )
    parser.add_argument(
        "--phase-c-latency-ms",
        default=None,
        help="Override the Phase C rollout latency range 'LO,HI' in ms (default: from --config)",
    )
    args = parser.parse_args()

    teacher_path = Path(args.teacher).expanduser().resolve()
    if not teacher_path.is_file():
        parser.error(f"--teacher file not found: {teacher_path}")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.keep_failed_steps < 0:
        parser.error("--keep-failed-steps must be >= 0 (0 = keep all)")
    if not (math.isfinite(args.lr_end) and args.lr_end >= 0.0):
        parser.error("--lr-end must be a finite float >= 0")
    if args.critic_epochs < 0:
        parser.error("--critic-epochs must be >= 0 (0 = disabled)")
    if not (math.isfinite(args.critic_lr) and args.critic_lr > 0.0):
        parser.error("--critic-lr must be a positive finite float")
    if not (math.isfinite(args.critic_lr_end) and args.critic_lr_end >= 0.0):
        parser.error("--critic-lr-end must be a finite float >= 0")
    if not (math.isfinite(args.lift_weight) and args.lift_weight >= 1.0):
        parser.error("--lift-weight must be a finite float >= 1")
    if not (math.isfinite(args.smooth_coef) and args.smooth_coef >= 0.0):
        parser.error("--smooth-coef must be a finite float >= 0")
    if not (math.isfinite(args.collision_weight) and args.collision_weight >= 0.0):
        parser.error("--collision-weight must be a finite float >= 0")
    latency_ms: Optional[Tuple[float, float]] = None
    if args.phase_c_latency_ms is not None:
        try:
            lo_s, hi_s = args.phase_c_latency_ms.split(",")
            latency_ms = (float(lo_s), float(hi_s))
        except ValueError:
            parser.error("--phase-c-latency-ms must be 'LO,HI' (ms)")
        if not (0.0 <= latency_ms[0] <= latency_ms[1] <= 200.0):
            parser.error("--phase-c-latency-ms must satisfy 0 <= LO <= HI <= 200")
    try:
        net_arch = parse_net_arch(args.net_arch)
    except ValueError as exc:
        parser.error(str(exc))
    run_distillation(
        teacher_path=teacher_path,
        run_name=args.run_name,
        config_path=args.config,
        iterations=args.iterations,
        episodes_per_iter=args.episodes_per_iter,
        epochs_per_iter=args.epochs_per_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        keep_failed_steps=args.keep_failed_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        dr_mode=args.dr_mode,
        n_envs=args.n_envs,
        eval_workers=args.eval_workers,
        eval_episodes=args.eval_episodes,
        n_critics=args.n_critics,
        net_arch=net_arch,
        device=args.device,
        seed=args.seed,
        max_dataset=args.max_dataset,
        max_steps=args.max_steps,
        critic_epochs=args.critic_epochs,
        critic_lr=args.critic_lr,
        critic_lr_end=args.critic_lr_end,
        honest_privileged_xy=bool(args.honest_privileged_xy),
        lift_weight=float(args.lift_weight),
        smooth_coef=float(args.smooth_coef),
        collision_weight=float(args.collision_weight),
        phase_c_latency_ms=latency_ms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
