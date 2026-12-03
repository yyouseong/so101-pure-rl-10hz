"""DAgger from a privileged SAC teacher to a deployable SAC actor.

Rollouts use the same observation latency as training. The teacher acts on the
first iteration, then the student acts while the teacher labels visited states.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import yaml

from . import PROJECT_ROOT
from .timing import MAX_STEPS
from .env import DRConfig, PureRLPickPlace20HzEnv, load_config
from .evaluate import DEV_SEEDS, EvalWorkerPool, evaluate_policy_on_seeds
from .observation import ACTOR_ENV_VERSION, ACTOR_OBS_SIZE, PRIVILEGED_OBS_SIZE, TEACHER_ENV_VERSION
from .train import _compute_validation_score

ROLLOUT_SEED_BASE = 30000
ACTION_DIM = 6
# Legacy loss constants, kept only for the B7 comparison (``--loss legacy``); the default is plain MSE.
LEGACY_STD_ANCHOR_LOG_STD = -2.2
LEGACY_STD_ANCHOR_COEF = 0.01
LEGACY_SMOOTH_L1_BETA = 0.1
LOSSES = ("mse", "legacy")
KEEP_FAILED_STEPS_DEFAULT = 0  # DAgger aggregates all visited states by default
LR_END_DEFAULT = 3e-5
OBS_SIZE = ACTOR_OBS_SIZE  # 57D actor obs == obs_priv[:, :OBS_SIZE] (bit-identical prefix of the 85D obs)


# ============================================================================ helpers
def dagger_beta(iteration: int) -> float:
    """Use the redesign's DAgger schedule: expert first, learner thereafter."""
    return float(iteration == 0)


def cosine_lr(k: int, iterations: int, lr: float, lr_end: float) -> float:
    """Cosine-annealed distillation lr: ``lr`` at k=0 -> ``lr_end`` at k=iterations-1."""
    if int(iterations) <= 1:
        return float(lr)
    t = min(1.0, max(0.0, float(k) / float(int(iterations) - 1)))
    return float(lr_end + 0.5 * (float(lr) - float(lr_end)) * (1.0 + math.cos(math.pi * t)))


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

    ``obs_priv`` (``(capacity, obs_dim)`` float32) is the FULL teacher observation (``obs_dim = PRIVILEGED_OBS_SIZE``,
    the privileged teacher); the student's 57D actor input is
    its bit-identical prefix ``obs_priv[:, :OBS_SIZE]`` (exposed as the zero-copy view ``actor_obs``), so
    nothing is stored twice. ``target_actions`` (``(capacity, 6)`` float32) are the teacher's actions in
    the policy's scaled ``[-1, 1]`` space. ``obs``
    / ``act`` are zero-copy aliases of ``obs_priv`` / ``target_actions`` (same arrays).
    """

    def __init__(self, capacity: int, obs_dim: int = PRIVILEGED_OBS_SIZE, act_dim: int = ACTION_DIM) -> None:
        if int(capacity) <= 0:
            raise ValueError("capacity must be positive")
        if int(obs_dim) < OBS_SIZE:
            raise ValueError(f"obs_dim must be >= {OBS_SIZE} (the 57D actor obs is its prefix)")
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
    def act(self) -> np.ndarray:
        return self.target_actions

    @property
    def actor_obs(self) -> np.ndarray:
        """View (no copy) of the 57D actor observations: ``obs_priv[:, :OBS_SIZE]``."""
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
    config_path: Optional[str], seed_offset: int
) -> Callable[[], PureRLPickPlace20HzEnv]:
    def _init() -> PureRLPickPlace20HzEnv:
        return PureRLPickPlace20HzEnv(
            config_path=config_path,
            eval_mode=False,
            seed_offset=seed_offset,
            obs_mode="privileged",
        )

    return _init


def make_rollout_vec_env(
    config_path: Optional[str],
    n_envs: int,
    seed: int,
) -> Any:
    """``DummyVecEnv`` for ``n_envs == 1`` else ``SubprocVecEnv`` (``spawn``) of 85D teacher-obs envs."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    base = ROLLOUT_SEED_BASE + (int(seed) % 1000) * 1000
    fns = [_make_rollout_env_fn(config_path, base + rank) for rank in range(int(n_envs))]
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
    seed_start: int,
    dataset: DAggerDataset,
    keep_failed_steps: int = KEEP_FAILED_STEPS_DEFAULT,
    lift_weight: float = 1.0,
) -> Dict[str, Any]:
    """Collect ``n_episodes`` full ``ready`` episodes; label every visited state with the teacher.

    ``lift_weight`` (>= 1): sampling weight of the grasp -> lift window, i.e. steps whose resulting
    state has ``stage_idx >= 2`` (both jaws hold the cube, reward v14+) while ``has_lifted`` is still False -- the window of
    the dominant student failures (grasp without valid lift / drag-in). 1.0 = uniform (legacy).

    Each step: ``a_teacher = teacher(obs_priv)``, ``a_student = student(obs_priv[:, :ACTOR_OBS_SIZE])``; the executed
    action is ``a_teacher`` with probability ``beta`` (per env, per step), else ``a_student``.
    ``obs_priv`` is the 85D teacher observation (``dataset.obs_dim``); every reset / step observation is
    validated against it.

    Labelled ``(obs_priv, target_action)`` pairs (full teacher obs; the actor input is its
    ``[:ACTOR_OBS_SIZE]`` prefix) are buffered PER ENV / PER EPISODE and only written to
    ``dataset`` when that episode finishes: a successful episode (``info["is_success"]``) contributes
    ALL of its steps; a failed one contributes all steps if ``keep_failed_steps <= 0`` else only its
    FIRST ``keep_failed_steps`` steps (the rest are counted as ``steps_dropped``). The per-env buffer
    is cleared on ``done`` and on every reset, so consecutive episodes never bleed together.
    """
    if int(seed_start) < ROLLOUT_SEED_BASE:
        raise ValueError(f"DAgger rollout seeds must be >= {ROLLOUT_SEED_BASE} (Seed 0..9 sealed)")
    obs_dim = int(dataset.obs_dim)
    if obs_dim != PRIVILEGED_OBS_SIZE:
        raise ValueError(f"DAgger dataset must store the full teacher obs ({PRIVILEGED_OBS_SIZE}), got {obs_dim}")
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
    while episodes_done < int(n_episodes):
        n_active = min(n_envs, int(n_episodes) - episodes_done)
        active = np.zeros(n_envs, dtype=bool)
        for i in range(n_active):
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
            actor_obs = np.ascontiguousarray(obs[:, :ACTOR_OBS_SIZE])
            a_teacher = np.asarray(teacher.predict(obs, deterministic=True)[0], dtype=np.float32).reshape(n_envs, -1)
            a_student = np.asarray(student.predict(actor_obs, deterministic=True)[0], dtype=np.float32).reshape(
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
                in_window = int(infos[i].get("stage_idx", 0)) >= 2 and not bool(infos[i].get("has_lifted", False))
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
    loss_kind: str = "mse",
) -> float:
    """Regress the student's deterministic action ``tanh(mean)`` onto the teacher's action at each
    visited state (DAgger, Ross et al. 2011).

    ``mse`` (default): ``MSE(tanh(mean), a_teacher)`` only.
    ``legacy`` (B7 comparison only): ``0.5 * MSE + 0.5 * SmoothL1(beta=0.1) + 0.01 * MSE(log_std, -2.2)``.
    Optional ``+ smooth_coef * mean((tanh(mean(o_{t+1})) - tanh(mean(o_t)))^2)`` over rows whose successor is the
    same episode's next step (``dataset.next_ok``) -- the deployment RMS(Δa) metric squared.

    Rows are drawn uniformly (``randperm``, legacy) unless ``dataset.weights`` is non-uniform, in which
    case each epoch draws ``size`` rows with replacement proportional to the weights.
    """
    import torch
    import torch.nn.functional as F

    if loss_kind not in LOSSES:
        raise ValueError(f"loss_kind must be one of {LOSSES}, got {loss_kind!r}")
    if dataset.size == 0 or int(epochs) <= 0:
        return float("nan")
    smooth = float(smooth_coef)
    if not (math.isfinite(smooth) and smooth >= 0.0):
        raise ValueError(f"smooth_coef must be a finite float >= 0, got {smooth_coef!r}")
    actor = student.policy.actor
    device = student.device
    n = int(dataset.size)
    # 57D actor obs == obs_priv[:, :OBS_SIZE] (bit-identical prefix of the stored privileged obs).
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
                if loss_kind == "mse":
                    loss = F.mse_loss(pred_det, target_act_t)
                else:
                    loss = (
                        0.5 * F.mse_loss(pred_det, target_act_t)
                        + 0.5 * F.smooth_l1_loss(pred_det, target_act_t, beta=LEGACY_SMOOTH_L1_BETA)
                        + LEGACY_STD_ANCHOR_COEF
                        * F.mse_loss(log_std, torch.full_like(log_std, LEGACY_STD_ANCHOR_LOG_STD))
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


def evaluate_student(
    *,
    student: Any,
    actor_env: PureRLPickPlace20HzEnv,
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
            model=student, environment=actor_env, seeds=seeds, mode_name="clean", dr_config=DRConfig.clean(), **par
        )
        stress, _ = evaluate_policy_on_seeds(
            model=student,
            environment=actor_env,
            seeds=seeds,
            mode_name="latency",
            dr_config=DRConfig.latency(),
            **par,
        )
    finally:
        if eval_pool is not None:
            tmp_zip.unlink(missing_ok=True)
    return clean, stress


def load_teacher(teacher_path: Path | str, device: str) -> Any:
    """Plain ``SAC.load`` (custom_objects=None) + strict teacher version / shape check.

    The teacher must carry ``environment_version == TEACHER_ENV_VERSION`` with the privileged observation
    and a ``(6,)`` action space; anything else -- e.g. a 57D student -- raises ``ValueError``.
    """
    from stable_baselines3 import SAC

    teacher = SAC.load(str(Path(teacher_path).resolve()), device=device)
    ver = getattr(teacher, "environment_version", None)
    if ver != TEACHER_ENV_VERSION:
        raise ValueError(f"Teacher environment_version={ver!r} != {TEACHER_ENV_VERSION!r}")
    obs_shape = tuple(teacher.observation_space.shape)
    if obs_shape != (PRIVILEGED_OBS_SIZE,):
        raise ValueError(f"Teacher ({ver}) observation shape {obs_shape} != ({PRIVILEGED_OBS_SIZE},)")
    if tuple(teacher.action_space.shape) != (ACTION_DIM,):
        raise ValueError(f"Teacher action shape {tuple(teacher.action_space.shape)} != ({ACTION_DIM},)")
    return teacher


def verify_student_zip(path: Path, actor_env: PureRLPickPlace20HzEnv) -> Dict[str, Any]:
    """Gate-1-style check: ``SAC.load(path, env=actor_env, device="cpu")`` with custom_objects=None."""
    from stable_baselines3 import SAC

    model = SAC.load(str(path), env=actor_env, device="cpu")  # custom_objects=None
    ver = getattr(model, "environment_version", None)
    if ver != ACTOR_ENV_VERSION:
        raise ValueError(f"Student {path.name} environment_version={ver!r} != {ACTOR_ENV_VERSION!r}")
    if tuple(model.observation_space.shape) != (ACTOR_OBS_SIZE,):
        raise ValueError(f"Student {path.name} observation shape {tuple(model.observation_space.shape)} != ({ACTOR_OBS_SIZE},)")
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
    n_envs: int = 16,
    eval_workers: int = 15,
    eval_episodes: int = 30,
    n_critics: int | None = None,
    net_arch: Sequence[int] | str | None = None,
    device: str = "cpu",
    seed: int = 42,
    max_dataset: int = 300_000,
    output_root: Optional[Path | str] = None,
    verbose: bool = True,
    lift_weight: float = 1.0,
    smooth_coef: float = 0.0,
    loss_kind: str = "mse",
) -> Dict[str, Any]:
    """Online DAgger: 85D privileged teacher -> standard 57D SB3 SAC student (actor only).

    Returns the metrics dict.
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
    if int(n_envs) < 1 or int(eval_workers) < 1 or int(max_dataset) < 1:
        raise ValueError("n_envs, eval_workers and max_dataset must be >= 1")
    if not (math.isfinite(float(lr)) and float(lr) > 0.0) or int(batch_size) < 1:
        raise ValueError("lr must be positive and batch_size >= 1")
    if not (math.isfinite(float(lr_end)) and float(lr_end) >= 0.0):
        raise ValueError("lr_end must be a finite float >= 0")
    if int(keep_failed_steps) < 0:
        raise ValueError("keep_failed_steps must be >= 0 (0 = keep every step of failed episodes)")
    if not (math.isfinite(float(lift_weight)) and float(lift_weight) >= 1.0):
        raise ValueError("lift_weight must be a finite float >= 1")
    if not (math.isfinite(float(smooth_coef)) and float(smooth_coef) >= 0.0):
        raise ValueError("smooth_coef must be a finite float >= 0")
    training = load_config(config_path)["training"]
    arch = parse_net_arch(net_arch if net_arch is not None else training["network_architecture"])
    cfg_path = None if config_path is None else str(Path(config_path).resolve())
    eval_seeds = list(DEV_SEEDS[: int(eval_episodes)])
    assert all(s >= 100 for s in eval_seeds), "Seed 0..9 forbidden in distillation validation"

    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "outputs"
    out_dir = root / str(run_name)
    if out_dir.exists():
        raise FileExistsError(f"Run already exists: {out_dir}")
    # Strict teacher isolation check BEFORE anything is written.
    teacher = load_teacher(teacher_path, device)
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
        "n_envs": int(n_envs),
        "eval_workers": int(eval_workers),
        "eval_episodes": int(eval_episodes),
        "eval_seeds": [int(eval_seeds[0]), int(eval_seeds[-1]) + 1],
        "n_critics": n_critics,
        "net_arch": arch,
        "device": str(device),
        "seed": int(seed),
        "max_dataset": int(max_dataset),
        "max_steps": MAX_STEPS,
        "rollout_seed_base": ROLLOUT_SEED_BASE,
        "teacher_environment_version": TEACHER_ENV_VERSION,
        "student_environment_version": ACTOR_ENV_VERSION,
        "lift_weight": float(lift_weight),
        "smooth_coef": float(smooth_coef),
        "loss_kind": loss_kind,
        "loss": (
            ("mse(tanh(mean), a_teacher)" if loss_kind == "mse" else
             f"0.5 * mse(tanh(mean), a_teacher) + 0.5 * smooth_l1(tanh(mean), a_teacher, beta={LEGACY_SMOOTH_L1_BETA}) "
             f"+ {LEGACY_STD_ANCHOR_COEF} * mse(log_std, {LEGACY_STD_ANCHOR_LOG_STD})")
            + (f" + {float(smooth_coef)} * mean((tanh(mean_t+1) - tanh(mean_t))^2)" if float(smooth_coef) > 0 else "")
            + (f"; grasp->lift window sampled x{float(lift_weight)}" if float(lift_weight) != 1.0 else "")
        ),
        "teacher_gamma": float(teacher.gamma),
    }

    def write_run_config() -> None:
        (out_dir / "run_config.yaml").write_text(
            yaml.safe_dump({"distillation": settings}, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    write_run_config()

    # ---------------------------------------------------------------- models / envs
    actor_env = PureRLPickPlace20HzEnv(config_path=cfg_path, eval_mode=True)
    if actor_env.environment_version != ACTOR_ENV_VERSION:
        actor_env.close()
        raise ValueError(f"57D env version {actor_env.environment_version!r} != {ACTOR_ENV_VERSION!r}")
    vec_env: Any = None
    eval_pool: Optional[EvalWorkerPool] = None
    history: list[Dict[str, Any]] = []
    best_score: Tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
    best_iteration: Optional[int] = None
    steps_kept_total = 0
    steps_dropped_total = 0
    started = time.monotonic()
    try:
        policy_kwargs = {"net_arch": arch}
        if n_critics is not None:
            policy_kwargs["n_critics"] = int(n_critics)
        student = SAC(
            "MlpPolicy",
            actor_env,
            policy_kwargs=policy_kwargs,
            ent_coef=training["ent_coef"],
            gamma=training["gamma"],
            tau=training["tau"],
            buffer_size=1000,  # the student never uses its replay buffer during distillation
            device=device,
            seed=int(seed),
            verbose=0,
        )
        student.environment_version = ACTOR_ENV_VERSION
        optimizer = torch.optim.Adam(student.policy.actor.parameters(), lr=float(lr))

        vec_env = make_rollout_vec_env(cfg_path, int(n_envs), int(seed))
        vec_env.reset()  # every worker holds a valid episode before env_method resets
        if int(eval_workers) > 1 and len(eval_seeds) > 1:
            eval_pool = EvalWorkerPool(
                n_workers=min(int(eval_workers), len(eval_seeds)),
                config_path=cfg_path,
                eval_mode=True,
                allow_official_seeds=False,
                obs_mode="actor",
            )

        dataset = DAggerDataset(capacity=int(max_dataset), obs_dim=PRIVILEGED_OBS_SIZE)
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
            f"DAgger: teacher={Path(teacher_path).name} (privileged, {PRIVILEGED_OBS_SIZE}D) "
            f"-> 57D student {arch} | iters={iterations} "
            f"eps/iter={episodes_per_iter} epochs={epochs_per_iter} latency=on n_envs={n_envs} "
            f"eval={len(eval_seeds)} DEV seeds x2 (workers={eval_workers}) | device={student.device} | "
            f"lr={float(lr):g}->{float(lr_end):g} (cosine) keep_failed={int(keep_failed_steps)} "
            f"max_steps={MAX_STEPS}"
        )
        for k in range(int(iterations)):
            t0 = time.monotonic()
            beta = dagger_beta(k)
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
                seed_start=next_seed,
                dataset=dataset,
                keep_failed_steps=int(keep_failed_steps),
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
                loss_kind=loss_kind,
            )
            clean, stress = evaluate_student(
                student=student,
                actor_env=actor_env,
                seeds=eval_seeds,
                eval_pool=eval_pool,
                eval_workers=int(eval_workers),
                tmp_zip=out_dir / "_eval_tmp.zip",
            )
            score = _compute_validation_score(clean, stress)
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
            history.append(rec)
            with csv_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([rec[c] for c in columns])
            log(
                f"  [DAgger {k + 1}/{iterations}] beta={beta:.2f} lr={lr_k:.2e} steps={roll['steps']} "
                f"kept={roll['steps_kept']} dropped={roll['steps_dropped']} "
                f"teacher_frac={roll['teacher_action_frac']:.2f} roll_succ={100 * roll['rollout_success_rate']:4.1f}% "
                f"lift_win={100 * roll['lift_window_frac']:4.1f}% "
                f"|D|={dataset.size} loss={loss:.5f} | Clean={100 * clean['success_rate']:5.1f}% "
                f"col={100 * clean['collision_rate']:4.1f}% rms_da={float(clean['mean_rms_da']):.4f} | "
                f"Latency={100 * stress['success_rate']:5.1f}% col={100 * stress['collision_rate']:4.1f}% "
                f"rms_da={float(stress['mean_rms_da']):.4f} | score={score} ({dt:.1f}s)"
                + (" *NEW BEST*" if improved else "")
            )
            if not improved:
                break

        final_zip = out_dir / "policy_final.zip"
        best_zip = out_dir / "policy_best.zip"
        student.environment_version = ACTOR_ENV_VERSION
        student.save(str(out_dir / "policy_final"))
        verified = [verify_student_zip(final_zip, actor_env)]
        if best_zip.is_file():
            verified.append(verify_student_zip(best_zip, actor_env))
        elapsed = time.monotonic() - started
        metrics: Dict[str, Any] = {
            "run_name": str(run_name),
            "environment_version": ACTOR_ENV_VERSION,
            "teacher": str(Path(teacher_path).resolve()),
            "teacher_environment_version": TEACHER_ENV_VERSION,
            "iterations": len(history),
            "dataset_size": int(dataset.size),
            "dataset_total_added": int(dataset.total_added),
            "steps_kept_total": int(steps_kept_total),
            "steps_dropped_total": int(steps_dropped_total),
            "keep_failed_steps": int(keep_failed_steps),
            "lr": float(lr),
            "lr_end": float(lr_end),
            "best_iteration": best_iteration,
            "best_score": list(best_score) if best_iteration is not None else None,
            "policy_best": str(best_zip) if best_zip.is_file() else None,
            "policy_final": str(final_zip),
            "verified_cpu_load": verified,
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
        )
        return metrics
    finally:
        if eval_pool is not None:
            eval_pool.close()
        if vec_env is not None:
            vec_env.close()
        actor_env.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Online DAgger: privileged 85D SAC teacher -> standard 57D SB3 SAC student (Plan B)."
    )
    parser.add_argument(
        "--teacher",
        required=True,
        help="Teacher .zip (environment_version pure_rl_6dof_20hz_teacher_v8, 85D obs)",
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
    parser.add_argument("--n-envs", type=int, default=None, help="Rollout env workers (default: config distill.n_envs)")
    parser.add_argument(
        "--eval-workers", type=int, default=None, help="DEV evaluation workers (default: config distill.eval_workers)"
    )
    parser.add_argument("--eval-episodes", type=int, default=30, help="First N DEV seeds (100..129)")
    parser.add_argument("--n-critics", type=int, default=None)
    parser.add_argument("--net-arch", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dataset", type=int, default=300_000)
    parser.add_argument(
        "--lift-weight",
        type=float,
        default=1.0,
        help="Sampling weight (>= 1) of grasp->lift window states (stage>=1, not yet lifted); 1 = uniform",
    )
    parser.add_argument(
        "--loss",
        choices=LOSSES,
        default="mse",
        help="Student loss: mse (DAgger default) or legacy (B7 comparison only)",
    )
    parser.add_argument(
        "--smooth-coef",
        type=float,
        default=0.0,
        help="Weight of mean((tanh(mean_t+1) - tanh(mean_t))^2) over consecutive steps (0 = off)",
    )
    args = parser.parse_args()

    teacher_path = Path(args.teacher).expanduser().resolve()
    if not teacher_path.is_file():
        parser.error(f"--teacher file not found: {teacher_path}")
    if args.keep_failed_steps < 0:
        parser.error("--keep-failed-steps must be >= 0 (0 = keep all)")
    if not (math.isfinite(args.lr_end) and args.lr_end >= 0.0):
        parser.error("--lr-end must be a finite float >= 0")
    if not (math.isfinite(args.lift_weight) and args.lift_weight >= 1.0):
        parser.error("--lift-weight must be a finite float >= 1")
    if not (math.isfinite(args.smooth_coef) and args.smooth_coef >= 0.0):
        parser.error("--smooth-coef must be a finite float >= 0")
    resources = load_config(args.config).get("distill", {})
    n_envs = int(args.n_envs if args.n_envs is not None else resources.get("n_envs", 1))
    eval_workers = int(args.eval_workers if args.eval_workers is not None else resources.get("eval_workers", 1))
    try:
        net_arch = parse_net_arch(args.net_arch) if args.net_arch is not None else None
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
        n_envs=n_envs,
        eval_workers=eval_workers,
        eval_episodes=args.eval_episodes,
        n_critics=args.n_critics,
        net_arch=net_arch,
        device=args.device,
        seed=args.seed,
        max_dataset=args.max_dataset,
        lift_weight=float(args.lift_weight),
        smooth_coef=float(args.smooth_coef),
        loss_kind=args.loss,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
