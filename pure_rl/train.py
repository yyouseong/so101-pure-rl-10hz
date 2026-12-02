"""Train and save the 10 Hz 6-DOF Pick-and-Place pure-RL SAC policy (Week 11 train.py style).

Uses 100% standard Stable-Baselines3 ``SAC("MlpPolicy", ...)`` with no demos, no BC warmstart,
and no custom policy/algorithm subclasses. Exploration across the 9-step pick-and-place chain
is driven by the environment-internal Mixed-Stage Reverse Reset curriculum (Phase 2C:
performance-gated ``N_LEVELS``-level (7) chained reverse curriculum over 7 reset stages,
``pure_rl.curriculum.GatedCurriculum``) + DR ramp.

Phase 2 training additions (all callbacks only; the saved artifact stays a plain SAC ``.zip``):
- ``EntropyFloorCallback``: clamps SAC's ``log_ent_coef`` to ``log(floor)``; floor = 0.02 in
  Levels 0..PHASE_C_LEVEL-1, linearly annealed 0.02 -> 0.005 over the remaining budget once
  ``PHASE_C_LEVEL`` starts.
- ``GatedCurriculumCallback``: per-reset-stage rolling success/lift gates; broadcasts
  ``set_curriculum_override`` to every vectorized env on each level/sub-step advance.
- Every periodic trigger uses ``num_timesteps - last >= interval`` (``num_timesteps`` advances
  by ``n_envs`` per callback call, so ``% interval == 0`` would silently skip triggers).

Phase 2B additions (still ZERO custom SAC / policy subclasses):
- Persistent spawn-context ``EvalWorkerPool`` for ``[VAL]`` (Clean + Std-Stress in parallel).
- n_envs 48 / gradient_steps 24 / batch 1024 defaults; ``--n-envs`` auto-scales gradient steps
  to ``round(0.75 * n_envs)``.
- Resume anti-critic-shock: ``--warmup-policy-steps`` (replay buffer pre-filled with the resumed
  policy's own stochastic transitions, ``learning_starts = 0``) and ``--actor-freeze-steps``
  (``ActorFreezeCallback``: critic-only updates for the first F timesteps).
- ``--obs-mode privileged``: 91D teacher (``pure_rl_6dof_10hz_obs91_teacher_v1``, never deployable).
- ``--obs-mode privileged_honest``: 76D Vision-Honest teacher (``pure_rl_6dof_10hz_obs76_honest_v1``,
  never deployable; no GT cube xy / yaw / target margin).
- ``--obs-mode privileged --honest-privileged-xy``: Vision-Honest 91D masking (same 91D layout and
  ``pure_rl_6dof_10hz_obs91_teacher_v1``, so a 91D teacher zip resumes directly; cube XY / XY velocity /
  yaw / margin come from the vision latch or the jaw pocket instead of the simulator).

Stage B-3 polish: ``--config pure_rl/config_polish.yaml`` + ``--resume``; ``apply_resume_overrides``
re-applies this run's lr / batch / gradient steps / buffer size to the loaded plain ``SAC`` object.
Zero-forgetting resume (still plain SB3 ``SAC``, callbacks / attributes only):
- ``--init-ent-coef v``: ``log_ent_coef <- log(v)`` + cleared ent-coef Adam state;
- ``--target-entropy h`` (or a numeric config ``training.target_entropy``): ``model.target_entropy = h``;
- ``--critic-freeze-lr c``: while ``ActorFreezeCallback`` holds the actor bit-frozen, the critics train
  at ``c`` (via ``model.lr_schedule``, which SB3 re-applies in every ``train()``); base lr on unfreeze;
- ``--warmup-det-frac f``: warm-up buffer from ``f`` deterministic / ``1 - f`` stochastic envs.
- ``ActorFreezeCallback`` also freezes ``log_ent_coef`` (exact 0.0 drift: zero-grad tensor hook + cleared
  ent-coef Adam state); it unfreezes at the exact frozen value with a fresh ent-coef Adam.
- ``--max-ent-coef m`` (or ``training.max_ent_coef``): ``EntropyFloorCallback`` also clamps
  ``log_ent_coef <= log(m)`` (default ``None`` = no ceiling; ``pure_rl/config.yaml`` has no such key).
- ``--anchor-steps N`` (``ActorAnchorCallback``, placed AFTER ``ActorFreezeCallback``): from the first
  unfrozen step, extra Adam steps pull ``tanh(mean)`` / ``log_std`` of the live actor towards a frozen
  snapshot of the start-of-``learn()`` actor with weight ``lambda`` linearly decayed 1 -> 0 over N
  timesteps. The snapshot / optimizer live ONLY on the callback (never on ``model`` / ``model.policy``).
- ``--gamma g`` (``0 < g <= 1``): discount override for fresh runs and ``--resume`` (``model.gamma``).
"""

from __future__ import annotations

import copy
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
from .curriculum import N_LEVELS, PHASE_B_LEVEL, PHASE_C_LEVEL, GatedCurriculum, entropy_floor
from .env import (
    RESET_STAGES,
    DRConfig,
    PureRLPickPlace10HzEnv,
    compute_curriculum_schedule,
    load_config,
)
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


def _make_constant_lr_schedule(learning_rate: float) -> Callable[[float], float]:
    """Standard SB3 constant lr schedule; pickles / loads with ``SAC.load(..., custom_objects=None)``.

    Prefers SB3's non-deprecated schedule classes (``FloatSchedule`` -- what SB3's own
    ``_setup_lr_schedule`` uses -- then ``ConstantSchedule``) from ``stable_baselines3.common.utils`` /
    ``stable_baselines3.common.type_aliases``; falls back to ``get_schedule_fn`` (deprecation warning
    silenced) only on SB3 versions without those classes.
    """
    import warnings

    value = float(learning_rate)
    modules: list[Any] = []
    try:
        from stable_baselines3.common import utils as _sb3_utils

        modules.append(_sb3_utils)
    except ImportError:  # pragma: no cover
        pass
    try:
        from stable_baselines3.common import type_aliases as _sb3_type_aliases

        modules.append(_sb3_type_aliases)
    except ImportError:  # pragma: no cover
        pass
    for name in ("FloatSchedule", "ConstantSchedule"):
        for mod in modules:
            cls = getattr(mod, name, None)
            if isinstance(cls, type):
                return cls(value)
    from stable_baselines3.common.utils import get_schedule_fn  # pragma: no cover - old SB3 only

    with warnings.catch_warnings():  # pragma: no cover - old SB3 only
        warnings.simplefilter("ignore", DeprecationWarning)
        return get_schedule_fn(value)


# Backward-compatible alias (pre-B-3 name).
_constant_lr_schedule = _make_constant_lr_schedule


def _zero_grad_hook(grad: Any) -> Any:
    """Tensor backward hook: replaces the incoming gradient by exact zeros (same shape / dtype / device).

    Registered on ``model.log_ent_coef`` by ``ActorFreezeCallback`` (wrapped with
    ``torch.utils.hooks.unserializable_hook``: hooks are never serialized, and a mid-freeze checkpoint
    ``model.save()`` must not warn). Removed again on unfreeze / training end.
    """
    import torch

    return torch.zeros_like(grad)


class ActorFreezeCallback(BaseCallback):
    """Critic-only updates for the first ``freeze_steps`` timesteps of ``learn()`` (anti critic-shock).

    No custom SAC / policy subclass. While frozen (``[start, start + freeze_steps)``) the actor
    parameters have ``requires_grad = False`` and ``grad = None`` (re-asserted every step), and the
    actor optimizer's ``lr`` is held at 0 (belt and braces).

    Why this is bit-exact inside SB3 ``SAC.train()``:
    - ``actor_loss = (ent_coef * log_prob - min_qf_pi).mean()`` still requires grad because the
      critic parameters keep ``requires_grad = True``, so ``actor_loss.backward()`` succeeds; it simply
      produces no gradient for the actor.
    - ``actor.optimizer.zero_grad()`` sets grads to ``None`` and ``Adam.step()`` skips every
      parameter whose ``grad is None`` -> no momentum / weight-decay drift of the frozen weights.

    ``critic_freeze_lr`` (optional): SB3's ``SAC.train()`` calls ``_update_learning_rate`` on the
    actor / critic / ent-coef optimizers at the start of EVERY ``train()`` and overwrites each
    ``param_group["lr"]`` with ``lr_schedule(progress_remaining)``. Setting the group lrs alone would
    therefore be undone immediately; instead, while frozen, ``model.learning_rate`` and
    ``model.lr_schedule`` (a standard SB3 constant schedule) are switched to ``critic_freeze_lr`` so the
    critics (and ``log_ent_coef``) genuinely train at ``critic_freeze_lr`` (e.g. 3e-4) while the actor
    stays bit-frozen. On unfreeze (and in ``_on_training_end`` if still frozen) ``learning_rate`` /
    ``lr_schedule`` and the actor / critic / ent-coef optimizer lrs are restored to the base lr captured
    at training start (on ``--resume`` that is AFTER ``apply_resume_overrides``, i.e. this run's lr).

    Entropy coefficient freeze (exact 0.0 drift, no crash): SB3 computes
    ``ent_coef_loss = -(log_ent_coef * (log_prob + target_entropy).detach()).mean()``; the only graph
    leaf is ``log_ent_coef`` itself, so ``requires_grad_(False)`` would make ``ent_coef_loss.backward()``
    raise. Instead ``log_ent_coef`` KEEPS ``requires_grad = True`` and gets a backward hook that returns
    ``zeros_like(grad)`` on every gradient step, and the ent-coef Adam state is cleared: Adam with zero
    first moment and zero gradient adds exactly 0.0 (no weight decay in SB3's ent-coef Adam). Every
    frozen ``_on_step`` additionally re-copies the frozen value and clears the Adam state (belt and
    braces). On unfreeze / training end the hook is removed, ``log_ent_coef`` is restored to the exact
    frozen value and the ent-coef Adam starts fresh at the base lr. The hook lives only on the live
    tensor (never in the saved ``.zip``), so ``SAC.load(..., custom_objects=None)`` is unaffected.

    Logs ``train/actor_frozen`` (1.0 frozen / 0.0 trainable), ``train/ent_coef_frozen`` and
    ``train/active_critic_lr``.
    """

    def __init__(
        self,
        freeze_steps: int,
        critic_freeze_lr: Optional[float] = None,
        verbose: int = 0,
        max_freeze_steps: int = 0,
        plateau_tol: float = 0.05,
        plateau_interval: int = 2000,
        probe_size: int = 2048,
    ) -> None:
        """``max_freeze_steps > freeze_steps`` enables the critic-plateau unfreeze: after the minimum
        ``freeze_steps`` the actor stays frozen until the probe value ``mean min_i Q_i(s, a_det(s))``
        over a fixed replay-buffer probe set changes by at most ``plateau_tol * max(1, |Q|)`` on two
        consecutive checks ``plateau_interval`` timesteps apart, or ``max_freeze_steps`` is reached.
        ``max_freeze_steps <= freeze_steps`` (default 0) = legacy fixed-length freeze."""
        super().__init__(verbose)
        self.freeze_steps = max(0, int(freeze_steps))
        self.max_freeze_steps = max(0, int(max_freeze_steps))
        plateau_tol = float(plateau_tol)
        if not (math.isfinite(plateau_tol) and plateau_tol > 0.0):
            raise ValueError(f"plateau_tol must be a positive finite float, got {plateau_tol!r}")
        self.plateau_tol = plateau_tol
        self.plateau_interval = max(1, int(plateau_interval))
        self.probe_size = max(1, int(probe_size))
        self._probe_obs: Any = None
        self._q_history: list[float] = []
        self._last_probe_step: Optional[int] = None
        self._stable_checks = 0
        self.unfreeze_reason: Optional[str] = None
        if critic_freeze_lr is not None:
            critic_freeze_lr = float(critic_freeze_lr)
            if not (math.isfinite(critic_freeze_lr) and critic_freeze_lr > 0.0):
                raise ValueError(f"critic_freeze_lr must be a positive finite float, got {critic_freeze_lr!r}")
        self.critic_freeze_lr: Optional[float] = critic_freeze_lr
        self.start_timesteps = 0
        self.frozen = False
        self.unfrozen_at: Optional[int] = None
        self._saved_lrs: list[float] = []
        self._base_lr: Optional[float] = None
        self._base_learning_rate: Any = None
        self._base_lr_schedule: Any = None
        self._lr_overridden = False
        self._frozen_log_ent_coef: Any = None  # detached clone of log_ent_coef while frozen
        self._ent_grad_hook: Any = None  # torch RemovableHandle of the zero-grad hook while frozen

    # ------------------------------------------------------------------ helpers
    def _actor(self) -> Any:
        return self.model.policy.actor

    def _ent_coef_optimizer(self) -> Any:
        return getattr(self.model, "ent_coef_optimizer", None)

    def _reset_ent_coef_optimizer(self) -> None:
        ent_opt = self._ent_coef_optimizer()
        if ent_opt is not None:
            ent_opt.state.clear()  # zero Adam momentum / step count
            ent_opt.zero_grad(set_to_none=True)

    def _freeze_ent_coef(self) -> None:
        from torch.utils.hooks import unserializable_hook

        log_ent = getattr(self.model, "log_ent_coef", None)
        if log_ent is None:  # fixed (non-"auto") ent_coef: nothing to freeze
            return
        self._frozen_log_ent_coef = log_ent.detach().clone()
        # Keep requires_grad=True: ent_coef_loss.backward() needs a grad-requiring leaf.
        if not log_ent.requires_grad:
            log_ent.requires_grad_(True)
        if self._ent_grad_hook is None:
            self._ent_grad_hook = log_ent.register_hook(unserializable_hook(_zero_grad_hook))
        self._reset_ent_coef_optimizer()

    def _hold_ent_coef(self) -> None:
        log_ent = getattr(self.model, "log_ent_coef", None)
        if log_ent is None or self._frozen_log_ent_coef is None:
            return
        log_ent.data.copy_(self._frozen_log_ent_coef)
        if not log_ent.requires_grad:
            log_ent.requires_grad_(True)
        ent_opt = self._ent_coef_optimizer()
        if ent_opt is not None:
            ent_opt.state.clear()

    def _unfreeze_ent_coef(self) -> None:
        if self._ent_grad_hook is not None:
            self._ent_grad_hook.remove()
            self._ent_grad_hook = None
        log_ent = getattr(self.model, "log_ent_coef", None)
        if log_ent is not None and self._frozen_log_ent_coef is not None:
            log_ent.data.copy_(self._frozen_log_ent_coef)  # unfreeze at the exact frozen value
            self._reset_ent_coef_optimizer()  # fresh Adam at the (restored) base lr
        self._frozen_log_ent_coef = None

    def _critic_optimizers(self) -> list[Any]:
        opts = [self.model.policy.critic.optimizer]
        ent_opt = getattr(self.model, "ent_coef_optimizer", None)
        if ent_opt is not None:
            opts.append(ent_opt)
        return opts

    @staticmethod
    def _set_lr(opt: Any, lr: float) -> None:
        for group in opt.param_groups:
            group["lr"] = float(lr)

    def _drop_actor_grads(self) -> None:
        actor = self._actor()
        for p in actor.parameters():
            p.grad = None
        actor.optimizer.zero_grad(set_to_none=True)

    def _capture_base_lr(self) -> None:
        self._base_learning_rate = self.model.learning_rate
        self._base_lr_schedule = self.model.lr_schedule
        if callable(self._base_learning_rate):
            progress = float(getattr(self.model, "_current_progress_remaining", 1.0))
            self._base_lr = float(self.model.lr_schedule(progress))
        else:
            self._base_lr = float(self._base_learning_rate)

    def _active_critic_lr(self) -> float:
        return float(self.model.policy.critic.optimizer.param_groups[0]["lr"])

    # ------------------------------------------------------------------ freeze / unfreeze
    def _freeze(self) -> None:
        actor = self._actor()
        for p in actor.parameters():
            p.requires_grad_(False)
        opt = actor.optimizer
        self._saved_lrs = [float(group["lr"]) for group in opt.param_groups]
        self._set_lr(opt, 0.0)
        self._drop_actor_grads()
        self._freeze_ent_coef()
        if self.critic_freeze_lr is not None:
            lr = float(self.critic_freeze_lr)
            # SB3 SAC.train() re-applies lr_schedule to every optimizer: switch the schedule itself.
            self.model.learning_rate = lr
            self.model.lr_schedule = _make_constant_lr_schedule(lr)
            for c_opt in self._critic_optimizers():
                self._set_lr(c_opt, lr)
            self._lr_overridden = True
        self.frozen = True

    def _hold(self) -> None:
        actor = self._actor()
        for p in actor.parameters():
            if p.requires_grad:
                p.requires_grad_(False)
        self._set_lr(actor.optimizer, 0.0)
        self._drop_actor_grads()
        self._hold_ent_coef()
        if self.critic_freeze_lr is not None:
            for c_opt in self._critic_optimizers():
                self._set_lr(c_opt, float(self.critic_freeze_lr))

    def _unfreeze(self) -> None:
        actor = self._actor()
        for p in actor.parameters():
            p.requires_grad_(True)
        self._unfreeze_ent_coef()
        if self._lr_overridden:
            if callable(self._base_learning_rate):
                self.model.learning_rate = self._base_learning_rate
                self.model.lr_schedule = self._base_lr_schedule
            else:
                self.model.learning_rate = float(self._base_lr)
                self.model.lr_schedule = _make_constant_lr_schedule(float(self._base_lr))
            self._lr_overridden = False
        if self._base_lr is not None:
            for opt in [actor.optimizer, *self._critic_optimizers()]:
                self._set_lr(opt, float(self._base_lr))
        else:  # pragma: no cover - _on_training_start always captures the base lr
            for group, lr in zip(actor.optimizer.param_groups, self._saved_lrs):
                group["lr"] = float(lr)
        actor.optimizer.zero_grad(set_to_none=True)
        self.frozen = False

    def _log_state(self) -> None:
        self.logger.record("train/actor_frozen", 1.0 if self.frozen else 0.0)
        self.logger.record("train/ent_coef_frozen", 1.0 if self._ent_grad_hook is not None else 0.0)
        self.logger.record("train/active_critic_lr", self._active_critic_lr())

    # ------------------------------------------------------------------ BaseCallback hooks
    def _on_training_start(self) -> None:
        self.start_timesteps = int(self.num_timesteps)
        self._capture_base_lr()
        if self.freeze_steps > 0:
            self._freeze()
        self._log_state()

    # ------------------------------------------------------------------ critic-plateau probe
    @property
    def plateau_enabled(self) -> bool:
        return self.max_freeze_steps > self.freeze_steps

    def _probe_q(self) -> Optional[float]:
        import torch

        rb = getattr(self.model, "replay_buffer", None)
        if self._probe_obs is None:
            if rb is None or int(rb.size()) * int(getattr(rb, "n_envs", 1)) < self.probe_size:
                return None
            # Fixed probe set (drawn once): the probe value only moves when the critic moves.
            self._probe_obs = rb.sample(self.probe_size, env=getattr(self.model, "_vec_normalize_env", None)).observations
        policy = self.model.policy
        with torch.no_grad():
            act = policy.actor(self._probe_obs, deterministic=True)
            q_all = torch.cat(policy.critic(self._probe_obs, act), dim=1)
            return float(torch.min(q_all, dim=1).values.mean().item())

    def _plateau_reached(self) -> bool:
        step = int(self.num_timesteps)
        if self._last_probe_step is not None and step - self._last_probe_step < self.plateau_interval:
            return False
        q = self._probe_q()
        if q is None:
            return False
        self._last_probe_step = step
        if self._q_history:
            prev = self._q_history[-1]
            stable = abs(q - prev) <= self.plateau_tol * max(1.0, abs(q))
            self._stable_checks = self._stable_checks + 1 if stable else 0
        self._q_history.append(q)
        self.logger.record("train/freeze_q_probe", q)
        return self._stable_checks >= 2

    def _on_step(self) -> bool:
        if self.frozen:
            elapsed = self.num_timesteps - self.start_timesteps
            reason: Optional[str] = None
            if not self.plateau_enabled:
                if elapsed >= self.freeze_steps:
                    reason = "fixed"
            elif elapsed >= self.max_freeze_steps:
                reason = "max_freeze"
            elif elapsed >= self.freeze_steps and self._plateau_reached():
                reason = "critic_plateau"
            elif elapsed < self.freeze_steps and self.plateau_enabled:
                self._plateau_reached()  # keep the probe history warm during the minimum freeze
            if reason is not None:
                self._unfreeze()
                self.unfrozen_at = int(self.num_timesteps)
                self.unfreeze_reason = reason
                if self.verbose:
                    q_txt = f" q_probe={self._q_history[-1]:.3f}" if self._q_history else ""
                    print(
                        f"  [ACTOR-FREEZE] actor unfrozen @{self.num_timesteps} ({reason}{q_txt}) "
                        f"(lr -> {self._base_lr:g})",
                        flush=True,
                    )
            else:
                self._hold()
        self._log_state()
        return True

    def _on_training_end(self) -> None:
        if self.frozen:
            self._unfreeze()  # removes the zero-grad hook and restores the frozen log_ent_coef
            self._log_state()
        elif self._ent_grad_hook is not None:  # pragma: no cover - defensive: never leave a hook behind
            self._unfreeze_ent_coef()


class ActorAnchorCallback(BaseCallback):
    """Decaying behaviour anchor of the actor to its start-of-``learn()`` snapshot (anti-forgetting).

    No custom SAC / policy subclass: ``ref_actor`` (a frozen ``deepcopy`` of ``model.policy.actor``)
    and ``anchor_opt`` (a separate Adam over the live actor parameters) live ONLY on this callback, so
    the saved ``.zip`` is a plain SB3 ``SAC`` and loads with ``SAC.load(..., custom_objects=None)``.

    Each ``_on_step`` while the actor is trainable runs ``anchor_updates`` Adam steps on
    ``MSE(tanh(mean), tanh(ref_mean)) + log_std_coef * MSE(log_std, ref_log_std)`` over replay-buffer
    observations, at ``lr = anchor_lr * lambda`` with
    ``lambda = max(lambda_floor, 1 - (num_timesteps - decay_start) / anchor_steps)``
    (``lambda_floor > 0`` keeps a persistent behaviour-cloning pull for the whole run).

    Interaction with ``ActorFreezeCallback`` (must come BEFORE this callback in ``CallbackList``):
    while every actor parameter has ``requires_grad = False`` nothing happens (no update, decay not
    started); ``decay_start`` is the first step on which the actor is trainable (the unfreeze step).
    Logs ``train/anchor_lambda`` and ``train/anchor_loss`` every ``log_interval`` timesteps (delta-based).
    """

    def __init__(
        self,
        anchor_steps: int,
        anchor_lr: float = 1.5e-4,
        anchor_updates: int = 4,
        log_std_coef: float = 0.05,
        batch_size: int = 512,
        log_interval: int = 1000,
        verbose: int = 0,
        lambda_floor: float = 0.0,
    ) -> None:
        super().__init__(verbose)
        lambda_floor = float(lambda_floor)
        if not (math.isfinite(lambda_floor) and 0.0 <= lambda_floor <= 1.0):
            raise ValueError(f"lambda_floor must be in [0, 1], got {lambda_floor!r}")
        self.lambda_floor = lambda_floor
        anchor_steps = int(anchor_steps)
        if anchor_steps < 0:
            raise ValueError(f"anchor_steps must be >= 0, got {anchor_steps!r}")
        anchor_lr = float(anchor_lr)
        if not (math.isfinite(anchor_lr) and anchor_lr > 0.0):
            raise ValueError(f"anchor_lr must be a positive finite float, got {anchor_lr!r}")
        anchor_updates = int(anchor_updates)
        if anchor_updates < 1:
            raise ValueError(f"anchor_updates must be >= 1, got {anchor_updates!r}")
        log_std_coef = float(log_std_coef)
        if not (math.isfinite(log_std_coef) and log_std_coef >= 0.0):
            raise ValueError(f"log_std_coef must be a finite float >= 0, got {log_std_coef!r}")
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        self.anchor_steps = anchor_steps
        self.anchor_lr = anchor_lr
        self.anchor_updates = anchor_updates
        self.log_std_coef = log_std_coef
        self.batch_size = batch_size
        self.log_interval = max(1, int(log_interval))
        self.ref_actor: Any = None
        self.anchor_opt: Any = None
        self._decay_start_step: Optional[int] = None
        self._last_log_step: int = 0
        self._last_lambda: float = 1.0
        self._last_loss: Optional[float] = None
        self._total_anchor_updates: int = 0

    def _on_training_start(self) -> None:
        if self.anchor_steps <= 0:
            return
        import torch

        actor = self.model.policy.actor
        # deepcopy memo (no mutation of the live actor): the copy gets ``optimizer = None`` and the
        # cached tensors of ``action_dist`` (e.g. ``distribution`` / ``gaussian_actions`` left by the
        # last SAC.train() are non-leaf grad tensors, which ``deepcopy`` refuses) become ``None``.
        # Only ``get_action_dist_params`` (mean / log_std) is ever called on the snapshot.
        memo: Dict[int, Any] = {}
        sb3_actor_opt = getattr(actor, "optimizer", None)
        if sb3_actor_opt is not None:
            memo[id(sb3_actor_opt)] = None
        action_dist = getattr(actor, "action_dist", None)
        if action_dist is not None:
            for value in vars(action_dist).values():
                if isinstance(value, (torch.Tensor, torch.distributions.Distribution)):
                    memo[id(value)] = None
        ref_actor = copy.deepcopy(actor, memo).eval()
        for p in ref_actor.parameters():
            p.requires_grad_(False)
        self.ref_actor = ref_actor
        self.anchor_opt = torch.optim.Adam(actor.parameters(), lr=self.anchor_lr)
        self._decay_start_step = None
        self._last_log_step = int(self.num_timesteps)
        self._last_lambda = 1.0
        self._last_loss = None
        self._total_anchor_updates = 0

    def _anchor_update(self, lam: float) -> None:
        import torch
        import torch.nn.functional as F

        rb = getattr(self.model, "replay_buffer", None)
        if rb is None:
            return
        size = int(rb.size())
        buf_transitions = size * int(getattr(rb, "n_envs", 1))
        if size <= 0 or buf_transitions < self.batch_size:
            return
        for group in self.anchor_opt.param_groups:
            group["lr"] = self.anchor_lr * lam
        policy = self.model.policy
        actor = policy.actor
        vec_normalize_env = getattr(self.model, "_vec_normalize_env", None)
        losses: list[float] = []
        policy.set_training_mode(True)
        try:
            for _ in range(self.anchor_updates):
                replay_data = rb.sample(self.batch_size, env=vec_normalize_env)
                obs = replay_data.observations
                with torch.no_grad():
                    ref_mean, ref_log_std, _ = self.ref_actor.get_action_dist_params(obs)
                    ref_det = torch.tanh(ref_mean)
                mean, log_std, _ = actor.get_action_dist_params(obs)
                pred_det = torch.tanh(mean)
                loss = F.mse_loss(pred_det, ref_det) + self.log_std_coef * F.mse_loss(log_std, ref_log_std)
                self.anchor_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                self.anchor_opt.step()
                losses.append(float(loss.detach().item()))
        finally:
            self.anchor_opt.zero_grad(set_to_none=True)  # leave no anchor grads for SAC.train()
            policy.set_training_mode(False)
        if losses:
            self._last_loss = float(np.mean(losses))
            self._total_anchor_updates += len(losses)

    def _on_step(self) -> bool:
        if self.anchor_steps <= 0 or self.ref_actor is None:
            return True
        if not any(p.requires_grad for p in self.model.policy.actor.parameters()):
            return True  # frozen by ActorFreezeCallback: no update and the decay does not start
        if self._decay_start_step is None:
            self._decay_start_step = int(self.num_timesteps)
            if self.verbose:
                print(f"  [ACTOR-ANCHOR] decay starts @{self._decay_start_step} (over {self.anchor_steps})", flush=True)
        elapsed = max(0, int(self.num_timesteps) - int(self._decay_start_step))
        lam = max(self.lambda_floor, 1.0 - float(elapsed) / float(max(1, self.anchor_steps)))
        self._last_lambda = lam
        if lam > 0.0:
            self._anchor_update(lam)
        if self.num_timesteps - self._last_log_step >= self.log_interval:
            self.logger.record("train/anchor_lambda", float(self._last_lambda))
            if self._last_loss is not None:
                self.logger.record("train/anchor_loss", float(self._last_loss))
            self._last_log_step = int(self.num_timesteps)
        return True


class QBCActorCallback(BaseCallback):
    """TD3+BC-style actor updates for SAC fine-tuning from a distilled policy (anti-collapse).

    SB3's own actor update stays OFF for the whole run (``ActorFreezeCallback`` with an unbounded
    window); this callback is the only thing that moves the actor, with ONE combined loss per Adam step

        ``L = -alpha * mean(min_i Q_i(s, a)) / mean|min_i Q_i(s, a)|.detach()
               + MSE(a, a_ref(s)) + log_std_coef * MSE(log_std, log_std_ref(s))``,  ``a = tanh(mean(s))``

    over replay observations, where ``a_ref`` / ``log_std_ref`` come from a frozen snapshot of the actor
    at ``learn()`` start (the DAgger student). Why: with a fresh Adam state the plain SAC actor update
    behaves like sign-SGD along dQ/da of a critic that is wrong off the student's action manifold, and
    the policy collapses within tens of updates; a separate BC optimizer cannot balance that, a single
    loss with the Q term normalised to the BC scale (TD3+BC) can. ``alpha`` = RL vs BC trade-off.

    Updates start ``start_after`` timesteps into ``learn()`` (critic warm-up). No SAC / policy subclass:
    the snapshot and the Adam live only on this callback, the saved ``.zip`` is a plain SB3 ``SAC``.
    """

    def __init__(
        self,
        alpha: float,
        updates: int = 8,
        lr: float = 3e-5,
        batch_size: int = 512,
        log_std_coef: float = 0.05,
        start_after: int = 0,
        log_interval: int = 1000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        alpha = float(alpha)
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise ValueError(f"alpha must be a positive finite float, got {alpha!r}")
        lr = float(lr)
        if not (math.isfinite(lr) and lr > 0.0):
            raise ValueError(f"lr must be a positive finite float, got {lr!r}")
        if int(updates) < 1 or int(batch_size) < 1 or int(start_after) < 0:
            raise ValueError("updates / batch_size must be >= 1 and start_after >= 0")
        self.alpha = alpha
        self.updates = int(updates)
        self.lr = lr
        self.batch_size = int(batch_size)
        self.log_std_coef = float(log_std_coef)
        self.start_after = int(start_after)
        self.log_interval = max(1, int(log_interval))
        self.ref_actor: Any = None
        self.opt: Any = None
        self.start_timesteps = 0
        self.started_at: Optional[int] = None
        self.total_updates = 0
        self._last_log_step = 0
        self._stats: Dict[str, float] = {}

    def _on_training_start(self) -> None:
        import torch

        actor = self.model.policy.actor
        memo: Dict[int, Any] = {}
        sb3_actor_opt = getattr(actor, "optimizer", None)
        if sb3_actor_opt is not None:
            memo[id(sb3_actor_opt)] = None
        action_dist = getattr(actor, "action_dist", None)
        if action_dist is not None:
            for value in vars(action_dist).values():
                if isinstance(value, (torch.Tensor, torch.distributions.Distribution)):
                    memo[id(value)] = None
        self.ref_actor = copy.deepcopy(actor, memo).eval()
        for p in self.ref_actor.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(actor.parameters(), lr=self.lr)
        self.start_timesteps = int(self.num_timesteps)
        self._last_log_step = int(self.num_timesteps)

    def _update(self) -> None:
        import torch
        import torch.nn.functional as F

        rb = getattr(self.model, "replay_buffer", None)
        if rb is None or int(rb.size()) * int(getattr(rb, "n_envs", 1)) < self.batch_size:
            return
        policy = self.model.policy
        actor, critic = policy.actor, policy.critic
        flags = [p.requires_grad for p in actor.parameters()]
        critic_flags = [p.requires_grad for p in critic.parameters()]
        for p in actor.parameters():
            p.requires_grad_(True)
        for p in critic.parameters():
            p.requires_grad_(False)  # Q is a fixed objective here: no critic grads / no critic drift
        policy.set_training_mode(True)
        q_vals, bc_vals = [], []
        try:
            for _ in range(self.updates):
                obs = rb.sample(self.batch_size, env=getattr(self.model, "_vec_normalize_env", None)).observations
                with torch.no_grad():
                    ref_mean, ref_log_std, _ = self.ref_actor.get_action_dist_params(obs)
                    a_ref = torch.tanh(ref_mean)
                mean, log_std, _ = actor.get_action_dist_params(obs)
                a = torch.tanh(mean)
                q = torch.min(torch.cat(critic(obs, a), dim=1), dim=1).values
                lam = self.alpha / q.abs().mean().detach().clamp_min(1e-6)
                bc = F.mse_loss(a, a_ref)
                loss = -lam * q.mean() + bc + self.log_std_coef * F.mse_loss(log_std, ref_log_std)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                self.opt.step()
                q_vals.append(float(q.mean().detach().item()))
                bc_vals.append(float(bc.detach().item()))
        finally:
            self.opt.zero_grad(set_to_none=True)
            for p, f in zip(actor.parameters(), flags):
                p.requires_grad_(f)
                p.grad = None
            for p, f in zip(critic.parameters(), critic_flags):
                p.requires_grad_(f)
            policy.set_training_mode(False)
        self.total_updates += len(q_vals)
        if q_vals:
            self._stats = {"qbc_q": float(np.mean(q_vals)), "qbc_bc": float(np.mean(bc_vals))}

    def _on_step(self) -> bool:
        if self.ref_actor is None or self.num_timesteps - self.start_timesteps < self.start_after:
            return True
        if self.started_at is None:
            self.started_at = int(self.num_timesteps)
            if self.verbose:
                print(f"  [QBC] actor updates start @{self.started_at} (alpha={self.alpha:g})", flush=True)
        self._update()
        if self.num_timesteps - self._last_log_step >= self.log_interval and self._stats:
            for key, value in self._stats.items():
                self.logger.record(f"train/{key}", value)
            self._last_log_step = int(self.num_timesteps)
        return True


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


def warmup_det_count(n_envs: int, det_frac: float) -> int:
    """Number of envs (the first ``n_det``) acting deterministically in ``collect_policy_warmup``.

    ``det_frac`` is clamped to ``[0, 1]``; for ``n_envs > 1`` and ``0 < det_frac < 1`` both groups are
    non-empty (``1 <= n_det < n_envs``).
    """
    n = int(n_envs)
    frac = float(np.clip(float(det_frac), 0.0, 1.0)) if math.isfinite(float(det_frac)) else 0.0
    n_det = int(round(n * frac))
    if n > 1 and 0.0 < frac < 1.0:
        n_det = min(max(n_det, 1), n - 1)
    return int(min(max(n_det, 0), n))


def collect_policy_warmup(model: Any, n_steps: int, det_frac: float = 0.5) -> int:
    """Fill ``model.replay_buffer`` with ``n_steps`` env transitions of the CURRENT policy.

    Mixed deterministic / stochastic warm-up on ``model.get_env()`` (a VecEnv): the first
    ``n_det = warmup_det_count(n_envs, det_frac)`` envs act with ``model.predict(obs[:n_det],
    deterministic=True)`` (the high-success mode of the resumed policy) and the remaining envs with
    ``deterministic=False`` (on-policy exploration noise), concatenated to ``(n_envs, act_dim)``. With a
    single env the deterministic steps are interleaved evenly at rate ``det_frac`` (no RNG).

    Each vec-step is stored exactly like SB3 ``OffPolicyAlgorithm._store_transition``: terminal
    observations replace ``next_obs`` on done, ``infos`` carry ``TimeLimit.truncated``, and actions are
    stored SCALED via ``policy.scale_action`` (identity for our ``Box(-1, 1, (6,))``). Sets
    ``model.learning_starts = 0`` (training starts immediately on the pre-filled buffer). Returns the
    number of env transitions collected (a multiple of ``n_envs``).
    """
    from copy import deepcopy

    vec_env = model.get_env()
    n_envs = int(vec_env.num_envs)
    frac = float(np.clip(float(det_frac), 0.0, 1.0)) if math.isfinite(float(det_frac)) else 0.0
    n_det = warmup_det_count(n_envs, frac)
    obs = vec_env.reset()
    collected = 0
    step_idx = 0
    while collected < int(n_steps):
        if n_envs == 1:
            # Evenly interleaved: deterministic on the steps where floor((t+1)*f) advances.
            det = math.floor((step_idx + 1) * frac + 1e-9) > math.floor(step_idx * frac + 1e-9)
            actions, _ = model.predict(obs, deterministic=bool(det))
            actions = np.asarray(actions, dtype=np.float32).reshape(n_envs, -1)
        else:
            parts: list[np.ndarray] = []
            if n_det > 0:
                a_det, _ = model.predict(obs[:n_det], deterministic=True)
                parts.append(np.asarray(a_det, dtype=np.float32).reshape(n_det, -1))
            if n_det < n_envs:
                a_sto, _ = model.predict(obs[n_det:], deterministic=False)
                parts.append(np.asarray(a_sto, dtype=np.float32).reshape(n_envs - n_det, -1))
            actions = np.concatenate(parts, axis=0)
        buffer_actions = model.policy.scale_action(actions)
        new_obs, rewards, dones, infos = vec_env.step(actions)
        next_obs = deepcopy(new_obs)
        for i, done in enumerate(dones):
            if done and infos[i].get("terminal_observation") is not None:
                next_obs[i] = infos[i]["terminal_observation"]
        model.replay_buffer.add(obs, next_obs, buffer_actions, rewards, dones, infos)
        obs = new_obs
        collected += n_envs
        step_idx += 1
    model._last_obs = obs
    model.learning_starts = 0
    return collected


def apply_resume_overrides(
    model: Any,
    learning_rate: float,
    batch_size: int,
    gradient_steps: int,
    buffer_size: int,
    train_freq: Optional[int] = None,
    learning_starts: Optional[int] = None,
    init_ent_coef: Optional[float] = None,
    target_entropy: Optional[float] = None,
    gamma: Optional[float] = None,
) -> Dict[str, Any]:
    """Make a ``SAC.load``-ed model follow THIS run's config (call BEFORE ``collect_policy_warmup``).

    ``SAC.load`` restores the checkpoint's ``learning_rate`` / ``lr_schedule`` (e.g. 3e-4 from a prior
    run or ``distill.py``) unless overridden, and ``set_parameters`` reloads the saved optimizer
    ``state_dict``s, whose ``param_groups[*]["lr"]`` carry the OLD lr. ``ActorFreezeCallback`` captures
    those group lrs at training start, so they must be updated here too.

    - ``model.learning_rate`` / ``model.lr_schedule`` -> standard SB3 constant schedule
      (``_make_constant_lr_schedule``);
    - ``group["lr"] = lr`` on the actor / critic optimizers and (if present) ``ent_coef_optimizer``;
    - ``batch_size``, ``gradient_steps`` (and optionally ``train_freq`` in steps, ``learning_starts``);
    - replay buffer re-allocated with ``buffer_size`` if the model's buffer size differs (e.g. a
      ``distill.py`` student saved with ``buffer_size=1000``) or the existing buffer does not match;
    - ``init_ent_coef`` (optional, > 0): ``log_ent_coef <- log(init_ent_coef)`` and the ent-coef Adam
      state is cleared (no stale momentum), so e.g. a 0.20 checkpoint restarts cleanly at 0.01;
    - ``target_entropy`` (optional, finite): ``model.target_entropy = float(target_entropy)``;
    - ``gamma`` (optional, ``0 < gamma <= 1``): ``model.gamma = float(gamma)`` (``None`` keeps the
      checkpoint's discount).

    Only plain attributes of the standard ``SAC`` object change: the saved ``.zip`` still loads with
    ``SAC.load(path, device="cpu")`` and ``custom_objects=None``. Returns a plain dict summary.
    """
    import torch
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit

    lr = float(learning_rate)
    if not (math.isfinite(lr) and lr > 0.0):
        raise ValueError(f"learning_rate must be a positive finite float, got {learning_rate!r}")
    bs, gs, buf = int(batch_size), int(gradient_steps), int(buffer_size)
    if bs <= 0 or gs <= 0 or buf <= 0:
        raise ValueError(f"batch_size / gradient_steps / buffer_size must be positive, got {(bs, gs, buf)}")
    if init_ent_coef is not None:
        init_ent_coef = float(init_ent_coef)
        if not (math.isfinite(init_ent_coef) and init_ent_coef > 0.0):
            raise ValueError(f"init_ent_coef must be a positive finite float, got {init_ent_coef!r}")
    if target_entropy is not None:
        target_entropy = float(target_entropy)
        if not math.isfinite(target_entropy):
            raise ValueError(f"target_entropy must be a finite float, got {target_entropy!r}")
    if gamma is not None:
        gamma = float(gamma)
        if not (math.isfinite(gamma) and 0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma!r}")

    log_ent = getattr(model, "log_ent_coef", None)
    prev_ent_coef = float(torch.exp(log_ent.detach()).item()) if log_ent is not None else None
    prev_target_entropy = getattr(model, "target_entropy", None)
    prev_target_entropy = (
        float(prev_target_entropy) if isinstance(prev_target_entropy, (int, float, np.floating)) else prev_target_entropy
    )

    prev_gamma_raw = getattr(model, "gamma", None)
    prev_gamma: Optional[float] = None if prev_gamma_raw is None else float(prev_gamma_raw)
    prev_lr = float(model.lr_schedule(1.0)) if getattr(model, "lr_schedule", None) is not None else None
    prev_buffer_size = int(model.buffer_size)
    summary: Dict[str, Any] = {
        "prev_learning_rate": prev_lr,
        "prev_batch_size": int(model.batch_size),
        "prev_gradient_steps": int(model.gradient_steps),
        "prev_buffer_size": prev_buffer_size,
    }

    # (1) learning rate: attribute + standard schedule (rebuilt identically by SAC.load/_setup_model).
    model.learning_rate = lr
    model.lr_schedule = _make_constant_lr_schedule(lr)
    # (2) live optimizer param groups (restored from the checkpoint's optimizer state_dict).
    optimizers = [model.policy.actor.optimizer, model.policy.critic.optimizer]
    ent_opt = getattr(model, "ent_coef_optimizer", None)
    if ent_opt is not None:
        optimizers.append(ent_opt)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = lr

    # (3) update bookkeeping.
    model.batch_size = bs
    model.gradient_steps = gs
    if train_freq is not None:
        if int(train_freq) <= 0:
            raise ValueError("train_freq must be positive")
        model.train_freq = TrainFreq(int(train_freq), TrainFrequencyUnit.STEP)
    if learning_starts is not None:
        model.learning_starts = max(0, int(learning_starts))

    # (4) replay buffer capacity (SB3 ReplayBuffer stores max(buffer_size // n_envs, 1) per env).
    n_envs = int(model.n_envs)
    rb = getattr(model, "replay_buffer", None)
    per_env = max(buf // n_envs, 1)
    reallocated = (
        prev_buffer_size != buf
        or rb is None
        or int(rb.buffer_size) != per_env
        or int(getattr(rb, "n_envs", n_envs)) != n_envs
    )
    if reallocated:
        model.buffer_size = buf
        model.replay_buffer = None  # release the old storage before allocating the new one
        rb_class = getattr(model, "replay_buffer_class", None) or ReplayBuffer
        model.replay_buffer = rb_class(
            model.buffer_size,
            model.observation_space,
            model.action_space,
            device=model.device,
            n_envs=n_envs,
            optimize_memory_usage=bool(getattr(model, "optimize_memory_usage", False)),
            **dict(getattr(model, "replay_buffer_kwargs", None) or {}),
        )

    # (5) entropy coefficient restart + target entropy (plain attributes / tensors of standard SAC).
    init_ent_applied = False
    if init_ent_coef is not None:
        if log_ent is not None:
            with torch.no_grad():
                log_ent.data.fill_(math.log(float(init_ent_coef)))
            if ent_opt is not None:
                ent_opt.state.clear()  # no stale Adam momentum from the checkpoint
                ent_opt.zero_grad(set_to_none=True)
            init_ent_applied = True
        else:
            print(
                f"[RESUME] init_ent_coef={init_ent_coef:g} ignored: the model uses a fixed ent_coef "
                f"({getattr(model, 'ent_coef', None)!r}), not 'auto'",
                flush=True,
            )
    if target_entropy is not None:
        model.target_entropy = float(target_entropy)
    # (6) discount factor (plain float attribute read by SAC.train(); saved in the .zip).
    if gamma is not None:
        model.gamma = float(gamma)

    cur_target_entropy = getattr(model, "target_entropy", None)
    summary.update(
        learning_rate=lr,
        batch_size=bs,
        gradient_steps=gs,
        buffer_size=int(model.buffer_size),
        replay_buffer_reallocated=bool(reallocated),
        train_freq=int(model.train_freq.frequency) if isinstance(model.train_freq, TrainFreq) else None,
        learning_starts=int(model.learning_starts),
        prev_ent_coef=prev_ent_coef,
        ent_coef=float(torch.exp(log_ent.detach()).item()) if log_ent is not None else None,
        init_ent_coef_applied=bool(init_ent_applied),
        prev_target_entropy=prev_target_entropy,
        target_entropy=(
            float(cur_target_entropy)
            if isinstance(cur_target_entropy, (int, float, np.floating))
            else cur_target_entropy
        ),
        prev_gamma=prev_gamma,
        gamma=None if getattr(model, "gamma", None) is None else float(model.gamma),
        gamma_override_applied=gamma is not None,
    )
    return summary


def _make_worker(
    config_path: str | None,
    seed_offset: int,
    curriculum_enabled: bool,
    obs_mode: str = "actor_66d",
    honest_privileged_xy: bool = False,
) -> Callable[[], PureRLPickPlace10HzEnv]:
    def _init() -> PureRLPickPlace10HzEnv:
        return PureRLPickPlace10HzEnv(
            config_path=config_path,
            eval_mode=False,
            curriculum_enabled=curriculum_enabled,
            seed_offset=seed_offset,
            obs_mode=obs_mode,
            honest_privileged_xy=bool(honest_privileged_xy),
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
        help="actor_66d (deployable 66D), privileged (91D teacher) or privileged_honest (76D Vision-Honest "
        "teacher: no GT cube xy / yaw / margin). Teachers are DAgger-only and never deployable.",
    )
    parser.add_argument(
        "--honest-privileged-xy",
        action="store_true",
        default=False,
        help="With --obs-mode privileged: Vision-Honest 91D masking (cube XY / XY vel / yaw / margin from "
        "the vision latch or the jaw pocket, never ground truth); same obs91 teacher version.",
    )
    parser.add_argument(
        "--warmup-policy-steps",
        type=int,
        default=0,
        help="With --resume: pre-fill the replay buffer with W env steps of the resumed policy "
        "(stochastic) and set learning_starts=0 (anti critic-shock).",
    )
    parser.add_argument(
        "--actor-freeze-steps",
        type=int,
        default=0,
        help="Critic-only updates for the first F timesteps of learn() (ActorFreezeCallback).",
    )
    parser.add_argument(
        "--warmup-det-frac",
        type=float,
        default=0.5,
        help="Fraction of envs acting deterministically during --warmup-policy-steps (rest stochastic).",
    )
    parser.add_argument(
        "--critic-freeze-lr",
        type=float,
        default=None,
        help="With --actor-freeze-steps: lr of the critics / ent-coef while the actor is frozen "
        "(e.g. 3e-4); the run's base lr is restored on unfreeze.",
    )
    parser.add_argument(
        "--init-ent-coef",
        type=float,
        default=None,
        help="With --resume: restart log_ent_coef at log(v) and clear its Adam state (e.g. 0.01). "
        "Fresh run: initial value of the auto entropy coefficient (ent_coef='auto_<v>').",
    )
    parser.add_argument(
        "--target-entropy",
        type=float,
        default=None,
        help="SAC target entropy (fresh and resumed runs). Default: config training.target_entropy "
        "(on --resume only a numeric config value is applied; 'auto' keeps the checkpoint's).",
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
        help="Discount factor override (0 < gamma <= 1). Fresh run default: config training.gamma; "
        "with --resume the checkpoint's gamma is kept unless this flag is given.",
    )
    parser.add_argument(
        "--anchor-steps",
        type=int,
        default=0,
        help="ActorAnchorCallback: anchor the actor to its start-of-learn() snapshot with weight decayed "
        "linearly 1 -> 0 over N timesteps from the first unfrozen step (0 = disabled).",
    )
    parser.add_argument(
        "--anchor-floor",
        type=float,
        default=0.0,
        help="Lower bound of the anchor lambda in [0, 1] (0 = legacy decay to 0; >0 = persistent BC pull).",
    )
    parser.add_argument(
        "--max-freeze-steps",
        type=int,
        default=0,
        help="Critic-plateau unfreeze: keep the actor frozen after --actor-freeze-steps until the Q probe "
        "settles (--plateau-tol) or this many timesteps (0 = legacy fixed freeze).",
    )
    parser.add_argument(
        "--plateau-tol",
        type=float,
        default=0.05,
        help="Relative Q-probe change per --plateau-interval that counts as settled (2 checks in a row).",
    )
    parser.add_argument("--plateau-interval", type=int, default=2000, help="Timesteps between Q-probe checks.")
    parser.add_argument(
        "--qbc-alpha",
        type=float,
        default=0.0,
        help="TD3+BC-style actor fine-tuning (0 = off): SB3's actor update stays off for the whole run and "
        "QBCActorCallback minimises -alpha*Q/mean|Q| + MSE(a, a_start) instead.",
    )
    parser.add_argument("--qbc-updates", type=int, default=8, help="QBC Adam steps per env step.")
    parser.add_argument("--qbc-lr", type=float, default=3e-5, help="QBC actor Adam lr.")
    parser.add_argument("--qbc-batch-size", type=int, default=512, help="QBC replay batch size.")
    parser.add_argument(
        "--qbc-start",
        type=int,
        default=0,
        help="Timesteps of critic-only warm-up before the QBC actor updates start.",
    )
    parser.add_argument(
        "--rollback-drop",
        type=float,
        default=0.0,
        help="Rollback guard (0 = off): validate the start policy, then whenever mean(clean, stress) success "
        "falls more than this below the best seen, restore the last good actor/critic weights.",
    )
    parser.add_argument(
        "--max-rollbacks",
        type=int,
        default=3,
        help="Stop training after this many rollbacks (the best policy stays in policy_best.zip).",
    )
    parser.add_argument("--anchor-lr", type=float, default=1.5e-4, help="Anchor Adam lr (scaled by lambda).")
    parser.add_argument("--anchor-updates", type=int, default=4, help="Anchor Adam steps per callback step.")
    parser.add_argument(
        "--anchor-log-std-coef", type=float, default=0.05, help="Weight of the log_std MSE in the anchor loss."
    )
    parser.add_argument("--anchor-batch-size", type=int, default=512, help="Replay batch size of the anchor loss.")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument(
        "--start-level",
        type=int,
        default=0,
        choices=list(range(N_LEVELS)),
        help=f"Gated-curriculum level to start from (0..{N_LEVELS - 1}; L{PHASE_B_LEVEL} = Phase B DR, "
        f"L{PHASE_C_LEVEL} = Phase C ext. DR); applied to all envs before the first reset.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a standard SB3 SAC .zip via SAC.load(path, env=train_env, device=device) "
        "(custom_objects=None). This run's lr (--lr or config), batch size, gradient steps, buffer size, "
        "train_freq and learning_starts override the checkpoint (apply_resume_overrides). The replay "
        "buffer is NOT restored (it refills from learning_starts random actions, or from the resumed "
        "policy itself with --warmup-policy-steps).",
    )
    parser.add_argument(
        "--reset-num-timesteps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Passed to model.learn(). Default True: timestep counter (and learning_starts warm-up) "
        "restart at 0 and --steps is the full budget. With --no-reset-num-timesteps a resumed run "
        "continues its counter and trains --steps ADDITIONAL timesteps.",
    )
    args = parser.parse_args()

    if args.honest_privileged_xy and args.obs_mode != "privileged":
        parser.error("--honest-privileged-xy requires --obs-mode privileged")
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
    if args.warmup_policy_steps < 0 or args.actor_freeze_steps < 0:
        parser.error("--warmup-policy-steps / --actor-freeze-steps must be >= 0")
    if args.warmup_policy_steps > 0 and args.resume is None:
        parser.error("--warmup-policy-steps requires --resume (it pre-fills the buffer with the resumed policy)")
    if not (math.isfinite(args.warmup_det_frac) and 0.0 <= args.warmup_det_frac <= 1.0):
        parser.error("--warmup-det-frac must be in [0, 1]")
    if args.critic_freeze_lr is not None:
        if not (math.isfinite(args.critic_freeze_lr) and args.critic_freeze_lr > 0.0):
            parser.error("--critic-freeze-lr must be a positive finite float")
        if args.actor_freeze_steps <= 0:
            parser.error("--critic-freeze-lr requires --actor-freeze-steps > 0")
    if args.init_ent_coef is not None and not (math.isfinite(args.init_ent_coef) and args.init_ent_coef > 0.0):
        parser.error("--init-ent-coef must be a positive finite float")
    if args.target_entropy is not None and not math.isfinite(args.target_entropy):
        parser.error("--target-entropy must be a finite float")
    if args.max_ent_coef is not None and not (math.isfinite(args.max_ent_coef) and args.max_ent_coef > 0.0):
        parser.error("--max-ent-coef must be a positive finite float")
    if args.gamma is not None and not (math.isfinite(args.gamma) and 0.0 < args.gamma <= 1.0):
        parser.error("--gamma must be in (0, 1]")
    if args.anchor_steps < 0:
        parser.error("--anchor-steps must be >= 0")
    if not (math.isfinite(args.anchor_lr) and args.anchor_lr > 0.0):
        parser.error("--anchor-lr must be a positive finite float")
    if args.anchor_updates < 1:
        parser.error("--anchor-updates must be >= 1")
    if not (math.isfinite(args.anchor_log_std_coef) and args.anchor_log_std_coef >= 0.0):
        parser.error("--anchor-log-std-coef must be a finite float >= 0")
    if args.anchor_batch_size < 1:
        parser.error("--anchor-batch-size must be >= 1")
    if not (math.isfinite(args.anchor_floor) and 0.0 <= args.anchor_floor <= 1.0):
        parser.error("--anchor-floor must be in [0, 1]")
    if args.anchor_floor > 0.0 and args.anchor_steps <= 0:
        parser.error("--anchor-floor requires --anchor-steps > 0")
    if args.max_freeze_steps < 0:
        parser.error("--max-freeze-steps must be >= 0")
    if args.max_freeze_steps > 0 and args.max_freeze_steps <= args.actor_freeze_steps:
        parser.error("--max-freeze-steps must exceed --actor-freeze-steps (the minimum freeze)")
    if args.max_freeze_steps > 0 and args.actor_freeze_steps <= 0:
        parser.error("--max-freeze-steps requires --actor-freeze-steps > 0")
    if not (math.isfinite(args.plateau_tol) and args.plateau_tol > 0.0):
        parser.error("--plateau-tol must be a positive finite float")
    if args.plateau_interval < 1:
        parser.error("--plateau-interval must be >= 1")
    if not (math.isfinite(args.rollback_drop) and 0.0 <= args.rollback_drop < 1.0):
        parser.error("--rollback-drop must be in [0, 1)")
    if args.max_rollbacks < 0:
        parser.error("--max-rollbacks must be >= 0")
    if not (math.isfinite(args.qbc_alpha) and args.qbc_alpha >= 0.0):
        parser.error("--qbc-alpha must be a finite float >= 0")
    if args.qbc_alpha > 0.0:
        if args.anchor_steps > 0 or args.max_freeze_steps > 0 or args.actor_freeze_steps > 0:
            parser.error("--qbc-alpha replaces --anchor-steps / --actor-freeze-steps / --max-freeze-steps")
        if args.resume is None:
            parser.error("--qbc-alpha requires --resume (it fine-tunes a distilled policy)")
        if args.qbc_updates < 1 or args.qbc_batch_size < 1 or args.qbc_start < 0:
            parser.error("--qbc-updates / --qbc-batch-size must be >= 1 and --qbc-start >= 0")
        if not (math.isfinite(args.qbc_lr) and args.qbc_lr > 0.0):
            parser.error("--qbc-lr must be a positive finite float")
    if args.run_name and Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a directory name")
    resume_path: Optional[Path] = None
    if args.resume is not None:
        resume_path = Path(args.resume).expanduser().resolve()
        if not resume_path.is_file():
            parser.error(f"--resume file not found: {resume_path}")

    config = load_config(args.config)
    training = config["training"]
    curriculum_cfg = config.get("curriculum", {})
    obs_mode = str(args.obs_mode)
    honest_privileged_xy = bool(args.honest_privileged_xy)
    if obs_mode == "actor_66d":
        env_version = str(config.get("environment_version", expected_version_for_obs_mode(obs_mode)))
    else:
        # privileged -> obs91 teacher, privileged_honest -> obs76 honest teacher (never deployable).
        env_version = expected_version_for_obs_mode(obs_mode)

    total_steps = int(args.steps or training["total_timesteps"])
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = str(args.device or training.get("device", "auto"))
    n_envs = int(args.n_envs if args.n_envs is not None else training.get("n_envs", 48))
    threads = int(args.threads if args.threads is not None else training.get("threads", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else training.get("batch_size", 1024))
    learning_rate = float(args.lr if args.lr is not None else training.get("learning_rate", 3e-4))
    eval_workers = int(args.eval_workers if args.eval_workers is not None else training.get("eval_workers", 1))
    warmup_policy_steps = int(args.warmup_policy_steps)
    actor_freeze_steps = int(args.actor_freeze_steps)
    curriculum_enabled = (not args.no_curriculum) and bool(curriculum_cfg.get("enabled", True))
    curriculum_mode = str(curriculum_cfg.get("mode", "gated")).lower() if curriculum_enabled else "off"
    if curriculum_mode not in ("gated", "progress", "off"):
        parser.error(f"curriculum.mode must be 'gated' or 'progress', got {curriculum_mode!r}")
    if args.start_level != 0 and curriculum_mode != "gated":
        parser.error("--start-level requires the gated curriculum (curriculum.mode: gated, no --no-curriculum)")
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
    # --resume: an explicit --target-entropy wins; else a numeric config value (this run's config,
    # like lr / batch / buffer); "auto" keeps the checkpoint's saved target entropy.
    resume_target_entropy: Optional[float] = target_entropy if isinstance(target_entropy, float) else None
    ent_coef_cfg: Any = training["ent_coef"]
    if args.init_ent_coef is not None and args.resume is None:
        ent_coef_cfg = (
            f"auto_{float(args.init_ent_coef)}"
            if str(ent_coef_cfg).startswith("auto")
            else float(args.init_ent_coef)
        )
    critic_freeze_lr = None if args.critic_freeze_lr is None else float(args.critic_freeze_lr)
    warmup_det_frac = float(args.warmup_det_frac)
    # gamma: fresh run -> --gamma or config; --resume -> --gamma or (None) the checkpoint's gamma.
    gamma_override: Optional[float] = None if args.gamma is None else float(args.gamma)
    effective_gamma: Optional[float] = (
        gamma_override if gamma_override is not None or resume_path is not None else float(training["gamma"])
    )
    anchor_steps = int(args.anchor_steps)
    anchor_lr = float(args.anchor_lr)
    anchor_updates = int(args.anchor_updates)
    anchor_log_std_coef = float(args.anchor_log_std_coef)
    anchor_batch_size = int(args.anchor_batch_size)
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
                    "honest_privileged_xy": honest_privileged_xy,
                    "environment_version": env_version,
                    "warmup_policy_steps": warmup_policy_steps,
                    "warmup_det_frac": warmup_det_frac,
                    "actor_freeze_steps": actor_freeze_steps,
                    "critic_freeze_lr": critic_freeze_lr,
                    "init_ent_coef": None if args.init_ent_coef is None else float(args.init_ent_coef),
                    "target_entropy": target_entropy if isinstance(target_entropy, float) else str(target_entropy),
                    "target_entropy_override": args.target_entropy is not None,
                    "min_ent_coef": min_ent_coef,
                    "min_ent_coef_final": min_ent_coef_final,
                    "max_ent_coef": max_ent_coef,
                    "gamma": effective_gamma,  # None on --resume without --gamma = checkpoint's gamma
                    "gamma_override": gamma_override is not None,
                    "anchor_steps": anchor_steps,
                    "anchor_lr": anchor_lr,
                    "anchor_updates": anchor_updates,
                    "anchor_log_std_coef": anchor_log_std_coef,
                    "anchor_batch_size": anchor_batch_size,
                    "threads": threads,
                    "curriculum_enabled": curriculum_enabled,
                    "curriculum_mode": curriculum_mode,
                    "start_level": int(args.start_level),
                    "resume": None if resume_path is None else str(resume_path),
                    "reset_num_timesteps": bool(args.reset_num_timesteps),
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
            curriculum_enabled=curriculum_enabled,
            seed_offset=train_seed_base,
            obs_mode=obs_mode,
            honest_privileged_xy=honest_privileged_xy,
        )
        environment: Any = Monitor(
            raw_env,
            filename=str(run_directory / "training.monitor.csv"),
            info_keywords=info_keywords,
        )
        is_vec = False
    else:
        fns = [
            _make_worker(
                args.config, train_seed_base + rank * 1000, curriculum_enabled, obs_mode, honest_privileged_xy
            )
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
        honest_privileged_xy=honest_privileged_xy,
    )
    assert evaluation_environment.environment_version == env_version

    gated: Optional[GatedCurriculum] = None
    if curriculum_mode == "gated":
        gated = GatedCurriculum(curriculum_cfg, start_level=int(args.start_level))
        # Apply the start level BEFORE learn()'s first env.reset() so no episode uses another level.
        env_call("set_curriculum_override", **gated.override())

    # Shared status dict for ProgressCallback + StageMonitorCallback + curriculum callbacks
    live_status: Dict[str, Any] = {
        "phase": "Fixed",
        "ready_prob": 1.0,
        "dr_scale": 0.0,
        "ready_max_stage": 0.0,
        "ready_lift_rate": 0.0,
        "ready_succ_rate": 0.0,
    }
    if gated is not None:
        live_status.update(
            phase=f"L{gated.level}.{gated.substep} {gated.level_name}",
            ready_prob=float(gated.stage_probs()["ready"]),
            dr_scale=float(gated.dr_scale()),
        )
    elif curriculum_mode == "progress":
        live_status.update(phase="PhaseA", ready_prob=0.30)

    # Persistent [VAL] worker pool (created right before learn(), closed in the final ``finally``).
    eval_pool: Optional[EvalWorkerPool] = None

    # Timestep bookkeeping (resume with --no-reset-num-timesteps continues the counter).
    step_anchor: Dict[str, int] = {"start": 0, "end": total_steps}

    def steps_done(num_timesteps: int) -> int:
        return max(0, int(num_timesteps) - step_anchor["start"])

    class GatedCurriculumCallback(BaseCallback):
        """Performance-gated chained reverse curriculum (Levels L0..L{N_LEVELS-1}).

        Every finished episode is recorded under its ACTUAL ``reset_stage`` (any of the 7
        ``RESET_STAGES``, after fallback) and the ``curriculum_level_id`` it started under.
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

    class CurriculumCallback(BaseCallback):
        """Legacy time-based schedule (curriculum.mode: progress) via ``set_curriculum_state``."""

        def __init__(self) -> None:
            super().__init__()
            self.update_interval = max(1, int(curriculum_cfg.get("update_interval_steps", 1000)))
            self._last_step = 0

        def _push_progress(self, progress: float) -> None:
            phase, probs, _, dr_scale = compute_curriculum_schedule(progress, curriculum_cfg)
            env_call("set_curriculum_state", progress)
            live_status["phase"] = phase
            live_status["ready_prob"] = float(probs["ready"])
            live_status["dr_scale"] = float(dr_scale)
            self.logger.record("curriculum/progress", float(progress))
            self.logger.record("curriculum/ready_prob", float(probs["ready"]))
            self.logger.record("curriculum/dr_scale", float(dr_scale))

        def _on_training_start(self) -> None:
            self._last_step = self.num_timesteps
            self._push_progress(0.0)

        def _on_step(self) -> bool:
            if self.num_timesteps - self._last_step >= self.update_interval:
                self._last_step = self.num_timesteps
                progress = min(1.0, steps_done(self.num_timesteps) / max(1, total_steps))
                self._push_progress(progress)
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

    def phase_c_start_step() -> Optional[int]:
        """Curriculum-aware Phase C start (entropy-floor anneal start) for ``EntropyFloorCallback``."""
        if gated is not None:
            return gated.phase_c_start_step
        if curriculum_mode == "progress":
            p_b = float(curriculum_cfg.get("phase_b_end", 0.60))
            return step_anchor["start"] + int(round(p_b * total_steps))
        return None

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
            done = steps_done(self.num_timesteps)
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
            # Rollback guard (training-time only; nothing of it is saved into the .zip).
            self.rollback_drop = float(args.rollback_drop)
            self.max_rollbacks = int(args.max_rollbacks)
            self.rollbacks: list[Dict[str, Any]] = []
            self.best_success_mean = -math.inf
            self._good_state: Optional[Dict[str, Any]] = None
            self._good_log_ent: Any = None
            self._good_step: Optional[int] = None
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
            if self.rollback_drop > 0.0:
                # Reference point: the start (resumed) policy is validated -- and kept as policy_best
                # unless something better appears -- before any gradient step can move it.
                print("  [ROLLBACK] validating the start policy as the reference", flush=True)
                self.run_validation()

        def _snapshot(self) -> None:
            self._good_state = {k: v.detach().clone() for k, v in self.model.policy.state_dict().items()}
            log_ent = getattr(self.model, "log_ent_coef", None)
            self._good_log_ent = None if log_ent is None else log_ent.detach().clone()
            self._good_step = int(self.num_timesteps)

        def _rollback(self, success_mean: float) -> None:
            assert self._good_state is not None
            self.model.policy.load_state_dict(self._good_state)
            log_ent = getattr(self.model, "log_ent_coef", None)
            if log_ent is not None and self._good_log_ent is not None:
                log_ent.data.copy_(self._good_log_ent)
            # Fresh Adam moments: the drifted momentum would push straight back into the collapse.
            for opt in (
                self.model.policy.actor.optimizer,
                self.model.policy.critic.optimizer,
                getattr(self.model, "ent_coef_optimizer", None),
            ):
                if opt is not None:
                    opt.state.clear()
            self.rollbacks.append(
                {"step": int(self.num_timesteps), "to_step": self._good_step, "success_mean": success_mean}
            )
            print(
                f"  [ROLLBACK {len(self.rollbacks)}/{self.max_rollbacks}] success_mean={success_mean:.3f} < "
                f"best {self.best_success_mean:.3f} - {self.rollback_drop:.3f} -> weights restored from "
                f"@{self._good_step}",
                flush=True,
            )

        def _guard(self, c_res: Dict[str, Any], s_res: Dict[str, Any]) -> bool:
            """Returns False when training must stop (too many rollbacks)."""
            if self.rollback_drop <= 0.0:
                return True
            success_mean = 0.5 * (float(c_res["success_rate"]) + float(s_res["success_rate"]))
            if self._good_state is None or success_mean >= self.best_success_mean - self.rollback_drop:
                self.best_success_mean = max(self.best_success_mean, success_mean)
                self._snapshot()
                return True
            self._rollback(success_mean)
            if len(self.rollbacks) > self.max_rollbacks:
                print(f"  [ROLLBACK] limit {self.max_rollbacks} exceeded -> stopping training", flush=True)
                return False
            return True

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

            progress = steps_done(self.num_timesteps) / max(1, total_steps)
            # With the gated curriculum, only a PHASE_C_LEVEL (Phase C ext. DR) policy may stop early.
            level_ok = gated is None or gated.level >= PHASE_C_LEVEL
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
            return self._guard(c_res, s_res)

        def _on_step(self) -> bool:
            if self.num_timesteps - self._last_step < self.val_interval:
                return True
            self._last_step = self.num_timesteps
            return self.run_validation()

    # Standard SB3 SAC("MlpPolicy", ...) — Week 11 5-API pattern
    resume_overrides: Optional[Dict[str, Any]] = None
    if resume_path is not None:
        # Standard SAC.load (custom_objects=None). Saved policy/arch/ent_coef/target_entropy are kept;
        # this run's lr (--lr or config training.learning_rate), batch/grad steps, buffer size,
        # train_freq and learning_starts ALWAYS override the checkpoint's values.
        model = SAC.load(
            str(resume_path),
            env=environment,
            device=device,
            learning_rate=learning_rate,
            batch_size=batch_size,
            gradient_steps=gradient_steps,
            learning_starts=learning_starts,
            buffer_size=int(training["buffer_size"]),
            tensorboard_log=str(tensorboard),
            verbose=1,
        )
        saved_ver = getattr(model, "environment_version", None)
        if saved_ver is not None and saved_ver != env_version:
            raise ValueError(f"--resume policy environment_version={saved_ver!r} != {env_version!r}")
        # set_parameters() reloaded the checkpoint's optimizer state_dicts (old param_group lrs);
        # re-assert everything BEFORE collect_policy_warmup / ActorFreezeCallback capture the lr.
        resume_overrides = apply_resume_overrides(
            model,
            learning_rate=learning_rate,
            batch_size=batch_size,
            gradient_steps=gradient_steps,
            buffer_size=int(training["buffer_size"]),
            train_freq=int(training["train_freq"]),
            learning_starts=learning_starts,
            init_ent_coef=args.init_ent_coef,
            target_entropy=resume_target_entropy,
            gamma=gamma_override,
        )
        print(
            f"[RESUME] lr={resume_overrides['learning_rate']:g} batch={resume_overrides['batch_size']} "
            f"grad_steps={resume_overrides['gradient_steps']} buffer={resume_overrides['buffer_size']} "
            f"(buffer re-allocated={resume_overrides['replay_buffer_reallocated']}) | "
            f"ent_coef {resume_overrides['prev_ent_coef']} -> {resume_overrides['ent_coef']} "
            f"(init applied={resume_overrides['init_ent_coef_applied']}) | target_entropy "
            f"{resume_overrides['prev_target_entropy']} -> {resume_overrides['target_entropy']} | gamma "
            f"{resume_overrides['prev_gamma']} -> {resume_overrides['gamma']}",
            flush=True,
        )
        model.set_random_seed(seed)
    else:
        model = SAC(
            "MlpPolicy",
            environment,
            learning_rate=learning_rate,
            buffer_size=int(training["buffer_size"]),
            learning_starts=learning_starts,
            batch_size=batch_size,
            gamma=float(effective_gamma if effective_gamma is not None else training["gamma"]),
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
    # Ensure worker seeds stay >= 20000 after SAC(seed=...) / set_random_seed (Seed 0..9 sealed).
    model.get_env().seed(train_seed_base)

    if resume_path is not None and not args.reset_num_timesteps:
        step_anchor["start"] = int(model.num_timesteps)
    step_anchor["end"] = step_anchor["start"] + total_steps

    # Anti critic-shock (resume): replay buffer starts with the resumed policy's OWN transitions
    # (mixed deterministic / stochastic) instead of learning_starts uniform-random actions, then
    # training starts immediately.
    warmup_collected = 0
    if resume_path is not None and warmup_policy_steps > 0:
        t_w = time.monotonic()
        warmup_collected = collect_policy_warmup(model, warmup_policy_steps, det_frac=warmup_det_frac)
        model.learning_starts = 0
        print(
            f"Policy warm-up: {warmup_collected} transitions of the resumed policy -> replay buffer "
            f"(size={model.replay_buffer.size()}, det envs={warmup_det_count(n_envs, warmup_det_frac)}/{n_envs}), "
            f"learning_starts=0 ({time.monotonic() - t_w:.1f}s)",
            flush=True,
        )

    validation_callback = ValidationCallback()
    callback_items: list[Any] = []
    if gated is not None:
        callback_items.append(GatedCurriculumCallback(gated))
    elif curriculum_mode == "progress":
        callback_items.append(CurriculumCallback())
    actor_freeze_callback: Optional[ActorFreezeCallback] = None
    qbc_callback: Optional[QBCActorCallback] = None
    if args.qbc_alpha > 0.0:
        # SB3's own actor update is off for the WHOLE run; QBCActorCallback (after it in the list) is the
        # only actor optimiser. _on_training_end of the freeze callback restores a clean actor for saving.
        actor_freeze_callback = ActorFreezeCallback(10**15, critic_freeze_lr=critic_freeze_lr, verbose=1)
        qbc_callback = QBCActorCallback(
            float(args.qbc_alpha),
            updates=int(args.qbc_updates),
            lr=float(args.qbc_lr),
            batch_size=int(args.qbc_batch_size),
            start_after=int(args.qbc_start),
            log_interval=int(training.get("ent_floor_log_interval", 1000)),
            verbose=1,
        )
        callback_items += [actor_freeze_callback, qbc_callback]
    elif actor_freeze_steps > 0:
        actor_freeze_callback = ActorFreezeCallback(
            actor_freeze_steps,
            critic_freeze_lr=critic_freeze_lr,
            verbose=1,
            max_freeze_steps=int(args.max_freeze_steps),
            plateau_tol=float(args.plateau_tol),
            plateau_interval=int(args.plateau_interval),
        )
        callback_items.append(actor_freeze_callback)
    # STRICTLY AFTER ActorFreezeCallback: on the unfreeze step the freeze callback restores
    # requires_grad first, then the anchor sees a trainable actor and starts its decay.
    actor_anchor_callback: Optional[ActorAnchorCallback] = None
    if anchor_steps > 0:
        actor_anchor_callback = ActorAnchorCallback(
            anchor_steps,
            anchor_lr=anchor_lr,
            anchor_updates=anchor_updates,
            log_std_coef=anchor_log_std_coef,
            batch_size=anchor_batch_size,
            log_interval=int(training.get("ent_floor_log_interval", 1000)),
            verbose=1,
            lambda_floor=float(args.anchor_floor),
        )
        callback_items.append(actor_anchor_callback)
    callback_items += [
        StageMonitorCallback(),
        EntropyFloorCallback(
            min_ent_coef=min_ent_coef,
            min_ent_coef_final=min_ent_coef_final,
            max_ent_coef=max_ent_coef,
            phase_c_start_fn=phase_c_start_step,
            end_step_fn=lambda: step_anchor["end"],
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
            honest_privileged_xy=honest_privileged_xy,
        )

    started = time.monotonic()
    try:
        print(
            f"Run: {run_name} | Device: {model.device} | n_envs={n_envs} | "
            f"steps={total_steps} | batch={batch_size} | grad_steps={gradient_steps} "
            f"(UTD={gradient_steps / max(1, n_envs):.2f}) | lr={learning_rate:g} | curriculum={curriculum_mode}"
            + (f" start=L{gated.level} {gated.level_name}" if gated is not None else "")
            + f" | obs_mode={obs_mode}"
            + (" honest_privileged_xy=True" if honest_privileged_xy else "")
            + f" | val_workers={eval_workers}"
            + (f" | resume={resume_path.name} reset_num_timesteps={args.reset_num_timesteps}" if resume_path else "")
            + (f" | warmup={warmup_collected}" if warmup_collected else "")
            + (f" | actor_freeze={actor_freeze_steps}" if actor_freeze_steps else "")
            + (f" critic_freeze_lr={critic_freeze_lr:g}" if critic_freeze_lr is not None else "")
            + (
                f" max_freeze={args.max_freeze_steps} plateau_tol={args.plateau_tol:g}"
                if args.max_freeze_steps > 0
                else ""
            )
            + (f" | anchor_floor={args.anchor_floor:g}" if args.anchor_floor > 0 else "")
            + (
                f" | qbc alpha={args.qbc_alpha:g} updates={args.qbc_updates} lr={args.qbc_lr:g} "
                f"start={args.qbc_start}"
                if args.qbc_alpha > 0
                else ""
            )
            + (
                f" | rollback_drop={args.rollback_drop:g} max_rollbacks={args.max_rollbacks}"
                if args.rollback_drop > 0
                else ""
            )
            + (f" | max_ent_coef={max_ent_coef:g}" if max_ent_coef is not None else "")
            + (f" | gamma={float(model.gamma):g}" if gamma_override is not None else "")
            + (
                f" | anchor={anchor_steps} anchor_lr={anchor_lr:g} anchor_updates={anchor_updates} "
                f"anchor_log_std_coef={anchor_log_std_coef:g} anchor_batch={anchor_batch_size}"
                if anchor_steps > 0
                else ""
            ),
            flush=True,
        )
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            log_interval=int(training["log_interval"]),
            tb_log_name="sac_pick_place",
            reset_num_timesteps=bool(args.reset_num_timesteps),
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
            "steps_per_second": steps_done(model.num_timesteps) / max(elapsed, 1.0e-9),
            "gradient_updates": int(model._n_updates),
            "stopped_early": validation_callback.stopped_early,
            "stop_step": validation_callback.stop_step,
            "best_step": validation_callback.best_step,
            "best_score": list(validation_callback.best_score) if validation_callback.best_step is not None else None,
            "obs_mode": obs_mode,
            "honest_privileged_xy": honest_privileged_xy,
            "eval_workers": eval_workers,
            "warmup_policy_transitions": int(warmup_collected),
            "resume_overrides": resume_overrides,
            "actor_freeze_steps": int(actor_freeze_steps),
            "critic_freeze_lr": critic_freeze_lr,
            "max_ent_coef": max_ent_coef,
            "warmup_det_frac": warmup_det_frac,
            "actor_unfrozen_at": None if actor_freeze_callback is None else actor_freeze_callback.unfrozen_at,
            "gamma": float(model.gamma),
            "gamma_override": gamma_override,
            "anchor_steps": anchor_steps,
            "anchor_lr": anchor_lr,
            "anchor_updates": anchor_updates,
            "anchor_log_std_coef": anchor_log_std_coef,
            "anchor_batch_size": anchor_batch_size,
            "anchor_decay_start_step": (
                None if actor_anchor_callback is None else actor_anchor_callback._decay_start_step
            ),
            "anchor_total_updates": (
                0 if actor_anchor_callback is None else int(actor_anchor_callback._total_anchor_updates)
            ),
            "anchor_floor": float(args.anchor_floor),
            "max_freeze_steps": int(args.max_freeze_steps),
            "unfreeze_reason": None if actor_freeze_callback is None else actor_freeze_callback.unfreeze_reason,
            "rollback_drop": float(args.rollback_drop),
            "rollbacks": validation_callback.rollbacks,
            "qbc_alpha": float(args.qbc_alpha),
            "qbc_updates": int(args.qbc_updates),
            "qbc_lr": float(args.qbc_lr),
            "qbc_start": int(args.qbc_start),
            "qbc_started_at": None if qbc_callback is None else qbc_callback.started_at,
            "qbc_total_updates": 0 if qbc_callback is None else int(qbc_callback.total_updates),
            "curriculum_mode": curriculum_mode,
            "curriculum_final_level": None if gated is None else int(gated.level),
            "curriculum_final_substep": None if gated is None else int(gated.substep),
            "curriculum_history": None if gated is None else [list(h) for h in gated.history],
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
