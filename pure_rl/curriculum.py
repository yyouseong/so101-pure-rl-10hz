"""Performance-gated DR curriculum (L4 -> L5 -> L6) + entropy-floor schedule.

Pure-Python state machine (no SB3 dependency) so it is unit-testable; ``train.py`` wraps it in a
callback that feeds finished episodes and broadcasts ``override()`` to every vectorized env via
``training_env.env_method("set_curriculum_override", **override)``. Every episode starts from the
``ready`` pose. The level numbers L4..L6 are kept from the former 7-level reverse curriculum (whose
mid-start levels L0..L3 were removed) so ``level_id`` values stay comparable with older runs.

Levels
------
L4 ReadyClean    (phase_a, DR 0) gate: ready >= .75
L5 PhaseB_DR     (phase_b, 4 sub-steps, dr_scale .25/.50/.75/1.0)
                 sub-step gate: (>= 25k steps AND ready >= .70) OR >= 60k steps
L6 PhaseC_ExtDR  (phase_c, DRConfig.phase_c_ext(**optional curriculum.phase_c_* keys))
                 — trains to budget.

Entropy floor: ``min_ent_coef`` (0.02) on L4..L5, linearly annealed 0.02 -> 0.005 on L6.

Every gate also needs ``>= min_episodes`` episodes (per gating stage) collected *inside* the
current level/sub-step and ``>= min_steps_per_level`` env steps in the current level. Rolling
windows are cleared on every advance; episodes that started under a previous level/sub-step
(``level_id`` mismatch) are ignored.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from .env import RESET_STAGES, DRConfig, phase_c_ext_kwargs_from_config

FIRST_LEVEL = 4  # ReadyClean
PHASE_B_LEVEL = 5
PHASE_C_LEVEL = 6
LEVELS = (FIRST_LEVEL, PHASE_B_LEVEL, PHASE_C_LEVEL)

DEFAULT_GATED_CONFIG: dict[str, Any] = {
    "window": 40,
    "min_episodes": 20,
    "min_steps_per_level": 10000,
    "levels": [
        {
            "name": "ReadyClean",
            "phase": "phase_a",
            "stage_probs": {"ready": 1.0},
            "advance_any": [{"success": {"ready": 0.75}}],
        },
    ],
    "phase_b": {
        "name": "PhaseB_DR",
        "dr_scales": [0.25, 0.50, 0.75, 1.00],
        "ready_probs": [1.00, 1.00, 1.00, 1.00],
        "ready_success": 0.70,
        "min_substep_steps": 25000,
        "max_substep_steps": 60000,
    },
    "phase_c": {"name": "PhaseC_ExtDR"},
}


@dataclass(frozen=True)
class GateClause:
    """AND over ``success`` and ``lift`` thresholds (keyed by reset stage)."""

    success: dict[str, float]
    lift: dict[str, float]

    def stages(self) -> set[str]:
        return set(self.success) | set(self.lift)


@dataclass(frozen=True)
class StaticLevel:
    name: str
    phase: str
    stage_probs: dict[str, float]
    clauses: tuple[GateClause, ...]


def _normalize_probs(probs: Mapping[str, float]) -> dict[str, float]:
    unknown = [k for k in probs if k not in RESET_STAGES]
    if unknown:
        raise ValueError(f"Unknown reset stages: {unknown}")
    raw = {k: float(probs.get(k, 0.0)) for k in RESET_STAGES}
    if any(v < 0.0 for v in raw.values()):
        raise ValueError(f"Negative stage probability: {raw}")
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("stage_probs must have positive mass")
    return {k: v / total for k, v in raw.items()}


def _parse_threshold_map(m: Optional[Mapping[str, Any]]) -> dict[str, float]:
    out = {str(k): float(v) for k, v in (m or {}).items()}
    unknown = [k for k in out if k not in RESET_STAGES]
    if unknown:
        raise ValueError(f"Unknown reset stages in gate: {unknown}")
    return out


def _parse_level(raw: Mapping[str, Any]) -> StaticLevel:
    clauses = []
    for c in raw.get("advance_any", []):
        extra = set(c) - {"success", "lift"}
        if extra:
            raise ValueError(f"Gate clause keys must be 'success'/'lift', got {sorted(extra)}")
        clause = GateClause(_parse_threshold_map(c.get("success")), _parse_threshold_map(c.get("lift")))
        if not clause.stages():
            raise ValueError("Empty gate clause")
        clauses.append(clause)
    if not clauses:
        raise ValueError(f"Level {raw.get('name')!r} has no advance_any clauses")
    return StaticLevel(
        name=str(raw["name"]),
        phase=str(raw.get("phase", "phase_a")),
        stage_probs=_normalize_probs(raw["stage_probs"]),
        clauses=tuple(clauses),
    )


def entropy_floor(
    num_timesteps: int,
    phase_c_start_step: Optional[int],
    end_step: int,
    min_ent_coef: float,
    min_ent_coef_final: float,
) -> float:
    """Entropy-coefficient floor: ``min_ent_coef`` on L4..L5 (before ``PHASE_C_LEVEL`` starts at
    ``phase_c_start_step``), then linear ``min_ent_coef -> min_ent_coef_final`` until ``end_step``."""
    if phase_c_start_step is None or num_timesteps <= phase_c_start_step:
        return float(min_ent_coef)
    span = max(1, int(end_step) - int(phase_c_start_step))
    frac = float(np.clip((int(num_timesteps) - int(phase_c_start_step)) / span, 0.0, 1.0))
    return float(min_ent_coef + (min_ent_coef_final - min_ent_coef) * frac)


class GatedCurriculum:
    """Performance-gated DR curriculum state machine (see module docstring)."""

    def __init__(
        self,
        curriculum_cfg: Optional[Mapping[str, Any]] = None,
        start_level: int = FIRST_LEVEL,
    ) -> None:
        cur = dict(curriculum_cfg or {})
        user = dict(cur.get("gated") or {})
        gcfg = copy.deepcopy(DEFAULT_GATED_CONFIG)
        for key in ("window", "min_episodes", "min_steps_per_level", "levels"):
            if key in user:
                gcfg[key] = copy.deepcopy(user[key])
        gcfg["phase_b"].update(dict(user.get("phase_b") or {}))
        gcfg["phase_c"].update(dict(user.get("phase_c") or {}))

        if int(start_level) not in LEVELS:
            raise ValueError(f"start_level must be one of {LEVELS}, got {start_level}")

        self.window = int(gcfg["window"])
        self.min_episodes = int(gcfg["min_episodes"])
        self.min_steps_per_level = int(gcfg["min_steps_per_level"])
        if self.min_episodes > self.window:
            raise ValueError("min_episodes must be <= window")
        self.static_levels: list[StaticLevel] = [_parse_level(lv) for lv in gcfg["levels"]]
        if len(self.static_levels) != 1:
            raise ValueError(f"curriculum.gated.levels must define exactly 1 level (L{FIRST_LEVEL} ReadyClean)")

        pb = gcfg["phase_b"]
        self.phase_b_name = str(pb["name"])
        self.phase_b_dr_scales = [float(v) for v in pb["dr_scales"]]
        self.phase_b_ready_probs = [float(v) for v in pb["ready_probs"]]
        if len(self.phase_b_dr_scales) != len(self.phase_b_ready_probs) or not self.phase_b_dr_scales:
            raise ValueError("phase_b.dr_scales and phase_b.ready_probs must be non-empty and equal length")
        if any(p != 1.0 for p in self.phase_b_ready_probs):
            # ``ready`` is the only reset stage, so there is nothing to mix in below 1.0.
            raise ValueError(f"phase_b.ready_probs must all be 1.0, got {self.phase_b_ready_probs}")
        self.phase_b_ready_success = float(pb["ready_success"])
        self.phase_b_min_sub_steps = int(pb["min_substep_steps"])
        self.phase_b_max_sub_steps = int(pb["max_substep_steps"])
        self.phase_c_name = str(gcfg["phase_c"]["name"])
        # Optional ``curriculum.phase_c_*`` keys -> DRConfig.phase_c_ext kwargs (defaults if omitted).
        self.phase_c_dr_kwargs: dict[str, Any] = phase_c_ext_kwargs_from_config(cur)
        _pc = DRConfig.phase_c_ext(**self.phase_c_dr_kwargs)  # validates the ranges eagerly
        self.phase_c_zero_bias_deg = float(_pc.joint_zero_bias_deg)
        self.phase_c_empty_grip_prob = float(_pc.empty_grip_prob)
        self.phase_c_rigid_q5_aug_prob = float(_pc.rigid_q5_aug_prob)

        self.level = int(start_level)
        self.substep = 0
        self.level_start_step = 0
        self.substep_start_step = 0
        self.phase_c_start_step: Optional[int] = None
        self.history: list[tuple[int, int, int]] = []  # (num_timesteps, level, substep)
        self._succ: dict[str, deque[float]] = {st: deque(maxlen=self.window) for st in RESET_STAGES}
        self._lift: dict[str, deque[float]] = {st: deque(maxlen=self.window) for st in RESET_STAGES}

    # ------------------------------------------------------------------ state
    def start(self, num_timesteps: int) -> None:
        """Anchor the current level at ``num_timesteps`` (call once at training start)."""
        self.level_start_step = int(num_timesteps)
        self.substep_start_step = int(num_timesteps)
        if self.level == PHASE_C_LEVEL and self.phase_c_start_step is None:
            self.phase_c_start_step = int(num_timesteps)
        self.history.append((int(num_timesteps), self.level, self.substep))

    @property
    def level_id(self) -> int:
        return int(self.level * 10 + self.substep)

    @property
    def level_name(self) -> str:
        if self.level < PHASE_B_LEVEL:
            return self.static_levels[0].name
        return self.phase_b_name if self.level == PHASE_B_LEVEL else self.phase_c_name

    @property
    def phase(self) -> str:
        if self.level < PHASE_B_LEVEL:
            return self.static_levels[0].phase
        return "phase_b" if self.level == PHASE_B_LEVEL else "phase_c"

    def level_steps(self, num_timesteps: int) -> int:
        return int(num_timesteps) - int(self.level_start_step)

    def substep_steps(self, num_timesteps: int) -> int:
        return int(num_timesteps) - int(self.substep_start_step)

    # ------------------------------------------------------- level contents
    def stage_probs(self) -> dict[str, float]:
        if self.level < PHASE_B_LEVEL:
            return dict(self.static_levels[0].stage_probs)
        return {"ready": 1.0}

    def dr_scale(self) -> float:
        if self.level < PHASE_B_LEVEL:
            return 0.0
        if self.level == PHASE_C_LEVEL:
            return 1.0
        return float(np.clip(self.phase_b_dr_scales[self.substep], 0.0, 1.0))

    def dr_config(self) -> DRConfig:
        if self.level < PHASE_B_LEVEL:
            return DRConfig.clean()
        if self.level == PHASE_B_LEVEL:
            return DRConfig.scaled_train(self.dr_scale())
        return DRConfig.phase_c_ext(**self.phase_c_dr_kwargs)  # fresh instance (no aliasing)

    def override(self) -> dict[str, Any]:
        """Keyword arguments for ``env.set_curriculum_override(**override)`` (all plain types)."""
        return {
            "phase": self.phase,
            "stage_probs": self.stage_probs(),
            "dr_cfg": self.dr_config().to_dict(),
            "dr_scale": self.dr_scale(),
            "level_id": self.level_id,
        }

    # -------------------------------------------------------------- episodes
    def record_episode(
        self,
        reset_stage: str,
        is_success: bool,
        reached_lift: bool,
        level_id: Optional[int] = None,
    ) -> bool:
        """Add one finished episode; returns False if it belongs to another level/sub-step."""
        if level_id is not None and int(level_id) != self.level_id:
            return False
        if reset_stage not in RESET_STAGES:
            return False
        self._succ[reset_stage].append(float(bool(is_success)))
        self._lift[reset_stage].append(float(bool(reached_lift)))
        return True

    def stage_stats(self) -> dict[str, dict[str, float]]:
        return {
            st: {
                "n": float(len(self._succ[st])),
                "success": float(np.mean(self._succ[st])) if self._succ[st] else 0.0,
                "lift": float(np.mean(self._lift[st])) if self._lift[st] else 0.0,
            }
            for st in RESET_STAGES
        }

    def _rate_ok(self, buf: deque[float], thr: float) -> bool:
        return len(buf) >= self.min_episodes and float(np.mean(buf)) >= float(thr)

    def _clause_met(self, clause: GateClause) -> bool:
        return all(self._rate_ok(self._succ[st], thr) for st, thr in clause.success.items()) and all(
            self._rate_ok(self._lift[st], thr) for st, thr in clause.lift.items()
        )

    def gate_met(self, num_timesteps: int) -> bool:
        if self.level >= PHASE_C_LEVEL:
            return False
        if self.level_steps(num_timesteps) < self.min_steps_per_level:
            return False
        if self.level < PHASE_B_LEVEL:
            return any(self._clause_met(c) for c in self.static_levels[0].clauses)
        sub_steps = self.substep_steps(num_timesteps)
        if sub_steps >= self.phase_b_max_sub_steps:
            return True
        return sub_steps >= self.phase_b_min_sub_steps and self._rate_ok(
            self._succ["ready"], self.phase_b_ready_success
        )

    def maybe_advance(self, num_timesteps: int) -> bool:
        """Advance at most one level/sub-step if its gate is met; returns True on change."""
        if not self.gate_met(num_timesteps):
            return False
        n = int(num_timesteps)
        if self.level < PHASE_B_LEVEL:
            self.level = PHASE_B_LEVEL
            self.substep = 0
            self.level_start_step = n
        elif self.substep < len(self.phase_b_dr_scales) - 1:
            self.substep += 1
        else:
            self.level = PHASE_C_LEVEL
            self.substep = 0
            self.level_start_step = n
            self.phase_c_start_step = n
        self.substep_start_step = n
        for st in RESET_STAGES:
            self._succ[st].clear()
            self._lift[st].clear()
        self.history.append((n, self.level, self.substep))
        return True
