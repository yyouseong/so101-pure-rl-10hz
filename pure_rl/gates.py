"""Acceptance gates 0..5 (docs/archive/pure_rl_10hz_design.md §7.2) with explicit PASS / FAIL judgement.

Every gate returns a ``GateResult`` holding the measured values next to their thresholds so the
report shows *why* a gate passed or failed. ``passed=None`` marks a criterion that could not be
measured on this machine (e.g. CPU/GPU comparison without CUDA) — it never counts as a pass.
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

import numpy as np

from .env import DRConfig, PureRLPickPlace10HzEnv
from .observation import OBSERVATION_SIZE

if TYPE_CHECKING:  # pragma: no cover
    from .evaluate import EvalWorkerPool

GATE3_SEEDS: list[int] = [100, 103, 106, 109, 112, 115, 118, 121, 124]
GATE3_DISP_M = 0.015
GATE3_FAR_X_M = 0.30
GATE4_LATENCIES_MS = (50.0, 80.0)
GATE4_VEL_SCALE = 0.7
GATE4_RIGID_Q5_RAD = 0.13
GATE1_N_OBS = 64

# Pass fractions exactly as the design states them in counts (§7.2): 96.7 % == 29/30, etc.
CLEAN_FRAC = 29.0 / 30.0
STD_FRAC = 28.0 / 30.0
HARD_FRAC = 25.0 / 30.0
LOOPBACK_FRAC = 28.0 / 30.0
RIGID_FRAC = 27.0 / 30.0
# Rigid-stop success may drop by at most 1 episode out of 30 vs Clean ("3.3 %p" == 1/30 exactly).
RIGID_MAX_DROP_FRAC = 1.0 / 30.0

EvalFn = Callable[..., tuple[dict[str, Any], list[dict[str, Any]]]]


@dataclass
class Criterion:
    name: str
    value: Any
    threshold: str
    passed: Optional[bool]


@dataclass
class GateResult:
    gate: int
    title: str
    criteria: list[Criterion] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, value: Any, threshold: str, passed: Optional[bool]) -> None:
        self.criteria.append(Criterion(name, value, threshold, None if passed is None else bool(passed)))

    @property
    def passed(self) -> Optional[bool]:
        if any(c.passed is False for c in self.criteria):
            return False
        if any(c.passed is None for c in self.criteria):
            return None
        return True

    @property
    def status(self) -> str:
        return {True: "PASS", False: "FAIL", None: "INCOMPLETE"}[self.passed]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"] = self.status
        return out


def _rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / max(1, n):.1f}%)"


def _need(n: int, frac: float) -> int:
    """Minimum count satisfying ``k / n >= frac`` (e.g. 29/30 for 96.7 %)."""
    return int(np.ceil(frac * n - 1e-9))


def _parallel_kwargs(
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Extra ``evaluate(...)`` kwargs for parallel evaluation; ``{}`` keeps the legacy call exactly."""
    if eval_pool is None and int(eval_workers) <= 1:
        return {}
    out: dict[str, Any] = {"eval_workers": int(eval_workers), "eval_pool": eval_pool}
    if policy_path is not None:
        out["policy_path"] = policy_path
    return out


# ============================================================================= Gate 0
def gate0_authenticity(
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: EvalFn,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
) -> GateResult:
    """ZeroAction & RandomAction must both score 0 %; ZeroAction keeps q_cmd fixed for 300 steps.

    ZeroAction (``model=None``) may run in parallel workers; RandomAction uses ONE shared RNG
    stream across seeds and therefore always runs sequentially (custom callable fallback).
    """
    g = GateResult(0, "RL authenticity (ZeroAction / RandomAction)")
    environment.set_dr_config(DRConfig.clean())

    par = _parallel_kwargs(eval_workers, eval_pool)
    zero_success = 0
    max_dq = 0.0
    if par:
        s_zero, r_zero = evaluate(
            model=None,
            environment=environment,
            seeds=seeds,
            mode_name="gate0_zero",
            dr_config=DRConfig.clean(),
            **par,
        )
        zero_success = int(s_zero["successes"])
        # A row without the measurement must never count as a pass.
        max_dq = max((float(r.get("max_abs_dq_cmd", np.inf)) for r in r_zero), default=0.0)
    else:
        for seed in seeds:
            environment.reset(seed=int(seed), options={"reset_stage": "ready"})
            q0 = environment.cmd_state.q_cmd.copy()
            done = False
            info: dict[str, Any] = {}
            while not done:
                _, _, term, trunc, info = environment.step(np.zeros(6, dtype=np.float32))
                max_dq = max(max_dq, float(np.max(np.abs(environment.cmd_state.q_cmd - q0))))
                done = bool(term or trunc)
            zero_success += int(bool(info.get("is_success", False)))
    n = len(seeds)
    g.add("ZeroAction success", _rate(zero_success, n), "0/N", zero_success == 0)
    g.add("ZeroAction max|dq_cmd| (300 steps)", f"{max_dq:.2e}", "< 1e-9", max_dq < 1e-9)

    def _random_policy_factory() -> Callable[[np.ndarray], np.ndarray]:
        rng = np.random.default_rng(20251202)
        return lambda _obs: rng.uniform(-1.0, 1.0, size=6).astype(np.float32)

    s_rand, _ = evaluate(
        model=_random_policy_factory(),
        environment=environment,
        seeds=seeds,
        mode_name="gate0_random",
        dr_config=DRConfig.clean(),
    )
    g.add("RandomAction success", _rate(int(s_rand["successes"]), n), "0/N", int(s_rand["successes"]) == 0)
    g.details = {"zero_max_dq_cmd": max_dq, "random_summary": s_rand}
    return g


# ============================================================================= Gate 1
def gate1_portability(policy_path: Path, environment: PureRLPickPlace10HzEnv, seed: int = 100) -> GateResult:
    """Standard ``SAC.load(..., device="cpu")`` without custom_objects + version + determinism + CPU/GPU."""
    import torch
    from stable_baselines3 import SAC

    g = GateResult(1, "Standard SB3 CPU portability")
    try:
        model = SAC.load(str(policy_path), env=environment, device="cpu")  # custom_objects=None
        g.add("SAC.load(device='cpu', custom_objects=None)", "ok", "loads", True)
    except Exception as exc:  # noqa: BLE001 - report the exact failure
        g.add("SAC.load(device='cpu', custom_objects=None)", f"{type(exc).__name__}: {exc}", "loads", False)
        return g

    saved = getattr(model, "environment_version", None)
    g.add("environment_version", str(saved), environment.environment_version, saved == environment.environment_version)
    obs_shape = tuple(model.observation_space.shape)
    g.add("observation space", f"{obs_shape} {model.observation_space.dtype}", f"({OBSERVATION_SIZE},) float32",
          obs_shape == (OBSERVATION_SIZE,) and model.observation_space.dtype == np.float32)
    policy_cls = f"{type(model.policy).__module__}.{type(model.policy).__name__}"
    g.add("policy class", policy_cls, "stable_baselines3.sac.policies.*",
          type(model.policy).__module__.startswith("stable_baselines3."))

    # Collect real observations from a deterministic clean rollout.
    environment.set_dr_config(DRConfig.clean())
    obs, _ = environment.reset(seed=int(seed), options={"reset_stage": "ready"})
    batch = [obs]
    while len(batch) < GATE1_N_OBS:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = environment.step(action)
        batch.append(obs)
        if term or trunc:
            obs, _ = environment.reset(seed=int(seed) + len(batch), options={"reset_stage": "ready"})
    obs_batch = np.asarray(batch, dtype=np.float32)

    runs = [model.predict(obs_batch, deterministic=True)[0] for _ in range(3)]
    bit_equal = all(np.array_equal(runs[0], r) for r in runs[1:])
    g.add("3x repeated predict bit-identical", bit_equal, "True", bit_equal)

    if torch.cuda.is_available():
        gpu_model = SAC.load(str(policy_path), env=environment, device="cuda")
        a_gpu = gpu_model.predict(obs_batch, deterministic=True)[0]
        diff = float(np.max(np.abs(np.asarray(a_gpu, dtype=np.float64) - np.asarray(runs[0], dtype=np.float64))))
        g.add("CPU vs GPU max|Δa|", f"{diff:.2e}", "< 1e-5", diff < 1e-5)
    else:
        g.add("CPU vs GPU max|Δa|", "CUDA unavailable", "< 1e-5", None)
    g.details = {"n_obs": int(obs_batch.shape[0]), "policy_path": str(policy_path)}
    return g


# ============================================================================= Gate 2
def gate2_performance(
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: EvalFn,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    g = GateResult(2, "Development performance (Clean / Std-Stress / Hard-Stress)")
    summaries: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    par = _parallel_kwargs(eval_workers, eval_pool, policy_path)
    for mode, drc, frac in (
        ("clean", DRConfig.clean(), CLEAN_FRAC),
        ("std_stress", DRConfig.eval_standard_stress(), STD_FRAC),
        ("hard_stress", DRConfig.eval_hard_stress(), HARD_FRAC),
    ):
        s, r = evaluate(model=model, environment=environment, seeds=seeds, mode_name=mode, dr_config=drc, **par)
        summaries[mode] = s
        rows.extend(r)
        n = int(s["episodes"])
        k = int(s["successes"])
        need = _need(n, frac)
        g.add(f"{mode} success", _rate(k, n), f">= {need}/{n} ({100 * frac:.1f}%)", k >= need)
        g.add(f"{mode} monitor hit", f"{100.0 * s['monitor_hit_rate']:.1f}%", "0%", s["monitor_hit_rate"] == 0.0)
        if mode in ("clean", "std_stress"):
            g.add(f"{mode} collision", f"{100.0 * s['collision_rate']:.1f}%", "0%", s["collision_rate"] == 0.0)
            g.add(f"{mode} mean margin", f"{s['mean_margin_mm']:+.2f} mm", ">= +6.0 mm", s["mean_margin_mm"] >= 6.0)
    return g, summaries, rows


# ============================================================================= Gate 3
def gate3_recovery(
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    evaluate: EvalFn,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, Any], list[dict[str, Any]]]:
    """Cube is displaced 15 mm after latching during the descent; no scripted retry exists."""
    g = GateResult(3, "Autonomous recovery (15 mm displacement after latch)")
    s, rows = evaluate(
        model=model,
        environment=environment,
        seeds=GATE3_SEEDS,
        mode_name="gate3_recovery",
        dr_config=DRConfig.clean(),
        empty_grip_disp_m=GATE3_DISP_M,
        **_parallel_kwargs(eval_workers, eval_pool, policy_path),
    )
    n = len(rows)
    k = int(s["successes"])
    far = sum(1 for r in rows if r["is_success"] and r["spawn_x"] > GATE3_FAR_X_M)
    injected = sum(1 for r in rows if r["empty_grip_injected"])
    col = sum(1 for r in rows if r["collision"])
    g.add("success", _rate(k, n), ">= 6/9", k >= 6)
    g.add("far successes (spawn X > 0.30 m)", far, ">= 2", far >= 2)
    g.add("abnormal collision", _rate(col, n), "0/9", col == 0)
    g.add("displacement actually injected", f"{injected}/{n}", f"{n}/{n}", injected == n)
    g.details = {"summary": s}
    return g, s, rows


# ============================================================================= Gate 4
def gate4_loopback(
    policy_model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: EvalFn,
    clean_summary: Optional[dict[str, Any]] = None,
    log: Callable[[str], None] = print,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """① EGL loopback (vision + latency 50/80 ms + vel_scale 0.7) ② rigid-stop q5 sensitivity.

    ① ALWAYS runs strictly sequentially in this process (one EGL context; multi-process NVIDIA
    EGL contexts contend). Only ② (Clean fallback + Rigid-q5, plain env episodes) may use
    ``eval_pool`` / ``eval_workers``.
    """
    from .real_controller import PureRLControllerConfig, PureRLLoopbackBackend, PureRLRealController

    g = GateResult(4, "Real loopback & rigid-stop sensitivity")
    par = _parallel_kwargs(eval_workers, eval_pool, policy_path)
    summaries: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    n = len(seeds)
    need = _need(n, LOOPBACK_FRAC)

    for lat in GATE4_LATENCIES_MS:
        backend = PureRLLoopbackBackend(latency_ms=lat, vel_scale=GATE4_VEL_SCALE)
        ctrl = PureRLRealController(vision=backend.vision, policy_model=policy_model, config=PureRLControllerConfig())
        rows: list[dict[str, Any]] = []
        try:
            for seed in seeds:
                spawn = backend.reset(int(seed))
                res = ctrl.run_episode(backend)
                sm = res.sim_metrics
                rows.append({
                    "mode": f"gate4_loopback_{int(lat)}ms",
                    "seed": int(seed),
                    "spawn_x": float(spawn[0]),
                    "spawn_y": float(spawn[1]),
                    "is_success": bool(res.success),
                    "is_success_rule": bool(sm.get("is_success_rule", False)),
                    "failure_reason": "" if res.success else str(res.reason),
                    "collision": bool(
                        sm.get("abnormal_collision", False)
                        or sm.get("robot_floor", False)
                        or sm.get("monitor_hit", False)
                    ),
                    "monitor_hit": bool(sm.get("monitor_hit", False)),
                    "steps": int(res.n_steps),
                    "elapsed_time_s": float(sm.get("elapsed_time_s", res.elapsed_time_s)),
                    "margin_mm": float(sm.get("margin_mm", -99.0)),
                    "rms_da": float(res.rms_da),
                })
                log(f"  [Gate4 {int(lat)}ms] seed={seed} success={res.success} reason={res.reason} rms_da={res.rms_da:.3f}")
        finally:
            ctrl.close()
            backend.close()
        k = sum(r["is_success"] for r in rows)
        col = sum(r["collision"] for r in rows)
        rms = [r["rms_da"] for r in rows]
        mean_rms = float(np.mean(rms)) if rms else 0.0
        max_rms = float(np.max(rms)) if rms else 0.0
        tag = f"loopback {int(lat)} ms"
        g.add(f"{tag} success", _rate(k, n), f">= {need}/{n} (93.3%)", k >= need)
        g.add(f"{tag} collision", _rate(col, n), "0%", col == 0)
        g.add(f"{tag} RMS(Δa) max", f"{max_rms:.3f} (mean {mean_rms:.3f})", "< 0.25", max_rms < 0.25)
        summaries[f"gate4_loopback_{int(lat)}ms"] = {
            "mode": f"gate4_loopback_{int(lat)}ms",
            "episodes": n,
            "successes": int(k),
            "success_rate": k / max(1, n),
            "collision_rate": col / max(1, n),
            "monitor_hit_rate": sum(r["monitor_hit"] for r in rows) / max(1, n),
            "mean_margin_mm": float(np.mean([r["margin_mm"] for r in rows])) if rows else -99.0,
            "mean_rms_da": mean_rms,
            "max_rms_da": max_rms,
        }
        all_rows.extend(rows)

    # ② rigid-stop simulation inside the env: both_jaws -> q_obs[5] = max(q_meas[5], 0.13)
    if clean_summary is None:
        clean_summary, clean_rows = evaluate(
            model=policy_model,
            environment=environment,
            seeds=seeds,
            mode_name="clean",
            dr_config=DRConfig.clean(),
            **par,
        )
        summaries["clean"] = clean_summary
        all_rows.extend(clean_rows)
    rigid_cfg = DRConfig(enabled=True, rigid_q5_fixed_rad=GATE4_RIGID_Q5_RAD)
    s_rigid, r_rigid = evaluate(
        model=policy_model,
        environment=environment,
        seeds=seeds,
        mode_name="gate4_rigid_q5",
        dr_config=rigid_cfg,
        **par,
    )
    all_rows.extend(r_rigid)
    summaries["gate4_rigid_q5"] = s_rigid
    drop_pp = 100.0 * (float(clean_summary["success_rate"]) - float(s_rigid["success_rate"]))
    need_r = _need(n, RIGID_FRAC)
    g.add("rigid-stop success", _rate(int(s_rigid["successes"]), n), f">= {need_r}/{n} (90.0%)",
          int(s_rigid["successes"]) >= need_r)
    max_drop_pp = 100.0 * RIGID_MAX_DROP_FRAC
    g.add("rigid-stop drop vs clean", f"{drop_pp:+.1f} %p", f"<= {max_drop_pp:.1f} %p (1/30)",
          drop_pp <= max_drop_pp + 1e-9)
    return g, summaries, all_rows


# ============================================================================= Gate 5
def gate5_official(summary: dict[str, Any], rows: Sequence[dict[str, Any]]) -> GateResult:
    """Sealed Seed 0..9 (Clean) judgement; the episodes themselves are run by ``evaluate``."""
    g = GateResult(5, "Official sealed evaluation (Seed 0..9)")
    n = len(rows)
    k = int(summary["successes"])
    k_rule = sum(bool(r["is_success_rule"]) for r in rows)
    over_time = sum(1 for r in rows if r["is_success"] and r["elapsed_time_s"] > 30.0 + 1e-9)
    col = sum(1 for r in rows if r["collision"])
    g.add("success (is_success)", _rate(k, n), ">= 8/10 (target 10/10)", k >= 8)
    g.add("success (is_success_rule)", _rate(k_rule, n), "reported", True)
    g.add("all within 30 s", f"{over_time} over", "0", over_time == 0)
    g.add("collision", _rate(col, n), "0/10", col == 0)
    return g


# ============================================================================= runners
def _default_evaluate() -> EvalFn:
    from .evaluate import evaluate_policy_on_seeds

    return evaluate_policy_on_seeds


def run_gate0(
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: Optional[EvalFn] = None,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
) -> GateResult:
    return gate0_authenticity(
        environment, seeds, evaluate or _default_evaluate(), eval_workers=eval_workers, eval_pool=eval_pool
    )


def run_gate2(
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: Optional[EvalFn] = None,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    return gate2_performance(
        model,
        environment,
        seeds,
        evaluate or _default_evaluate(),
        eval_workers=eval_workers,
        eval_pool=eval_pool,
        policy_path=policy_path,
    )


def run_gate3(
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    evaluate: Optional[EvalFn] = None,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, Any], list[dict[str, Any]]]:
    return gate3_recovery(
        model,
        environment,
        evaluate or _default_evaluate(),
        eval_workers=eval_workers,
        eval_pool=eval_pool,
        policy_path=policy_path,
    )


def run_gate4(
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: Optional[EvalFn] = None,
    clean_summary: Optional[dict[str, Any]] = None,
    log: Callable[[str], None] = print,
    *,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    policy_path: Optional[Path | str] = None,
) -> tuple[GateResult, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    return gate4_loopback(
        model,
        environment,
        seeds,
        evaluate or _default_evaluate(),
        clean_summary,
        log,
        eval_workers=eval_workers,
        eval_pool=eval_pool,
        policy_path=policy_path,
    )


def run_gates(
    gate_set: Iterable[int],
    *,
    model: Any,
    policy_path: Path | str,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    evaluate: Optional[EvalFn] = None,
    eval_workers: int = 1,
    eval_pool: Optional["EvalWorkerPool"] = None,
    log: Callable[[str], None] = print,
) -> tuple[list[GateResult], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run DEV Gates 0..4 (Gate 5 is only ever run by the ``--official-seeds`` CLI path).

    Parallel settings are bound into ``evaluate`` with ``functools.partial`` so any evaluator with
    the plain ``evaluate(model=..., environment=..., seeds=..., mode_name=..., dr_config=...)``
    signature keeps working. Gate 4's EGL loopback always stays sequential.
    """
    gates_wanted = {int(x) for x in gate_set}
    if 5 in gates_wanted:
        raise ValueError("run_gates covers DEV Gates 0..4 only; Gate 5 (sealed Seed 0..9) is CLI-only")
    if any(int(s) < 100 for s in seeds):
        raise ValueError("DEV gates must use DEV seeds (>= 100); Seed 0..9 stay sealed")
    base_eval = evaluate or _default_evaluate()
    par = _parallel_kwargs(eval_workers, eval_pool, policy_path)
    ev: EvalFn = functools.partial(base_eval, **par) if par else base_eval

    results: list[GateResult] = []
    summaries: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    clean_summary: Optional[dict[str, Any]] = None
    if 0 in gates_wanted:
        results.append(gate0_authenticity(environment, seeds, ev, eval_workers=eval_workers, eval_pool=eval_pool))
    if 1 in gates_wanted:
        results.append(gate1_portability(Path(policy_path), environment))
    if 2 in gates_wanted:
        g2, s2, r2 = gate2_performance(model, environment, seeds, ev)
        results.append(g2)
        summaries.update(s2)
        rows.extend(r2)
        clean_summary = s2.get("clean")
    if 3 in gates_wanted:
        g3, s3, r3 = gate3_recovery(model, environment, ev)
        results.append(g3)
        summaries["gate3_recovery"] = s3
        rows.extend(r3)
    if 4 in gates_wanted:
        g4, s4, r4 = gate4_loopback(model, environment, seeds, ev, clean_summary, log)
        results.append(g4)
        summaries.update(s4)
        rows.extend(r4)
    return results, summaries, rows


# ============================================================================= report
def print_gate_report(results: Sequence[GateResult]) -> None:
    for res in results:
        print(f"\n[Gate {res.gate}] {res.title} -> {res.status}")
        for c in res.criteria:
            mark = {True: "PASS", False: "FAIL", None: "SKIP"}[c.passed]
            print(f"  [{mark}] {c.name}: {c.value}  (need {c.threshold})")
    if results:
        overall = "PASS" if all(r.passed is True for r in results) else "NOT PASSED"
        print(f"\nGates {','.join(str(r.gate) for r in results)}: {overall}")
