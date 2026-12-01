"""Evaluate a trained 10 Hz pure-RL SAC policy (Week 11 evaluate.py equivalent + Gate 0..5)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import PROJECT_ROOT
from .env import DRConfig, PureRLPickPlace10HzEnv, load_config

DEV_SEEDS: list[int] = list(range(100, 130))
OFFICIAL_SEEDS: list[int] = list(range(0, 10))
GATE3_SEEDS: list[int] = [100, 103, 106, 109, 112, 115, 118, 121, 124]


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


def load_policy_cpu(policy_path: Path | str, environment: PureRLPickPlace10HzEnv) -> Any:
    """Load a standard SB3 SAC policy on CPU and verify ``environment_version``."""
    from stable_baselines3 import SAC

    path = Path(policy_path).resolve()
    try:
        model = SAC.load(str(path), env=environment, device="cpu")
    except Exception:
        # Cross-NumPy/Python fallback if space metadata fails unpickling
        model = SAC.load(
            str(path),
            env=environment,
            device="cpu",
            custom_objects={
                "observation_space": environment.observation_space,
                "action_space": environment.action_space,
            },
        )
    saved_ver = getattr(model, "environment_version", None)
    if saved_ver is not None and saved_ver != environment.environment_version:
        raise ValueError(
            f"Policy environment_version={saved_ver!r} != {environment.environment_version!r}; retrain required."
        )
    return model


def evaluate_policy_on_seeds(
    *,
    model: Any,
    environment: PureRLPickPlace10HzEnv,
    seeds: Sequence[int],
    mode_name: str,
    dr_config: DRConfig,
    empty_grip_disp_m: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run deterministic episodes on ``seeds`` (100% ``ready`` start) and return ``(summary, rows)``."""
    environment.set_dr_config(dr_config)
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        obs, info = environment.reset(seed=int(seed), options={"reset_stage": "ready"})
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
            if model is None:
                action = np.zeros(6, dtype=np.float32)
            elif callable(model) and not hasattr(model, "predict"):
                action = np.asarray(model(obs), dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32)
            if prev_a is not None:
                sq_diffs.append(float(np.sum((action - prev_a) ** 2)))
            prev_a = action.copy()
            obs, reward, terminated, truncated, info = environment.step(action)
            total_reward += float(reward)
            steps += 1
            ik_proj_steps += int(bool(info.get("shield_ik_projected", False)))
            mon_clamp_steps += int(bool(info.get("shield_monitor_clamped", False)))

            if empty_grip_disp_m is not None and not injected and not info.get("has_lifted", False):
                q_m = environment.get_q_meas()
                tcp_m = environment.shield.fk_tcp(q_m)
                if (
                    bool(info.get("is_latched", False))
                    and tcp_m[2] <= -0.0048495945 + 0.055
                    and not bool(info.get("both_jaws", False))
                    and q_m[5] >= 0.30
                ):
                    injected = environment.inject_cube_displacement(float(empty_grip_disp_m), rng=inj_rng)

        n_d = len(sq_diffs)
        rms_da = math.sqrt(sum(sq_diffs) / (6 * n_d)) if n_d > 0 else 0.0
        col = bool(
            info.get("episode_collision", False)
            or info.get("episode_robot_floor", False)
            or info.get("episode_monitor_hit", False)
        )
        rows.append(
            {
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
            }
        )

    n = max(1, len(rows))
    succ = [r for r in rows if r["is_success"]]
    valid = [r for r in rows if r["margin_mm"] > -50.0]
    summary = {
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
    return summary, rows


def print_summary(summaries: Dict[str, Dict[str, Any]]) -> None:
    for mode, s in summaries.items():
        print(
            f"{mode:14s}: success={100.0*s['success_rate']:5.1f}% ({s['successes']}/{s['episodes']}), "
            f"rule={100.0*s['success_rule_rate']:5.1f}%, col={100.0*s['collision_rate']:4.1f}%, "
            f"margin={s['mean_margin_mm']:+5.2f}mm (min {s['min_margin_mm']:+5.2f}), "
            f"yaw={s['mean_yaw_dev_deg']:4.1f}°, stage={s['mean_max_stage']:.2f}, "
            f"lift={100.0*s['lift_rate']:4.1f}%, rms_da={s['mean_rms_da']:.3f}"
        )


def write_evaluation(
    summaries: Dict[str, Dict[str, Any]], rows: List[Dict[str, Any]], directory: Path
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        with (directory / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Evaluate a Week-11-style pure-RL 10 Hz SAC policy.")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--model", choices=("best", "final", "converged"), default="best")
    parser.add_argument("--mode", choices=("clean", "std_stress", "hard_stress", "dual", "all"), default="all")
    parser.add_argument("--episodes", type=int, default=None, help="First N seeds of DEV_SEEDS")
    parser.add_argument("--official-seeds", action="store_true", help="Unlock sealed Seed 0..9 (final eval only)")
    parser.add_argument("--gates", default=None, help="Comma-separated gates to run, e.g. 0,1,2,3")
    args = parser.parse_args()

    torch.set_num_threads(1)
    cfg = load_config()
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

    environment = PureRLPickPlace10HzEnv(eval_mode=True, allow_official_seeds=bool(args.official_seeds))
    try:
        model = load_policy_cpu(policy_path, environment)
        summaries: Dict[str, Dict[str, Any]] = {}
        all_rows: List[Dict[str, Any]] = []

        if args.gates:
            gate_set = {int(g.strip()) for g in args.gates.split(",") if g.strip()}
            if 0 in gate_set:
                s0, r0 = evaluate_policy_on_seeds(
                    model=None, environment=environment, seeds=seeds, mode_name="gate0_zero", dr_config=DRConfig.clean()
                )
                summaries["gate0_zero"] = s0
                all_rows.extend(r0)
            if 1 in gate_set:
                obs_test, _ = environment.reset(seed=100)
                a1, _ = model.predict(obs_test, deterministic=True)
                a2, _ = model.predict(obs_test, deterministic=True)
                det_diff = float(np.max(np.abs(a1 - a2)))
                summaries["gate1_cpu"] = {
                    "mode": "gate1_cpu",
                    "episodes": 1,
                    "successes": int(det_diff == 0.0),
                    "success_rate": 1.0 if det_diff == 0.0 else 0.0,
                    "success_rule_rate": 1.0 if det_diff == 0.0 else 0.0,
                    "collision_rate": 0.0,
                    "mean_margin_mm": 0.0,
                    "min_margin_mm": 0.0,
                    "mean_yaw_dev_deg": 0.0,
                    "mean_max_stage": 0.0,
                    "lift_rate": 0.0,
                    "mean_rms_da": 0.0,
                    "deterministic_diff": det_diff,
                    "environment_version": environment.environment_version,
                }
            if 2 in gate_set:
                for mname, drc in (
                    ("clean", DRConfig.clean()),
                    ("std_stress", DRConfig.eval_standard_stress()),
                    ("hard_stress", DRConfig.eval_hard_stress()),
                ):
                    sm, rm = evaluate_policy_on_seeds(
                        model=model, environment=environment, seeds=seeds, mode_name=mname, dr_config=drc
                    )
                    summaries[mname] = sm
                    all_rows.extend(rm)
            if 3 in gate_set:
                s3, r3 = evaluate_policy_on_seeds(
                    model=model,
                    environment=environment,
                    seeds=GATE3_SEEDS,
                    mode_name="gate3_recovery",
                    dr_config=DRConfig.clean(),
                    empty_grip_disp_m=0.015,
                )
                summaries["gate3_recovery"] = s3
                all_rows.extend(r3)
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
                sm, rm = evaluate_policy_on_seeds(
                    model=model, environment=environment, seeds=seeds, mode_name=mname, dr_config=drc
                )
                summaries[mname] = sm
                all_rows.extend(rm)

        print(f"Policy: {policy_path}")
        print_summary(summaries)
        out_subdir = "evaluation_official" if args.official_seeds else "evaluation_final"
        write_evaluation(summaries, all_rows, run_directory / out_subdir)
    finally:
        environment.close()


if __name__ == "__main__":
    main()
