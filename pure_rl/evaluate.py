"""Evaluate a trained 10 Hz pure-RL SAC policy (Week 11 evaluate.py equivalent + Gate 0..5)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    if saved_ver != environment.environment_version:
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
    step_callback: Optional[Callable[[int, int, Optional[np.ndarray], Dict[str, Any]], None]] = None,
    episode_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run deterministic episodes on ``seeds`` (100% ``ready`` start) and return ``(summary, rows)``.

    ``step_callback(trial_index, seed, action_or_None, info)`` is called after reset (action None)
    and after every step (used by the MP4 recorder); ``episode_callback(row)`` after each episode.
    """
    environment.set_dr_config(dr_config)
    rows: List[Dict[str, Any]] = []
    for trial_index, seed in enumerate(seeds):
        obs, info = environment.reset(seed=int(seed), options={"reset_stage": "ready"})
        if step_callback is not None:
            step_callback(trial_index, int(seed), None, info)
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
            if step_callback is not None:
                step_callback(trial_index, int(seed), action, info)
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
        if episode_callback is not None:
            episode_callback(rows[-1])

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
    """One line per mode; metrics a mode did not measure (e.g. loopback yaw) are omitted."""
    fmt = (
        ("success_rule_rate", lambda v: f"rule={100.0 * v:5.1f}%"),
        ("collision_rate", lambda v: f"col={100.0 * v:4.1f}%"),
        ("mean_margin_mm", lambda v: f"margin={v:+5.2f}mm"),
        ("min_margin_mm", lambda v: f"(min {v:+5.2f})"),
        ("mean_yaw_dev_deg", lambda v: f"yaw={v:4.1f}°"),
        ("mean_max_stage", lambda v: f"stage={v:.2f}"),
        ("lift_rate", lambda v: f"lift={100.0 * v:4.1f}%"),
        ("mean_rms_da", lambda v: f"rms_da={v:.3f}"),
    )
    for mode, s in summaries.items():
        parts = [f"success={100.0 * s['success_rate']:5.1f}% ({s['successes']}/{s['episodes']})"]
        parts += [f(s[k]) for k, f in fmt if k in s]
        print(f"{mode:14s}: " + ", ".join(parts))


def write_evaluation(
    summaries: Dict[str, Dict[str, Any]],
    rows: List[Dict[str, Any]],
    directory: Path,
    gates: Optional[List[Dict[str, Any]]] = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        fieldnames: List[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with (directory / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if gates is not None:
        (directory / "gates.json").write_text(
            json.dumps(gates, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


class SubmissionRecorder:
    """1.0x MP4 of every evaluated episode (3/4 + top view, Trial/Seed/time/Hold HUD) + summary card."""

    def __init__(self, environment: PureRLPickPlace10HzEnv, path: str | Path, title: str) -> None:
        from .visualization import EpisodeVideoWriter, SceneRenderer

        self.renderer = SceneRenderer(environment)
        self.writer = EpisodeVideoWriter(path)
        self.title = title
        self.rows: List[Dict[str, Any]] = []
        self._size: Optional[Tuple[int, int]] = None

    def on_step(self, trial_index: int, seed: int, action: Optional[np.ndarray], info: Dict[str, Any]) -> None:
        from .visualization import hud_lines, submission_frame

        frame = submission_frame(
            self.renderer,
            hud_lines(trial=trial_index + 1, seed=seed, info=info, action=action, title=self.title),
        )
        self._size = (frame.shape[1], frame.shape[0])
        self.writer.write(frame)

    def on_episode(self, row: Dict[str, Any]) -> None:
        self.rows.append(row)

    def close(self) -> None:
        from .visualization import summary_card

        if self._size is not None:
            self.writer.hold(summary_card(self.rows, self._size, f"{self.title} summary"), 5.0)
        self.writer.close()
        self.renderer.close()
        print(f"Saved MP4: {self.writer.path} ({self.writer.frames} frames @ {self.writer.fps:.0f} fps, 1.0x)")


def main() -> int:
    import torch

    from . import gates as G

    parser = argparse.ArgumentParser(description="Evaluate a Week-11-style pure-RL 10 Hz SAC policy.")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--model", choices=("best", "final", "converged"), default="best")
    parser.add_argument("--mode", choices=("clean", "std_stress", "hard_stress", "dual", "all"), default="all")
    parser.add_argument("--episodes", type=int, default=None, help="First N seeds of DEV_SEEDS")
    parser.add_argument("--official-seeds", action="store_true", help="Unlock sealed Seed 0..9 (final eval only)")
    parser.add_argument("--gates", default=None, help="Comma-separated gates to run, e.g. 0,1,2,3,4 (5 needs --official-seeds)")
    parser.add_argument("--record-mp4", default=None, help="Record evaluated episodes to this MP4 (1.0x, HUD)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    cfg = load_config()
    policy_path = resolve_policy_path(args.run, args.policy, args.model)
    run_directory = policy_path.parent if args.policy else resolve_run_directory(args.run)

    gate_set: set[int] = set()
    if args.gates:
        gate_set = {int(g.strip()) for g in args.gates.split(",") if g.strip()}
        if not gate_set <= {0, 1, 2, 3, 4, 5}:
            parser.error("--gates accepts 0..5")
        if 5 in gate_set and not args.official_seeds:
            parser.error("Gate 5 opens the sealed Seed 0..9: add --official-seeds explicitly")
        if args.official_seeds and gate_set - {5}:
            parser.error("--official-seeds may only be combined with Gate 5")

    if args.official_seeds:
        seeds = list(OFFICIAL_SEEDS)
    else:
        lo, hi = cfg["evaluation"]["dev_seeds"]
        seeds = list(range(int(lo), int(hi)))
        if args.episodes is not None:
            seeds = seeds[: int(args.episodes)]
        assert all(s >= 100 for s in seeds), "Official Seed 0..9 require --official-seeds"

    environment = PureRLPickPlace10HzEnv(eval_mode=True, allow_official_seeds=bool(args.official_seeds))
    recorder: Optional[SubmissionRecorder] = None
    gate_results: List[Any] = []
    try:
        model = load_policy_cpu(policy_path, environment)
        summaries: Dict[str, Dict[str, Any]] = {}
        all_rows: List[Dict[str, Any]] = []
        run_dev_gates = bool(gate_set) and not args.official_seeds
        if args.record_mp4 and run_dev_gates:
            # Do not even open the writer: it would otherwise leave an empty 0-frame MP4 behind.
            print("Note: --record-mp4 is ignored for Gates 0..4 (use it with a --mode run or --official-seeds).")
        elif args.record_mp4:
            title = "Official Seed 0-9 (Clean)" if args.official_seeds else f"DEV seeds {seeds[0]}-{seeds[-1]}"
            recorder = SubmissionRecorder(environment, args.record_mp4, title)
        rec_kwargs: Dict[str, Any] = (
            {"step_callback": recorder.on_step, "episode_callback": recorder.on_episode} if recorder else {}
        )

        if run_dev_gates:
            clean_summary: Optional[Dict[str, Any]] = None
            if 0 in gate_set:
                gate_results.append(G.gate0_authenticity(environment, seeds, evaluate_policy_on_seeds))
            if 1 in gate_set:
                gate_results.append(G.gate1_portability(policy_path, environment))
            if 2 in gate_set:
                g2, s2, r2 = G.gate2_performance(model, environment, seeds, evaluate_policy_on_seeds)
                gate_results.append(g2)
                summaries.update(s2)
                all_rows.extend(r2)
                clean_summary = s2["clean"]
            if 3 in gate_set:
                g3, s3, r3 = G.gate3_recovery(model, environment, evaluate_policy_on_seeds)
                gate_results.append(g3)
                summaries["gate3_recovery"] = s3
                all_rows.extend(r3)
            if 4 in gate_set:
                g4, s4, r4 = G.gate4_loopback(model, environment, seeds, evaluate_policy_on_seeds, clean_summary)
                gate_results.append(g4)
                summaries.update(s4)
                all_rows.extend(r4)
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
                    model=model, environment=environment, seeds=seeds, mode_name=mname, dr_config=drc, **rec_kwargs
                )
                summaries[mname] = sm
                all_rows.extend(rm)
            if args.official_seeds:
                gate_results.append(G.gate5_official(summaries["official_clean"], all_rows))

        print(f"Policy: {policy_path}")
        print_summary(summaries)
        G.print_gate_report(gate_results)
        out_subdir = "evaluation_official" if args.official_seeds else "evaluation_final"
        write_evaluation(
            summaries,
            all_rows,
            run_directory / out_subdir,
            gates=[g.to_dict() for g in gate_results] if gate_results else None,
        )
    finally:
        if recorder is not None:
            recorder.close()
        environment.close()
    return 0 if all(g.passed is True for g in gate_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
