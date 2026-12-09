"""Rank a teacher run's checkpoints on many more episodes than the 30-episode validation.

Each checkpoint runs deterministic episodes from the ready pose on selection seeds (default 1000-1099; not the
DEV seeds 100-129 that validation used, and never the sealed 0-9), once without and once with latency. Results go
to <run>/evaluations/rank_checkpoints.csv, one row per checkpoint; a rerun skips checkpoints already in the file,
so it can be stopped and resumed. The table at the end smooths over neighbouring checkpoints so a single lucky
checkpoint does not win.

    PYTHONPATH=. python -m pure_rl.rank_checkpoints --run teacher_pbt3_s20060 --config pure_rl/config_pbt3.yaml \
        --from-steps 1500000 --wait
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

from .env import DRConfig, OFFICIAL_SEED_RANGE, PureRLPickPlace20HzEnv
from .evaluate import DEV_SEEDS, EvalWorkerPool, evaluate_policy_on_seeds, load_policy_cpu, resolve_run_directory

FIELDS = ["steps", "checkpoint", "episodes",
          "clean_success", "latency_success", "worst_success",
          "clean_floor", "latency_floor", "clean_collision", "latency_collision",
          "clean_out", "latency_out", "clean_time_s", "latency_time_s", "seconds"]
CKPT_RE = re.compile(r"_(\d+)_steps\.zip$")


def checkpoints(run_dir: Path, from_steps: int) -> list[tuple[int, Path]]:
    found = []
    for p in (run_dir / "checkpoints").glob("*_steps.zip"):
        m = CKPT_RE.search(p.name)
        if m and int(m.group(1)) >= from_steps:
            found.append((int(m.group(1)), p))
    return sorted(found)


def read_done(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with path.open() as f:
        return {int(r["steps"]): r for r in csv.DictReader(f)}


def evaluate_checkpoint(env, pool, ckpt: Path, seeds: list[int], workers: int) -> dict:
    model = load_policy_cpu(ckpt, env)  # also checks the environment version
    out: dict = {}
    t0 = time.time()
    for name, dr in (("clean", DRConfig.clean()), ("latency", DRConfig.latency())):
        summary, rows = evaluate_policy_on_seeds(model=model, environment=env, seeds=seeds, mode_name=name,
                                                 dr_config=dr, eval_workers=workers, eval_pool=pool,
                                                 policy_path=ckpt, obs_mode=env.obs_mode)
        out[f"{name}_success"] = summary["success_rate"]
        out[f"{name}_floor"] = summary["robot_floor_rate"]
        out[f"{name}_collision"] = summary["collision_rate"]
        out[f"{name}_out"] = sum(r["failure_reason"] == "out_of_workspace" for r in rows) / len(rows)
        out[f"{name}_time_s"] = summary["mean_success_time_s"]
    out["worst_success"] = min(out["clean_success"], out["latency_success"])
    out["seconds"] = round(time.time() - t0, 1)
    return out


def report(done: dict[int, dict], window: int) -> None:
    steps = sorted(done)
    if not steps:
        print("No results yet.")
        return
    worst = np.array([float(done[s]["worst_success"]) for s in steps])
    smooth = np.array([worst[max(0, i - window): i + window + 1].mean() for i in range(len(steps))])
    print(f"\n{'steps':>9} {'clean':>6} {'latency':>7} {'worst':>6} {'smooth':>6} {'floor':>6} {'out':>5} {'time_s':>6}")
    for i, s in enumerate(steps):
        r = done[s]
        floor = max(float(r["clean_floor"]), float(r["latency_floor"]))
        out = max(float(r["clean_out"]), float(r["latency_out"]))
        print(f"{s:>9} {float(r['clean_success']):6.2f} {float(r['latency_success']):7.2f} {worst[i]:6.2f} "
              f"{smooth[i]:6.2f} {floor:6.2f} {out:5.2f} {float(r['clean_time_s']):6.1f}")
    # Highest smoothed worst-case success; ties go to less floor contact, then to the later checkpoint.
    best = max(range(len(steps)), key=lambda i: (round(smooth[i], 3), round(worst[i], 3),
                                                 -max(float(done[steps[i]]["clean_floor"]),
                                                      float(done[steps[i]]["latency_floor"])), steps[i]))
    print(f"\nRecommended: {done[steps[best]]['checkpoint']} (worst-mode success {worst[best]:.2f}, "
          f"smoothed over +-{window} checkpoints {smooth[best]:.2f})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run name under outputs/ (or a run directory)")
    ap.add_argument("--config", required=True, help="the config the run was trained with")
    ap.add_argument("--obs-mode", default="privileged", choices=("privileged", "actor"))
    ap.add_argument("--from-steps", type=int, default=0, help="only checkpoints at or after this step")
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--window", type=int, default=1, help="neighbouring checkpoints on each side for smoothing")
    ap.add_argument("--wait", action="store_true", help="wait until the run has written policy_final.zip")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run) if Path(args.run).is_dir() else resolve_run_directory(args.run)
    out_csv = run_dir / "evaluations" / "rank_checkpoints.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    if set(seeds) & set(range(*OFFICIAL_SEED_RANGE)):
        ap.error("selection seeds must not include the sealed official seeds 0-9")
    if set(seeds) & set(DEV_SEEDS):
        print("Note: the selection seeds overlap the DEV seeds used by validation.")

    if args.report_only:
        report(read_done(out_csv), args.window)
        return 0
    if args.wait:
        while not (run_dir / "policy_final.zip").exists():
            print(f"{time.strftime('%H:%M:%S')} waiting for {run_dir / 'policy_final.zip'}", flush=True)
            time.sleep(300)

    env = PureRLPickPlace20HzEnv(config_path=args.config, eval_mode=True, obs_mode=args.obs_mode)
    pool = EvalWorkerPool(n_workers=args.workers, config_path=args.config, eval_mode=True, obs_mode=args.obs_mode)
    done = read_done(out_csv)
    try:
        for steps, ckpt in checkpoints(run_dir, args.from_steps):
            if steps in done:
                continue
            row = {"steps": steps, "checkpoint": ckpt.name, "episodes": len(seeds),
                   **evaluate_checkpoint(env, pool, ckpt, seeds, args.workers)}
            new = not out_csv.exists()
            with out_csv.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: row[k] for k in FIELDS})
            done[steps] = {k: str(v) for k, v in row.items()}
            print(f"{time.strftime('%H:%M:%S')} {ckpt.name}: clean {row['clean_success']:.2f} "
                  f"latency {row['latency_success']:.2f} floor {max(row['clean_floor'], row['latency_floor']):.2f} "
                  f"({row['seconds']}s)", flush=True)
    finally:
        pool.close()
        env.close()
    report(done, args.window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
