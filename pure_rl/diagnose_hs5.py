"""hs5 diagnosis (metrics only; docs/NEXT_RUN.md, hs5 3M diagnosis): the pre-lift stage-3 segments.

hs5 starts stage 3 when both jaws touch the cube in stage 2, before the PDF lift. For a saved policy,
DEV seeds from the ready pose (deterministic or stochastic actions), this records every pre-lift
stage-3 segment: its length, the gripper and z commands during it, the gripper command on the step
before (entry) and after (exit), the jaw gap, the cube bottom height, and the stage it falls back to.
The critic is probed on the first three steps of each segment with only the gripper or the z command
replaced. Nothing here changes the reward, the judge or the policy.

    PYTHONPATH=. python -m pure_rl.diagnose_hs5 --policy outputs/RUN/policy_final.zip --out outputs/diag_hs5/RUN_det.json
    PYTHONPATH=. python -m pure_rl.diagnose_hs5 --policy outputs/RUN/policy_final.zip --stochastic --out outputs/diag_hs5/RUN_stoch.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .diagnose_hs3 import make_env, q_values, snap, summarize_episode

CFG = "pure_rl/config_hs5.yaml"
GRIPS = (-1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0)
ZS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def rollout(env, model, seed: int, deterministic: bool):
    obs, _ = env.reset(seed=seed)
    rec, t2, info = [], None, {}
    for t in range(env.max_steps):
        a, _ = model.predict(obs, deterministic=deterministic)
        a = np.array(a, dtype=float)
        obs_prev = obs
        obs, r, terminated, truncated, info = env.step(a)
        stage = int(info["stage_idx"])
        if stage >= 2 and t2 is None:
            t2 = t
        rec.append({"t": t, "a": a, "obs": obs_prev, "stage": stage, "both": bool(info["both_jaws"]),
                    "fixed": bool(info["fixed_jaw_contact"]), "moving": bool(info["moving_jaw_contact"]),
                    "lifted": bool(info["has_lifted"]), "ik": bool(info["ik_rejected"]),
                    "col": bool(info["collision_rejected"]), "terms": dict(info["potential_terms"]), "r": r,
                    **snap(env)})
        if terminated or truncated:
            break
    return rec, info, t2


def prelift_segments(rec: list[dict], seed: int) -> list[dict]:
    """Runs of stage >= 3 that start in stage 3 before the PDF lift."""
    segs, i = [], 0
    while i < len(rec):
        if rec[i]["stage"] == 3 and not rec[i]["lifted"]:
            j = i
            while j < len(rec) and rec[j]["stage"] >= 3:
                j += 1
            seg, nxt = rec[i:j], (rec[j] if j < len(rec) else None)
            segs.append({
                "seed": seed, "start": i, "len": len(seg),
                "grip_cmd": [float(x["a"][5]) for x in seg], "z_cmd": [float(x["a"][2]) for x in seg],
                "entry_grip_cmd": float(rec[i - 1]["a"][5]) if i > 0 else None,
                "gap_mm": [x["gap_mm"] for x in seg], "cube_bottom_mm": [x["cube_bottom_mm"] for x in seg],
                "lifted": any(x["lifted"] for x in seg), "max_stage": max(x["stage"] for x in seg),
                "next_stage": None if nxt is None else nxt["stage"],
                "next_grip_cmd": None if nxt is None else float(nxt["a"][5]),
                "next_gap_mm": None if nxt is None else nxt["gap_mm"],
                "_probe": seg[:3],
            })
            i = j
        else:
            i += 1
    return segs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True)
    parser.add_argument("--config", default=CFG)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(range(100, 130)))
    parser.add_argument("--stochastic", action="store_true", help="sample actions (default: deterministic)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = SAC.load(args.policy, device="cpu")
    env = make_env(args.config)
    rows, segs, qg, qz = [], [], [], []
    try:
        for seed in args.seeds:
            rec, info, t2 = rollout(env, model, seed, deterministic=not args.stochastic)
            rows.append({"seed": seed, **summarize_episode(rec, info, t2)})
            for s in prelift_segments(rec, seed):
                for x in s.pop("_probe"):
                    b = x["a"].copy()
                    qg.append(q_values(model, x["obs"], [np.r_[b[:5], g] for g in GRIPS]))
                    qz.append(q_values(model, x["obs"], [np.r_[b[:2], z, b[3:]] for z in ZS]))
                segs.append(s)
    finally:
        env.close()
    summary = {"policy": args.policy, "deterministic": not args.stochastic, "episodes": len(rows),
               "ends": dict(Counter(r["end"] for r in rows)), "lift_episodes": sum(r["lift"] for r in rows),
               "mean_max_cube_bottom_mm": float(np.mean([r["max_cube_bottom_mm"] for r in rows])),
               "stage_steps": {str(k): v for k, v in sorted(sum((Counter(r["stage_steps"]) for r in rows), Counter()).items())},
               "prelift_segments": len(segs)}
    if segs:
        g = np.concatenate([s["grip_cmd"] for s in segs])
        z = np.concatenate([s["z_cmd"] for s in segs])
        summary.update({
            "segment_len": dict(Counter(min(s["len"], 10) for s in segs)),
            "grip_cmd_mean": float(g.mean()), "grip_still_frac": float(np.mean(np.abs(g) < 0.05)),
            "grip_open_frac": float(np.mean(g > 0.1)), "grip_squeeze_frac": float(np.mean(g < -0.1)),
            "z_cmd_mean": float(z.mean()), "z_up_frac": float(np.mean(z > 0)),
            "entry_grip_cmd_mean": float(np.mean([s["entry_grip_cmd"] for s in segs if s["entry_grip_cmd"] is not None])),
            "next_stage": {str(k): v for k, v in Counter(s["next_stage"] for s in segs).items()},
            "segments_lifted": sum(s["lifted"] for s in segs),
            "max_cube_bottom_mm": float(max(max(s["cube_bottom_mm"]) for s in segs)),
            "segments_stage4": sum(s["max_stage"] >= 4 for s in segs),
            "q_vs_grip": dict(zip(map(str, GRIPS), np.round(np.mean(qg, 0), 3).tolist())),
            "q_vs_z": dict(zip(map(str, ZS), np.round(np.mean(qz, 0), 3).tolist())),
        })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows, "segments": segs}, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
