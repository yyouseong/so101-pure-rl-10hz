"""hs7 diagnosis (metrics only; docs/NEXT_RUN.md, hs7 3M diagnosis): where the floor contact ends the episode.

hs7 teachers grasp and lift on almost every DEV seed but almost every episode ends with the robot on the
floor (board). For a saved policy, DEV seeds deterministic from the ready pose, this records the stage
timeline, and at the floor-contact step: the stage and the best stage so far, which robot geoms touch
the floor (at the end of the step), the cube bottom height, the cube-to-target xy error, the jaw site
heights over the board, the grasp depth (cube bottom minus lowest jaw site while carried), the gripper
and z commands of the last steps, and the step reward. With --probe-place it also runs, from the first stage-5 step, a fixed placing
sequence in place of the policy (diagnosis only, never used in training): xy toward the target, z down
once over it until the cube rests, open (optionally while rising), then up. Nothing here changes the reward, the judge or the policy.

    PYTHONPATH=. python -m pure_rl.diagnose_hs7 --policy outputs/RUN/policy_final.zip --out outputs/diag_hs7/RUN.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import SAC

from .diagnose_hs3 import make_env
from .kinematics import TARGET_XY

from .action import ACTION_SCALE_XYZ_M

CFG = "pure_rl/config_hs7.yaml"
TAIL = 5  # steps before the floor contact to report


def floor_geoms(env) -> list[str]:
    mon, d, m = env.mon, env.data, env.model
    out = set()
    for i in range(int(d.ncon)):
        g0, g1 = int(d.contact.geom[i][0]), int(d.contact.geom[i][1])
        for a, b in ((g0, g1), (g1, g0)):
            if b == mon.floor_gid and mon.is_robot[a]:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a) or f"geom{a}"
                body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[a])) or "?"
                out.add(f"{body}/{name}")
    return sorted(out)


def snap7(env) -> dict:
    bt = env._step_contacts.board_top
    cube = env._cube_pos()
    tcp, tip = env._gripperframe(), env._moving_fingertip()
    return {
        "cube_bottom_mm": 1000 * float(env.mon.cube_bottom_above_surface(env.data)),
        "target_err_mm": 1000 * float(np.linalg.norm(cube[:2] - TARGET_XY)),
        "tcp_h_mm": 1000 * float(tcp[2] - bt), "tip_h_mm": 1000 * float(tip[2] - bt),
        "gap_mm": 1000 * float(np.linalg.norm(tcp - tip)),
        "grip": float(env.data.qpos[env.action_interface.qadr[-1]]),
    }


def rollout(env, model, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    rec, info = [], {}
    for t in range(env.max_steps):
        a, _ = model.predict(obs, deterministic=True)
        a = np.array(a, dtype=float)
        obs, r, terminated, truncated, info = env.step(a)
        x = {"t": t, "a": a.tolist(), "r": float(r), "stage": int(info["stage_idx"]),
             "both": bool(info["both_jaws"]), "lifted": bool(info["has_lifted"]),
             "resting_inside": bool(info["resting_inside"]), "released": bool(info["fully_released"]),
             "floor": bool(info["any_robot_floor"]), **snap7(env)}
        if x["floor"]:
            x["floor_geoms"] = floor_geoms(env)
        rec.append(x)
        if terminated or truncated:
            break
    stages = [x["stage"] for x in rec]
    carried = [x for x in rec if x["both"] and x["lifted"]]
    end = info.get("failure_reason") or ("success" if info.get("is_success") else "timeout")
    row = {
        "seed": seed, "len": len(rec), "end": end, "max_stage": max(stages),
        "stage_steps": dict(sorted(Counter(stages).items())),
        "first_step": {str(s): next(x["t"] for x in rec if x["stage"] >= s) for s in sorted(set(stages))},
        "return": float(sum(x["r"] for x in rec)),
        "max_cube_bottom_mm": max(x["cube_bottom_mm"] for x in rec),
        "min_target_err_carried_mm": min((x["target_err_mm"] for x in carried), default=None),
        # Lowest jaw site below the cube bottom while carried (positive: a jaw reaches below the cube).
        "grasp_depth_mm": (float(np.median([x["cube_bottom_mm"] - min(x["tcp_h_mm"], x["tip_h_mm"]) for x in carried]))
                           if carried else None),
    }
    fl = next((i for i, x in enumerate(rec) if x["floor"]), None)
    if fl is not None:
        f = rec[fl]
        row["floor"] = {
            "t": f["t"], "stage": f["stage"], "stage_before": rec[fl - 1]["stage"] if fl else None,
            "best_stage": max(stages[: fl + 1]), "geoms": f.get("floor_geoms", []),
            "cube_bottom_mm": f["cube_bottom_mm"], "target_err_mm": f["target_err_mm"],
            "tcp_h_mm": f["tcp_h_mm"], "tip_h_mm": f["tip_h_mm"], "gap_mm": f["gap_mm"],
            "both": f["both"], "lifted": f["lifted"], "resting_inside": f["resting_inside"],
            "tail": [{k: x[k] for k in ("t", "stage", "r", "cube_bottom_mm", "target_err_mm", "tcp_h_mm",
                                        "tip_h_mm", "gap_mm", "both")} | {"z_cmd": x["a"][2], "grip_cmd": x["a"][5]}
                     for x in rec[max(0, fl - TAIL): fl + 1]],
        }
    return row


def probe_place(env, model, seed: int, z_down: float = 0.5, open_steps: int = 6, open_z: float = 0.0,
                from_stage: int = 5) -> dict | None:
    """Policy until the first step in stage >= from_stage, then: xy to the target, z down (once within 10 mm
    of the target) until the cube bottom is
    within 1 mm of the board, gripper +1 (and z open_z) for open_steps, then z +1 (gripper +1) until the end."""
    obs, _ = env.reset(seed=seed)
    phase, k, t5, info, rec = "policy", 0, None, {}, []
    for t in range(env.max_steps):
        a, _ = model.predict(obs, deterministic=True)
        a = np.array(a, dtype=float)
        if phase != "policy":
            cube = env._cube_pos()
            a[:2] = np.clip((TARGET_XY - cube[:2]) / ACTION_SCALE_XYZ_M[:2], -1, 1)
            a[3:5] = 0.0
            if phase == "lower":  # hold the height until the cube is within 10 mm of the target (xy)
                a[2] = -z_down if np.linalg.norm(TARGET_XY - cube[:2]) <= 0.010 else 0.0
                a[5] = 0.0
            elif phase == "open":
                a[:2], a[2], a[5] = 0.0, open_z, 1.0
            else:  # retreat
                a[:2], a[2], a[5] = 0.0, 1.0, 1.0
        obs, r, terminated, truncated, info = env.step(a)
        s = snap7(env)
        rec.append({"phase": phase, "stage": int(info["stage_idx"]), "r": float(r), **s})
        if phase == "policy" and info["stage_idx"] >= from_stage:
            phase, t5 = "lower", t
        elif phase == "lower" and s["cube_bottom_mm"] <= 1.0:
            phase, k = "open", 0
        elif phase == "open":
            k += 1
            if k >= open_steps:
                phase = "retreat"
        if terminated or truncated:
            break
    if t5 is None:
        return None
    end = info.get("failure_reason") or ("success" if info.get("is_success") else "timeout")
    after = rec[t5 + 1:]
    return {"seed": seed, "t5": t5, "end": end, "success": bool(info.get("is_success")),
            "len": len(rec), "max_stage_after": max((x["stage"] for x in after), default=None),
            "target_err_at_t5_mm": rec[t5]["target_err_mm"], "cube_bottom_at_t5_mm": rec[t5]["cube_bottom_mm"],
            "target_err_final_mm": rec[-1]["target_err_mm"], "hold_steps": int(info.get("hold_steps", 0)),
            "return_after_t5": float(sum(x["r"] for x in after))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True)
    parser.add_argument("--config", default=CFG)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(range(100, 130)))
    parser.add_argument("--out", required=True)
    parser.add_argument("--probe-place", action="store_true", help="also run the fixed placing sequence")
    parser.add_argument("--probe-stage", type=int, default=5, help="placing sequence starts at the first step in this stage")
    parser.add_argument("--open-z", type=float, default=0.0, help="z command while the gripper opens in the placing sequence")
    parser.add_argument("--no-rollout", action="store_true", help="only the placing sequence")
    args = parser.parse_args()
    model = SAC.load(args.policy, device="cpu")
    env = make_env(args.config)
    try:
        rows = [] if args.no_rollout else [rollout(env, model, s) for s in args.seeds]
        probes = [p for p in (probe_place(env, model, s, open_z=args.open_z, from_stage=args.probe_stage) for s in args.seeds)
                  if p] if args.probe_place else []
    finally:
        env.close()
    fl = [r["floor"] for r in rows if "floor" in r]

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    summary = {
        "policy": args.policy, "episodes": len(rows), "ends": dict(Counter(r["end"] for r in rows)),
        "max_stage": dict(sorted(Counter(r["max_stage"] for r in rows).items())),
        "median_len": med([r["len"] for r in rows]), "median_return": med([r["return"] for r in rows]),
        "median_grasp_depth_mm": med([r["grasp_depth_mm"] for r in rows]),
        "median_min_target_err_carried_mm": med([r["min_target_err_carried_mm"] for r in rows]),
        "floor_episodes": len(fl),
        "floor_stage": dict(sorted(Counter(f["stage"] for f in fl).items())),
        "floor_best_stage": dict(sorted(Counter(f["best_stage"] for f in fl).items())),
        "floor_geoms": dict(Counter(g for f in fl for g in (f["geoms"] or ["(substep only)"]))),
        "floor_median": {k: med([f[k] for f in fl]) for k in ("t", "cube_bottom_mm", "target_err_mm", "tcp_h_mm", "tip_h_mm", "gap_mm")},
        "floor_both_frac": float(np.mean([f["both"] for f in fl])) if fl else None,
        "floor_resting_inside": sum(f["resting_inside"] for f in fl),
    }
    if probes:
        summary["probe_place"] = {
            "from_stage": args.probe_stage, "open_z": args.open_z, "n": len(probes), "ends": dict(Counter(p["end"] for p in probes)), "success": sum(p["success"] for p in probes),
            "median_target_err_at_t5_mm": med([p["target_err_at_t5_mm"] for p in probes]),
            "median_cube_bottom_at_t5_mm": med([p["cube_bottom_at_t5_mm"] for p in probes]),
            "median_target_err_final_mm": med([p["target_err_final_mm"] for p in probes]),
            "max_stage_after": dict(sorted(Counter(p["max_stage_after"] for p in probes).items())),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows, "probe_place": probes}, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
