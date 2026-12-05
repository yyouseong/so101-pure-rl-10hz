"""Forced close-and-lift probe (diagnosis only; docs/NEXT_RUN.md, hs3 3M diagnosis).

From the first stage-2 step + 3 of a deterministic rollout from the ready pose, the gripper command
is forced to -1 (the policy keeps the other dimensions) until both jaws touch the cube (at most 8
steps). Then either
  lift:   gripper 0 and z +1 for 25 steps (policy xy and wrist), or
  policy: the policy alone for 40 steps.
Records the contact, how long both jaws stay on the cube, the PDF lift and the cube bottom height.
Nothing here is used in training.

    PYTHONPATH=. python -m pure_rl.probe_close_lift --policy outputs/RUN/policy_final.zip --out outputs/diag_hs3/probe_RUN.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .env import DRConfig, PureRLPickPlace20HzEnv

CLOSE_MAX_STEPS = 8
LIFT_STEPS = 25
POLICY_STEPS = 40


def _gap_and_height_mm(env: PureRLPickPlace20HzEnv) -> tuple[float, float]:
    gap = float(np.linalg.norm(env._gripperframe() - env._moving_fingertip()))
    return 1000 * gap, 1000 * float(env.mon.cube_bottom_above_surface(env.data))


def run(env: PureRLPickPlace20HzEnv, model: SAC, seed: int, mode: str) -> dict | None:
    obs, _ = env.reset(seed=seed)
    phase, t2, k, log, info = "policy", None, 0, [], {}
    for t in range(env.max_steps):
        a, _ = model.predict(obs, deterministic=True)
        a = np.array(a, dtype=float)
        if phase == "close":
            a[5] = -1.0
        elif phase == "after" and mode == "lift":
            a[5], a[2] = 0.0, 1.0
        obs, _, terminated, truncated, info = env.step(a)
        gap, h = _gap_and_height_mm(env)
        log.append({"phase": phase, "both": bool(info["both_jaws"]), "lifted": bool(info["has_lifted"]),
                    "stage": int(info["stage_idx"]), "gap": gap, "h": h, "grip": float(a[5]), "z": float(a[2])})
        if phase == "policy" and info["stage_idx"] >= 2:
            t2 = t if t2 is None else t2
            if t >= t2 + 3:
                phase, k = "close", 0
        elif phase == "close":
            k += 1
            if info["both_jaws"] or k >= CLOSE_MAX_STEPS:
                phase, k = "after", 0
        elif phase == "after":
            k += 1
            if k >= (LIFT_STEPS if mode == "lift" else POLICY_STEPS):
                break
        if terminated or truncated:
            break
    close = [x for x in log if x["phase"] == "close"]
    after = [x for x in log if x["phase"] == "after"]
    if not close:
        return None
    return {
        "seed": seed, "close_steps": len(close), "close_both": close[-1]["both"], "gap_at_contact_mm": close[-1]["gap"],
        "after_both_frac": float(np.mean([x["both"] for x in after])) if after else None,
        "both_lost_step": next((i for i, x in enumerate(after) if not x["both"]), None),
        "lift": any(x["lifted"] for x in after), "max_cube_bottom_mm": max((x["h"] for x in after), default=0.0),
        "final_cube_bottom_mm": after[-1]["h"] if after else None,
        "max_stage": max((x["stage"] for x in after), default=None),
        "mean_grip_cmd": float(np.mean([x["grip"] for x in after])) if after else None,
        "mean_z_cmd": float(np.mean([x["z"] for x in after])) if after else None,
        "end": info.get("failure_reason") or "ok",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True)
    parser.add_argument("--config", default="pure_rl/config_hs3.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", default=list(range(100, 130)))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = SAC.load(args.policy, device="cpu")
    env = PureRLPickPlace20HzEnv(config_path=args.config, dr_config=DRConfig.clean(), obs_mode="privileged", eval_mode=True)
    try:
        results = {m: [r for r in (run(env, model, s, m) for s in args.seeds) if r] for m in ("lift", "policy")}
    finally:
        env.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"policy": args.policy, **results}, indent=1, default=float), encoding="utf-8")
    for mode, rows in results.items():
        c = [r for r in rows if r["close_both"]]
        if not c:
            print(f"[{mode}] n={len(rows)} contact=0")
            continue
        print(f"[{mode}] n={len(rows)} contact={len(c)} gap@contact={np.mean([r['gap_at_contact_mm'] for r in c]):.1f}mm "
              f"keep_both={np.mean([r['after_both_frac'] for r in c]):.2f} lift={sum(r['lift'] for r in c)} "
              f"max_h={np.mean([r['max_cube_bottom_mm'] for r in c]):.1f}mm (best {max(r['max_cube_bottom_mm'] for r in c):.1f}) "
              f">=40mm={sum(r['max_cube_bottom_mm'] >= 40 for r in c)} grip={np.mean([r['mean_grip_cmd'] for r in c]):.2f} "
              f"z={np.mean([r['mean_z_cmd'] for r in c]):.2f} end={dict(Counter(r['end'] for r in rows))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
