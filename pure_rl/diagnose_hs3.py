"""hs3 diagnosis (metrics only; docs/NEXT_RUN.md, hs3 3M diagnosis): why stage 2 (close) does not become a grasp and a lift.

Per policy, DEV seeds deterministic from the ready pose:
 A. natural rollout: time per stage, stage-2 behaviour (gripper command, grip angle, jaw gap,
    contacts, z command, progress terms), lift / max cube height, end reason.
 B. critic probe on stage-2 states: Q(s, a) with only the gripper command or only the z command
    replaced.
 C. forced probes from the first stage-2 step + 3 (diagnosis only, never used in training):
    C1 gripper -1 (close) for 6 steps, policy otherwise -> contacts; then policy alone 40 steps.
    C2 after C1, gripper 0 and z +1 for 20 steps (policy xy/wrist) -> PDF lift, cube height.
    Six full closing steps squeeze the 25 mm cube out (gap 6-8 mm); pure_rl.probe_close_lift closes
    only until both jaws touch.

    PYTHONPATH=. python -m pure_rl.diagnose_hs3 --policy outputs/RUN/policy_final.zip --out outputs/diag_hs3/RUN.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .env import DRConfig, PureRLPickPlace20HzEnv

CFG = "pure_rl/config_hs3.yaml"


def make_env(config: str = CFG):
    return PureRLPickPlace20HzEnv(config_path=config, dr_config=DRConfig.clean(), obs_mode="privileged", eval_mode=True)


def snap(env):
    mon = env.mon
    bt = env._step_contacts.board_top
    gi = env.action_interface.qadr[-1]
    return {
        "grip": float(env.data.qpos[gi]),
        "gap_mm": 1000 * float(np.linalg.norm(env._gripperframe() - env._moving_fingertip())),
        "tcp_h_mm": 1000 * float(env._gripperframe()[2] - bt),
        "tip_h_mm": 1000 * float(env._moving_fingertip()[2] - bt),
        "cube_bottom_mm": 1000 * float(mon.cube_bottom_above_surface(env.data)),
    }


def q_values(model, obs, actions):
    with torch.no_grad():
        o = torch.as_tensor(np.repeat(obs[None], len(actions), 0), dtype=torch.float32)
        a = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        qs = model.critic(o, a)
        return torch.min(torch.cat(qs, 1), 1).values.numpy()


def rollout(env, model, seed, force=None, max_steps=None):
    """force(t, t2, a) -> a: t is the step, t2 the first stage-2 step (or None)."""
    obs, _ = env.reset(seed=seed)
    rec = []
    t2 = None
    info = {}
    for t in range(max_steps or env.max_steps):
        a, _ = model.predict(obs, deterministic=True)
        a = np.array(a, dtype=float)
        if force is not None:
            a = force(t, t2, a)
        obs_prev = obs
        obs, r, term, trunc, info = env.step(a)
        s = snap(env)
        st = int(info["stage_idx"])
        if st >= 2 and t2 is None:
            t2 = t
        rec.append({"t": t, "a": a, "obs": obs_prev, "stage": st, "both": bool(info["both_jaws"]),
                    "fixed": bool(info["fixed_jaw_contact"]), "moving": bool(info["moving_jaw_contact"]),
                    "lifted": bool(info["has_lifted"]), "ik": bool(info["ik_rejected"]),
                    "col": bool(info["collision_rejected"]), "terms": dict(info["potential_terms"]), "r": r, **s})
        if term or trunc:
            break
    return rec, info, t2


def summarize_episode(rec, info, t2):
    stages = Counter(x["stage"] for x in rec)
    s2 = [x for x in rec if x["stage"] == 2]
    out = {"len": len(rec), "end": info.get("failure_reason") or ("success" if info.get("is_success") else "timeout"),
           "stage_steps": dict(sorted(stages.items())), "t_stage2": t2,
           "ever_both": any(x["both"] for x in rec), "lift": any(x["lifted"] for x in rec),
           "max_cube_bottom_mm": max(x["cube_bottom_mm"] for x in rec)}
    if s2:
        A = np.array([x["a"] for x in s2])
        out.update({
            "s2_steps": len(s2),
            "s2_grip_cmd_mean": float(A[:, 5].mean()), "s2_grip_cmd_absmean": float(np.abs(A[:, 5]).mean()),
            "s2_z_cmd_mean": float(A[:, 2].mean()),
            "s2_grip_rad_mean": float(np.mean([x["grip"] for x in s2])),
            "s2_gap_mm_mean": float(np.mean([x["gap_mm"] for x in s2])),
            "s2_gap_mm_min": float(np.min([x["gap_mm"] for x in s2])),
            "s2_tcp_h_mm": float(np.mean([x["tcp_h_mm"] for x in s2])),
            "s2_tip_h_mm": float(np.mean([x["tip_h_mm"] for x in s2])),
            "s2_both_frac": float(np.mean([x["both"] for x in s2])),
            "s2_one_jaw_frac": float(np.mean([x["fixed"] != x["moving"] for x in s2])),
            "s2_ik_rej": float(np.mean([x["ik"] for x in s2])), "s2_col_rej": float(np.mean([x["col"] for x in s2])),
            "s2_terms": {k: float(np.mean([x["terms"].get(k, np.nan) for x in s2])) for k in s2[-1]["terms"]},
            "s2_level_r": float(np.mean([x["r"] for x in s2])),
        })
    return out


def critic_probe(model, rec):
    s2 = [x for x in rec if x["stage"] == 2]
    if not s2:
        return None
    pick = s2[:: max(1, len(s2) // 8)][:8]
    grips, zs = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0], [-1.0, -0.5, 0.0, 0.5, 1.0]
    G, Z = [], []
    for x in pick:
        base = x["a"].copy()
        G.append(q_values(model, x["obs"], [np.r_[base[:5], g] for g in grips]))
        Z.append(q_values(model, x["obs"], [np.r_[base[:2], z, base[3:]] for z in zs]))
    G, Z = np.mean(G, 0), np.mean(Z, 0)
    return {"grip": dict(zip(map(str, grips), np.round(G, 3).tolist())),
            "z": dict(zip(map(str, zs), np.round(Z, 3).tolist())),
            "policy_grip_cmd": float(np.mean([x["a"][5] for x in pick]))}


def forced(env, model, seed, t2, mode):
    t0 = t2 + 3
    def f(t, _t2, a):
        if t0 <= t < t0 + 6:
            a[5] = -1.0
        elif mode == "lift" and t0 + 6 <= t < t0 + 26:
            a[5] = 0.0
            a[2] = 1.0
        return a
    rec, info, _ = rollout(env, model, seed, force=f, max_steps=t0 + 46)
    after_close = [x for x in rec if t0 <= x["t"] < t0 + 6]
    tail = [x for x in rec if x["t"] >= t0 + 6]
    return {
        "close_both": any(x["both"] for x in after_close),
        "close_gap_mm_end": after_close[-1]["gap_mm"] if after_close else None,
        "close_stage_end": after_close[-1]["stage"] if after_close else None,
        "tail_both_frac": float(np.mean([x["both"] for x in tail])) if tail else None,
        "tail_grip_cmd_mean": float(np.mean([x["a"][5] for x in tail])) if tail else None,
        "tail_z_cmd_mean": float(np.mean([x["a"][2] for x in tail])) if tail else None,
        "tail_max_stage": max((x["stage"] for x in tail), default=None),
        "lift": any(x["lifted"] for x in rec),
        "max_cube_bottom_mm": max(x["cube_bottom_mm"] for x in rec),
        "end": info.get("failure_reason") or "ok",
        "steps": len(rec),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=list(range(100, 130)))
    p.add_argument("--config", default=CFG)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    model = SAC.load(args.policy, device="cpu")
    env = make_env(args.config)
    rows = []
    for seed in args.seeds:
        rec, info, t2 = rollout(env, model, seed)
        row = {"seed": seed, **summarize_episode(rec, info, t2), "critic": critic_probe(model, rec)}
        if t2 is not None and t2 + 3 < env.max_steps - 50:
            row["force_close_then_policy"] = forced(env, model, seed, t2, "policy")
            row["force_close_then_lift"] = forced(env, model, seed, t2, "lift")
        rows.append(row)
        print(seed, row["end"], row["stage_steps"], "t2", t2, "lift", row["lift"],
              "grip_cmd %.2f gap %.1f" % (row.get("s2_grip_cmd_mean", np.nan), row.get("s2_gap_mm_mean", np.nan)), flush=True)
    env.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"policy": args.policy, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
