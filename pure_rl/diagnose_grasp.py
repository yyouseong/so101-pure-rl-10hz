"""Grasp diagnosis for a saved policy (docs/NEXT_RUN.md, v21 follow-up steps 1 and 3).

Runs a policy deterministically from the PDF ready pose on DEV seeds and records, per episode:
- both-jaw steps, steps with the cube in the jaw wedge at the step end (v20 rule), steps and
  substeps with both jaws on the cube AND the cube in the wedge in the same physics sample (v21
  rule), the steps where the two rules disagree, the longest same-sample run;
- full-step candidates (25 of 25 samples) and whether the restorable step-end pose still passes the
  stage-2 archive check;
- after the first same-sample enclosed grasp: the mean EEF z command, IK / collision rejections,
  the highest gripperframe and cube bottom above the board, and which jaw lost the cube first.

Metrics only: nothing here changes the reward, the judge or the policy.

    PYTHONPATH=. python -m pure_rl.diagnose_grasp --policy outputs/RUN/checkpoints/X.zip --out outputs/diag_RUN
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .action import FRAME_SKIP
from .env import DRConfig, PureRLPickPlace20HzEnv
from .evaluate import DEV_SEEDS
from .observation import PRIVILEGED_OBS_SIZE

MODES = {"clean": DRConfig.clean, "latency": DRConfig.latency}


def diagnose_episode(env: PureRLPickPlace20HzEnv, model: SAC, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    board_top = env._step_contacts.board_top
    row = Counter()
    first_enclosed = first_lift = None
    longest_run = full_run = longest_full_run = 0
    after = {"dz": [], "ik": 0, "col": 0, "tcp_z": [], "cube_bottom": []}
    was_enclosed = False
    release_order = Counter()
    info = {}
    for t in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        same = info["enclosed_grasp_substeps"] > 0
        end = info["step_end_enclosed"]
        row["both_jaw_steps"] += info["both_jaws"]
        row["step_end_enclosed_steps"] += end
        row["same_sample_enclosed_steps"] += same
        row["same_sample_enclosed_substeps"] += info["enclosed_grasp_substeps"]
        row["enclosed_airborne_substeps"] += info["enclosed_airborne_substeps"]
        row["end_only_steps"] += end and not same
        row["sample_only_steps"] += same and not end
        longest_run = max(longest_run, info["longest_enclosed_run"])
        full = info["enclosed_grasp_substeps"] == FRAME_SKIP
        full_run = full_run + 1 if full else 0
        longest_full_run = max(longest_full_run, full_run)
        if full:
            row["full_step_candidates"] += 1
            # The archive check queries contacts and the wedge at the step-end pose (mj_collision only
            # refreshes data.contact; the next mj_step recomputes it, so the rollout is unchanged).
            row["full_step_saved_pose_ok"] += env._both_jaws_at_saved_pose()
        if same and first_enclosed is None:
            first_enclosed = t
        if info["reached_lift"] and first_lift is None:
            first_lift = t
        if first_enclosed is not None:
            after["dz"].append(float(np.asarray(action).reshape(-1)[2]))
            after["ik"] += bool(info["ik_rejected"])
            after["col"] += bool(info["collision_rejected"])
            after["tcp_z"].append(float(env._gripperframe()[2] - board_top))
            after["cube_bottom"].append(float(env.mon.cube_bottom_above_surface(env.data)))
        if was_enclosed and not same:
            fixed, moving = info["fixed_jaw_contact"], info["moving_jaw_contact"]
            release_order["both_kept_contact_left_wedge" if fixed and moving else
                          "fixed_kept" if fixed else "moving_kept" if moving else "both_lost"] += 1
        was_enclosed = same
        if terminated or truncated:
            break
    out = {"seed": seed, "steps": t + 1, **{k: int(v) for k, v in row.items()}}
    out.update({
        "longest_enclosed_run_substeps": longest_run,
        "longest_full_step_run": longest_full_run,
        "first_same_sample_enclosed_step": first_enclosed,
        "reached_lift": bool(info.get("reached_lift", False)),
        "first_lift_step": first_lift,
        "is_success": bool(info.get("is_success", False)),
        "failure_reason": info.get("failure_reason", ""),
        "mean_z_command_after_grasp": float(np.mean(after["dz"])) if after["dz"] else None,
        "ik_rejected_after_grasp": after["ik"],
        "collision_rejected_after_grasp": after["col"],
        "max_tcp_above_board_m": max(after["tcp_z"]) if after["tcp_z"] else None,
        "max_cube_bottom_above_board_m": max(after["cube_bottom"]) if after["cube_bottom"] else None,
        **{f"release_{k}": int(v) for k, v in release_order.items()},
    })
    return out


def summarize(rows: list[dict]) -> dict:
    n = max(1, len(rows))

    def rate(key):
        return sum(bool(r.get(key)) for r in rows) / n

    def total(key):
        return int(sum(r.get(key) or 0 for r in rows))

    return {
        "episodes": len(rows),
        "both_jaw_episode_rate": rate("both_jaw_steps"),
        "step_end_enclosed_episode_rate": rate("step_end_enclosed_steps"),
        "same_sample_enclosed_episode_rate": rate("same_sample_enclosed_steps"),
        "lift_rate": rate("reached_lift"),
        "success_rate": rate("is_success"),
        "robot_floor_rate": sum(r["failure_reason"] == "floor_contact" for r in rows) / n,
        **{key: total(key) for key in (
            "both_jaw_steps", "step_end_enclosed_steps", "same_sample_enclosed_steps",
            "same_sample_enclosed_substeps", "enclosed_airborne_substeps", "end_only_steps",
            "sample_only_steps", "full_step_candidates", "full_step_saved_pose_ok",
            "ik_rejected_after_grasp", "collision_rejected_after_grasp",
            "release_both_kept_contact_left_wedge", "release_fixed_kept", "release_moving_kept", "release_both_lost",
        )},
        "max_longest_enclosed_run_substeps": max((r["longest_enclosed_run_substeps"] for r in rows), default=0),
        "max_cube_bottom_above_board_m": max(
            (r["max_cube_bottom_above_board_m"] for r in rows if r["max_cube_bottom_above_board_m"] is not None),
            default=None,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True, help="SAC zip (85D teacher or 57D student)")
    parser.add_argument("--config", default=None, help="config.yaml whose reward_version the env uses")
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEV_SEEDS))
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = SAC.load(args.policy, device="cpu")
    obs_mode = "privileged" if model.observation_space.shape == (PRIVILEGED_OBS_SIZE,) else "actor"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"policy": str(args.policy), "obs_mode": obs_mode}
    with (out / "grasp_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for mode in args.modes:
            env = PureRLPickPlace20HzEnv(config_path=args.config, dr_config=MODES[mode](), obs_mode=obs_mode)
            try:
                rows = [diagnose_episode(env, model, seed) for seed in args.seeds]
            finally:
                env.close()
            keys = sorted({k for r in rows for k in r})
            for r in rows:
                r["mode"] = mode
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=["mode", *[k for k in keys if k != "mode"]],
                                        extrasaction="ignore", restval="")
                writer.writeheader()
            writer.writerows(rows)
            summary[mode] = summarize(rows)
            s = summary[mode]
            print(f"[{mode}] both-jaw {s['both_jaw_episode_rate']:.0%} | step-end enclosed "
                  f"{s['step_end_enclosed_episode_rate']:.0%} | same-sample enclosed "
                  f"{s['same_sample_enclosed_episode_rate']:.0%} | lift {s['lift_rate']:.0%} | "
                  f"mismatch steps end-only {s['end_only_steps']} sample-only {s['sample_only_steps']} | "
                  f"full-step {s['full_step_candidates']} (saved pose ok {s['full_step_saved_pose_ok']})", flush=True)
    (out / "grasp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
