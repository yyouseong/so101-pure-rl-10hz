"""Show the 10 Hz Pick-and-Place policy: MuJoCo free view + Top / Front camera windows (Week 11 style).

    python3 -m pure_rl.visualize --run baseline --model best      # policy rollout
    python3 -m pure_rl.visualize                                  # initial scene only (no policy)
    python3 -m pure_rl.visualize --run baseline --no-gui --save-png outputs/baseline/vis.png

Keys: R = reset (next DEV seed), Space = pause, Q / Esc = quit.
Seeds are restricted to DEV seeds (>= 100); Seed 0..9 stays sealed for the official evaluation.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .timing import DT
from .env import DRConfig, PureRLPickPlace20HzEnv
from .evaluate import load_policy_cpu, resolve_policy_path
from .observation import OBSERVATION_SIZE
from .visualization import SceneRenderer, hud_lines

TOP_WINDOW = "PureRL 20Hz - Top camera"
FRONT_WINDOW = "PureRL 20Hz - Front camera"
DR_MODES = {
    "clean": DRConfig.clean,
    "std_stress": DRConfig.eval_standard_stress,
    "hard_stress": DRConfig.eval_hard_stress,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo free view + Top/Front viewer for the pure-RL policy")
    parser.add_argument("--run", default=None, help="outputs/<run> (omit with --policy to view the scene only)")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--model", choices=("best", "final", "converged"), default="best")
    parser.add_argument("--seed", type=int, default=100, help="first DEV seed (>= 100)")
    parser.add_argument("--mode", choices=tuple(DR_MODES), default="clean")
    parser.add_argument("--delay", type=float, default=DT, help="seconds per control step (default is real time)")
    parser.add_argument("--no-gui", action="store_true", help="headless: run one episode, no windows")
    parser.add_argument("--save-png", default=None, help="headless: save Top|Front|3/4 snapshot of the last frame")
    parser.add_argument("--max-steps", type=int, default=None, help="headless: stop after N steps")
    args = parser.parse_args()
    if args.seed < 100:
        parser.error("Seed 0..9 is sealed for the official evaluation; use DEV seeds >= 100")
    if args.no_gui:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import torch

    torch.set_num_threads(1)
    environment = PureRLPickPlace20HzEnv(eval_mode=True, dr_config=DR_MODES[args.mode]())
    model: Any = None
    if args.run is not None or args.policy is not None:
        policy_path = resolve_policy_path(args.run or "latest", args.policy, args.model)
        model = load_policy_cpu(policy_path, environment)  # SAC.load(device="cpu") + strict version check
        print(f"policy={policy_path}")
    else:
        print("Policy 없이 초기 장면(ready 자세)만 확인합니다.")
    print(f"observation={OBSERVATION_SIZE}D, action=6D Δ-pose + Δgrip, mode={args.mode}")

    renderer = SceneRenderer(environment)
    seed = int(args.seed)
    observation, info = environment.reset(seed=seed, options={"reset_stage": "ready"})
    action: Optional[np.ndarray] = None
    try:
        if args.no_gui:
            _run_headless(environment, renderer, model, observation, info, seed, args)
            return
        _run_gui(environment, renderer, model, observation, info, seed, args)
    finally:
        renderer.close()
        environment.close()
        if not args.no_gui:
            cv2.destroyAllWindows()


def _policy_step(environment: PureRLPickPlace20HzEnv, model: Any, observation: np.ndarray):
    action, _ = model.predict(observation, deterministic=True)
    observation, reward, terminated, truncated, info = environment.step(action)
    return np.asarray(action, dtype=np.float32), observation, float(reward), bool(terminated or truncated), info


def _run_headless(environment, renderer, model, observation, info, seed, args) -> None:
    steps = 0
    action = None
    done = False
    limit = args.max_steps if args.max_steps is not None else environment.max_steps
    while model is not None and not done and steps < limit:
        action, observation, _, done, info = _policy_step(environment, model, observation)
        steps += 1
    print(
        f"seed={seed} steps={steps} success={info.get('is_success', False)} "
        f"stage={info.get('max_stage_reached', info.get('stage_idx', 0))} reason={info.get('failure_reason', '')!r}"
    )
    if args.save_png:
        lines = hud_lines(trial=1, seed=seed, info=info, action=action)
        top = renderer.top_view_bgr(lines)
        front = renderer.front_view_bgr()
        ext = renderer.external_view_bgr()
        out = Path(args.save_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.hstack([top, front, ext]))
        print(f"saved {out}")


def _run_gui(environment, renderer, model, observation, info, seed, args) -> None:
    import mujoco.viewer

    print("R=리셋(다음 DEV 시드), Space=일시정지, Q/Esc=종료")
    paused = False
    reset_requested = threading.Event()
    quit_requested = threading.Event()
    action: Optional[np.ndarray] = None

    def viewer_key(key: int) -> None:
        if key in (ord("r"), ord("R")):
            reset_requested.set()
        elif key in (ord("q"), ord("Q"), 256):
            quit_requested.set()

    def reset_episode(next_seed: int):
        obs, inf = environment.reset(seed=next_seed, options={"reset_stage": "ready"})
        sx, sy = inf["spawn_xy"]
        print(f"reset seed={next_seed} cube=({sx:.3f}, {sy:.3f}) yaw={np.degrees(inf['spawn_yaw_rad']):+.1f}deg")
        return obs, inf

    with mujoco.viewer.launch_passive(environment.model, environment.data, key_callback=viewer_key) as viewer:
        viewer.cam.lookat[:] = (0.31, 0.0, 0.08)
        viewer.cam.distance = 0.72
        viewer.cam.azimuth = 140.0
        viewer.cam.elevation = -28.0
        while viewer.is_running() and not quit_requested.is_set():
            t0 = time.monotonic()
            done = False
            if reset_requested.is_set():
                reset_requested.clear()
                seed += 1
                observation, info = reset_episode(seed)
            if model is not None and not paused:
                action, observation, _, done, info = _policy_step(environment, model, observation)
            top = renderer.top_view_bgr(hud_lines(trial=None, seed=seed, info=info, action=action))
            cv2.imshow(TOP_WINDOW, top)
            cv2.imshow(FRONT_WINDOW, renderer.front_view_bgr())
            viewer.sync()
            remain = max(0.001, float(args.delay) - (time.monotonic() - t0))
            key = cv2.waitKey(max(1, int(remain * 1000))) & 0xFF
            if any(cv2.getWindowProperty(w, cv2.WND_PROP_VISIBLE) < 1 for w in (TOP_WINDOW, FRONT_WINDOW)):
                break
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("r"), ord("R")) or done:
                if done:
                    print(f"episode end: success={info.get('is_success', False)} reason={info.get('failure_reason', '')!r}")
                    time.sleep(1.0)
                seed += 1
                observation, info = reset_episode(seed)
                action = None


if __name__ == "__main__":
    main()
