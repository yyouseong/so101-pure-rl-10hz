"""Time one SAC gradient update (ms) per learner thread count, to pick --threads on a new machine.

The learner bounds training speed: 12 updates per vector step of 12 environments, about 80 % of the wall time on
the i7-12700 / WSL2 PC (pbt7, 4 threads, 110 steps/s). Updates run on a randomly filled replay buffer with the
config's network, batch size and gSDE setting; no checkpoint is needed.

  PYTHONPATH=. python tools/bench_update.py --config pure_rl/config_pbt8.yaml --threads 1 2 4 8

Measured with the pbt8 network ([256, 256], gSDE), ms/update by thread count:
  i7-12700 / WSL2          1: 12.3  2: 8.5  4: 7.3
  EPYC 9554 server          1: 12.2  2: 11.5  4: 11.8  8: 9.8 unpinned;
                           pinned to physical cores  2: 8.3  4: 7.8  8: 5.7 (best)  12: 8.4  16: 9.1;
                           8 threads on 4 cores + SMT siblings 7.5 -> train with --threads 8 --learner-cores <8 physical>
  12-thread PC              1: 9.11  2: 6.21  4: 6.24  8: 6.49 -> --threads 2
(The 5.8 / 7.1 ms server figures recorded earlier were the old [128, 128] network.)
Pin with --cpus to test pinned learners; train.py --learner-cores does the same for a run.
Each thread count runs in its own process (torch fixes the thread pool at first use).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def _one(config: str, threads: int, steps: int, cpus: str | None) -> None:
    import os

    import numpy as np
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure

    from pure_rl.env import PureRLPickPlace20HzEnv, load_config

    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})
    torch.set_num_threads(threads)
    training = load_config(config)["training"]
    env = PureRLPickPlace20HzEnv(config_path=config, eval_mode=False, obs_mode="privileged")
    batch = int(training["batch_size"])
    model = SAC("MlpPolicy", env, buffer_size=20000, batch_size=batch, learning_starts=0, device="cpu",
                policy_kwargs={"net_arch": [int(s) for s in training["network_architecture"]]},
                use_sde=bool(training.get("use_sde", False)), sde_sample_freq=int(training.get("sde_sample_freq", -1)))
    rb = model.replay_buffer
    rb.observations[:] = np.random.randn(*rb.observations.shape).astype(np.float32)
    rb.next_observations[:] = np.random.randn(*rb.next_observations.shape).astype(np.float32)
    rb.actions[:] = np.random.uniform(-1, 1, rb.actions.shape)
    rb.rewards[:] = np.random.randn(*rb.rewards.shape)
    rb.full, rb.pos = True, 0
    model.set_logger(configure(None, [""]))
    model._current_progress_remaining = 0.5
    model.train(gradient_steps=50, batch_size=batch)  # warm-up
    t = time.perf_counter()
    model.train(gradient_steps=steps, batch_size=batch)
    ms = 1000 * (time.perf_counter() - t) / steps
    print(f"threads={threads} cpus={cpus or 'all'}: {ms:.2f} ms/update", flush=True)
    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="pure_rl/config_pbt8.yaml")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--cpus", default=None, help="comma-separated cores to pin to (default: no pinning)")
    p.add_argument("--_one", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a._one is not None:
        _one(a.config, a._one, a.steps, a.cpus)
        return
    for n in a.threads:
        cmd = [sys.executable, __file__, "--config", a.config, "--steps", str(a.steps), "--_one", str(n)]
        if a.cpus:
            cmd += ["--cpus", a.cpus]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
