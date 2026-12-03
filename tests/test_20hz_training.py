"""Training defaults, validation cadence and teacher launch contracts."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
import stable_baselines3
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from pure_rl import train
from pure_rl.env import load_config
from pure_rl.evaluate import DEV_SEEDS


def test_train_validates_on_staggered_targets_and_stops_only_on_perfect_scores(tmp_path, monkeypatch) -> None:
    config = load_config()
    config["reward_version"] = "v18"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    settings = config["training"]
    interval = settings["validation_interval"]
    n_envs = settings["n_envs"]
    offset = interval // settings["teacher_runs"]
    scheduled = list(range(offset, train.GO_NO_GO_STEP, interval))
    targets = [*scheduled, train.GO_NO_GO_STEP, offset + len(scheduled) * interval]
    actual_steps = [(target + n_envs - 1) // n_envs * n_envs for target in targets]
    validation_calls = []
    saved = []

    class FakeSAC:
        def __init__(self, policy, environment, **kwargs):
            assert policy == "MlpPolicy" and isinstance(environment, VecEnv)
            assert kwargs["buffer_size"] == settings["total_timesteps"] == 3_000_000
            assert kwargs["seed"] == 20_000
            assert kwargs["gradient_steps"] == n_envs
            assert kwargs["train_freq"] == 1
            assert kwargs["policy_kwargs"] == {"net_arch": [128, 128]}
            assert "target_entropy" not in kwargs
            self.device = "cpu"
            self.logger = Logger(None, [])
            self.gamma = kwargs["gamma"]
            self.num_timesteps = self._n_updates = 0

        def save(self, path):
            Path(path).with_suffix(".zip").touch()
            saved.append((Path(path).stem, self.num_timesteps))

        def learn(self, *, total_timesteps, callback, **_kwargs):
            assert total_timesteps == settings["total_timesteps"]
            callback.init_callback(self)
            callback.on_training_start({"dones": [False], "infos": [{}]}, {})
            self.num_timesteps = actual_steps[0] - n_envs
            assert callback.on_step()
            for step in actual_steps[:-1]:
                self.num_timesteps = step
                assert callback.on_step(), f"training stopped at {step}"
            self.num_timesteps = actual_steps[-1]
            assert not callback.on_step()
            callback.on_training_end()

    class FakePool:
        def __init__(self, *, n_workers, allow_official_seeds, **_kwargs):
            assert n_workers == settings["eval_workers"] and not allow_official_seeds

        def close(self):
            pass

    def evaluate(*, model, environment, seeds, mode_name, dr_config, eval_workers, eval_pool, policy_path):
        assert environment.eval_mode and seeds == DEV_SEEDS == list(range(100, 130))
        assert environment.reward_version == "v18"
        assert eval_workers == settings["eval_workers"] and isinstance(eval_pool, FakePool) and policy_path.is_file()
        assert dr_config.enabled == (mode_name == "latency")
        validation_calls.append((model.num_timesteps, mode_name))
        at_review = model.num_timesteps == actual_steps[-2]
        first = model.num_timesteps == actual_steps[0]
        first_lift = model.num_timesteps == actual_steps[1]
        successes = 30 if mode_name == "clean" or model.num_timesteps == actual_steps[-1] else 29
        if at_review:
            successes = 0
        return {
            "episodes": 30, "successes": successes, "success_rate": successes / 30,
            "lift_rate": 0.0 if first else 2 / 30 if at_review and mode_name == "latency" else 1.0,
            "collision_rate": 1 / 30 if first_lift else 0.0,
            "mean_grasp_depth_m": 0.02, "mean_release_displacement_m": 0.003,
            "robot_floor_rate": 0.0, "grasp_rate": 0.5, "enclosed_grasp_rate": 0.2, "same_sample_enclosed_grasp_rate": 0.1, "mean_both_jaw_substep_frac": 0.25,
            "airborne_grasp_rate": 0.3, "mean_peak_airborne_grasp_frac": 0.1,
            "mean_margin_mm": 4.0, "mean_max_stage": 4.0, "mean_rms_da": 0.2,
        }, []

    def make_vec_env(workers, **_kwargs):
        assert len(workers) == n_envs
        vec_env = DummyVecEnv(workers[:1])
        assert vec_env.envs[0].seed_offset == settings["seed"]
        return vec_env

    monkeypatch.setattr(stable_baselines3, "SAC", FakeSAC)
    monkeypatch.setattr(stable_baselines3.common.vec_env, "SubprocVecEnv", make_vec_env)
    monkeypatch.setattr(train, "EvalWorkerPool", FakePool)
    monkeypatch.setattr(train, "evaluate_policy_on_seeds", evaluate)
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "train", "--run-name", "schedule", "--obs-mode", "privileged", "--val-offset", str(offset),
        "--config", str(config_path),
    ])
    train.main()

    run = tmp_path / "outputs" / "schedule"
    assert yaml.safe_load((run / "run_config.yaml").read_text())["reward_version"] == "v18"
    with (run / "evaluations" / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["validation_target"]) for row in rows] == targets
    assert [int(row["timesteps"]) for row in rows] == actual_steps
    assert validation_calls == [(step, mode) for step in actual_steps for mode in ("clean", "latency")]
    assert [int(row["go_no_go_check"]) for row in rows] == [0] * (len(rows) - 2) + [1, 0]
    assert float(rows[-1]["clean_grasp_depth_m"]) == 0.02
    assert float(rows[-1]["clean_robot_floor_rate"]) == 0.0
    assert float(rows[-1]["clean_grasp_rate"]) == 0.5
    assert float(rows[-1]["latency_both_jaw_substep_frac"]) == 0.25
    assert float(rows[-1]["clean_airborne_grasp_rate"]) == 0.3
    assert float(rows[-1]["latency_peak_airborne_grasp_frac"]) == 0.1
    assert rows[0]["saved_best_lift"] == "0"
    assert rows[1]["saved_best"] == "0" and rows[1]["saved_best_lift"] == "1"
    assert ("policy_best_lift", actual_steps[1]) in saved
    assert float(rows[-1]["latency_release_displacement_m"]) == 0.003
    assert "latency" in (run / "evaluations" / "go_no_go.flag").read_text()
    assert json.loads((run / "metrics.json").read_text())["stop_step"] == actual_steps[-1]
    assert (run / "policy_converged.zip").is_file()


def test_train_rejects_sealed_and_dev_seeds(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    for seed in (9, 100, 19_999):
        monkeypatch.setattr(sys, "argv", ["train", "--seed", str(seed)])
        with pytest.raises(SystemExit) as error:
            train.main()
        assert error.value.code == 2
    assert not (tmp_path / "outputs").exists()


def test_teacher_launcher_uses_disjoint_seed_blocks_and_staggered_offsets(tmp_path) -> None:
    interpreter = tmp_path / "record-launch"
    interpreter.write_text('''#!/usr/bin/env bash
if [[ "$1" == "-c" ]]; then
  exec "$TRAIN_TEST_PYTHON" "$@"
fi
printf '%s\\n' "$*" >> "$TRAIN_TEST_LAUNCHES"
''')
    interpreter.chmod(0o755)
    launches = tmp_path / "launches.txt"
    # Three parallel runs with staggered first validations.
    config = load_config()
    interval = config["training"]["validation_interval"]
    config["training"]["teacher_runs"] = 3
    config_path = tmp_path / "three_runs.yaml"
    config_path.write_text(yaml.safe_dump(config))
    subprocess.run(
        [str(train.PROJECT_ROOT / "scripts" / "run_round.sh"), "teacher", "--run-name", "round", "--n-envs=5",
         "--config", str(config_path)],
        env={**os.environ, "PY": str(interpreter), "TRAIN_TEST_PYTHON": sys.executable,
             "TRAIN_TEST_LAUNCHES": str(launches)},
        check=True,
    )
    assert sorted(launches.read_text().splitlines()) == [
        f"-m pure_rl.train --n-envs 5 --config {config_path} --obs-mode privileged --seed {seed} "
        f"--run-name round_s{seed} --val-offset {offset}"
        for seed, offset in ((20_000, interval // 3), (20_005, 2 * interval // 3), (20_010, interval))
    ]
