"""Evaluation metadata and supervised actor distillation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import SAC

from pure_rl.distill import DAggerDataset, train_student_actor
from pure_rl.env import PureRLPickPlace20HzEnv
from pure_rl.evaluate import FAILURE_CATEGORIES, classify_failure, write_evaluation
from pure_rl.observation import ACTOR_OBS_SIZE, PRIVILEGED_OBS_SIZE
from pure_rl.train import _compute_validation_score


def _row(**kw):
    base = dict(
        mode="clean",
        is_success=False,
        collision=False,
        reached_grasp=True,
        reached_lift=True,
        reached_release=True,
        margin_mm=-5.0,
    )
    base.update(kw)
    return base


def test_classify_failure_buckets() -> None:
    assert classify_failure(_row(is_success=True, collision=True)) == "success"
    assert classify_failure(_row(collision=True)) == "collision"
    assert classify_failure(_row(reached_grasp=False)) == "no_grasp"
    assert classify_failure(_row(reached_lift=False, margin_mm=8.5)) == "drag_in"
    assert classify_failure(_row(reached_lift=False, margin_mm=0.0)) == "drag_in"
    assert classify_failure(_row(reached_lift=False, margin_mm=-0.1)) == "grasp_no_lift"
    assert classify_failure(_row(reached_release=False)) == "lift_no_release"
    assert classify_failure(_row()) == "release_no_hold"
    assert set(FAILURE_CATEGORIES) == {
        "success", "collision", "no_grasp", "drag_in", "grasp_no_lift", "lift_no_release", "release_no_hold"
    }


def test_write_evaluation_meta_tracks_provenance_per_file(tmp_path: Path) -> None:
    rows = [dict(_row(reached_lift=False, margin_mm=3.0), failure_category="drag_in", seed=101)]
    write_evaluation({"clean": {"success_rate": 0.0}}, rows, tmp_path, gates=[{"gate": 2}], meta={"policy_path": "best.zip"})
    # A later --mode run of ANOTHER policy overwrites summary/episodes but leaves gates.json behind.
    write_evaluation({"clean": {"success_rate": 1.0}}, rows, tmp_path, gates=None, meta={"policy_path": "final.zip"})
    meta = json.loads((tmp_path / "evaluation_meta.json").read_text())
    assert meta["gates.json"]["policy_path"] == "best.zip"
    assert meta["evaluation_summary.json"]["policy_path"] == "final.zip"
    assert meta["evaluation_episodes.csv"]["failure_categories"] == {"clean": {"drag_in": 1}}
    # Summary content itself is untouched by the meta (no extra keys).
    assert json.loads((tmp_path / "evaluation_summary.json").read_text()) == {"clean": {"success_rate": 1.0}}
    # No meta -> legacy behaviour, no meta file.
    other = tmp_path / "legacy"
    write_evaluation({}, [], other)
    assert not (other / "evaluation_meta.json").exists()


def test_dagger_dataset_weights_and_next_links() -> None:
    ds = DAggerDataset(capacity=10)
    obs = np.zeros((4, PRIVILEGED_OBS_SIZE), np.float32)
    act = np.zeros((4, 6), np.float32)
    ds.add_batch(obs, act)  # legacy call: weight 1, no links
    assert np.all(ds.weights[:4] == 1.0) and not ds.next_ok[:4].any()
    ds.add_batch(obs, act, weights=np.array([1, 3, 3, 1], np.float32), next_ok=np.ones(4, bool))
    # The last row of a batch never links forward, even if the caller says so.
    assert list(ds.next_ok[4:8]) == [True, True, True, False]
    assert list(ds.weights[4:8]) == [1, 3, 3, 1]
    # Wrap-around: rows 8, 9, 0, 1 overwritten by one episode; links stay inside it.
    ds.add_batch(obs, act, next_ok=np.ones(4, bool))
    assert ds.size == 10 and ds.ptr == 2
    assert list(ds.next_ok[[8, 9, 0]]) == [True, True, True] and not ds.next_ok[1]
    with pytest.raises(ValueError):
        ds.add_batch(obs, act, weights=np.array([1, 0, 1, 1], np.float32))
    with pytest.raises(ValueError):
        ds.add_batch(obs, act, weights=np.ones(3, np.float32))


def test_train_student_actor_weighted_and_smooth() -> None:
    env66 = PureRLPickPlace20HzEnv(eval_mode=True)
    try:
        def fresh() -> SAC:
            return SAC("MlpPolicy", env66, buffer_size=1000, policy_kwargs={"net_arch": [32, 32]}, device="cpu",
                       seed=20902, verbose=0)

        rng = np.random.default_rng(0)
        ds = DAggerDataset(64)
        obs = rng.uniform(-1, 1, (16, PRIVILEGED_OBS_SIZE)).astype(np.float32)
        act = rng.uniform(-0.9, 0.9, (16, 6)).astype(np.float32)
        ds.add_batch(obs, act, next_ok=np.ones(16, bool))
        # Uniform weights + smooth_coef 0 == legacy loss path (bit-identical result).
        s1, s2 = fresh(), fresh()
        l1 = train_student_actor(student=s1, optimizer=torch.optim.Adam(s1.policy.actor.parameters(), 1e-3),
                                 dataset=ds, epochs=2, batch_size=8, generator_seed=0)
        l2 = train_student_actor(student=s2, optimizer=torch.optim.Adam(s2.policy.actor.parameters(), 1e-3),
                                 dataset=ds, epochs=2, batch_size=8, generator_seed=0, smooth_coef=0.0)
        assert l1 == l2
        # Default loss is plain MSE of the deterministic action to the teacher label (B7).
        s_mse = fresh()
        with torch.no_grad():
            mean, _, _ = s_mse.policy.actor.get_action_dist_params(torch.as_tensor(obs[:, :ACTOR_OBS_SIZE]))
            expected = float(torch.nn.functional.mse_loss(torch.tanh(mean), torch.as_tensor(act)))
        first = train_student_actor(student=s_mse, optimizer=torch.optim.SGD(s_mse.policy.actor.parameters(), 0.0),
                                    dataset=ds, epochs=1, batch_size=16, generator_seed=0)
        assert first == pytest.approx(expected, rel=1e-5)
        s_leg = fresh()
        legacy = train_student_actor(student=s_leg, optimizer=torch.optim.SGD(s_leg.policy.actor.parameters(), 0.0),
                                     dataset=ds, epochs=1, batch_size=16, generator_seed=0, loss_kind="legacy")
        assert legacy != pytest.approx(first)
        with pytest.raises(ValueError):
            train_student_actor(student=s_leg, optimizer=torch.optim.SGD(s_leg.policy.actor.parameters(), 0.0),
                                dataset=ds, epochs=1, batch_size=16, generator_seed=0, loss_kind="huber")
        # Smoothness term adds a non-negative penalty and actually reduces consecutive action jumps.
        s3, s4 = fresh(), fresh()
        train_student_actor(student=s3, optimizer=torch.optim.Adam(s3.policy.actor.parameters(), 1e-2),
                            dataset=ds, epochs=60, batch_size=16, generator_seed=1)
        train_student_actor(student=s4, optimizer=torch.optim.Adam(s4.policy.actor.parameters(), 1e-2),
                            dataset=ds, epochs=60, batch_size=16, generator_seed=1, smooth_coef=5.0)

        def jump(m: SAC) -> float:
            with torch.no_grad():
                mean, _, _ = m.policy.actor.get_action_dist_params(torch.as_tensor(obs[:, :ACTOR_OBS_SIZE]))
                a = torch.tanh(mean)
                return float(((a[1:] - a[:-1]) ** 2).mean())

        assert jump(s4) < jump(s3)
        # Non-uniform weights take the multinomial path and still train.
        ds.weights[:8] = 4.0
        s5 = fresh()
        loss = train_student_actor(student=s5, optimizer=torch.optim.Adam(s5.policy.actor.parameters(), 1e-3),
                                   dataset=ds, epochs=1, batch_size=8, generator_seed=0)
        assert np.isfinite(loss)
        with pytest.raises(ValueError):
            train_student_actor(student=s5, optimizer=torch.optim.Adam(s5.policy.actor.parameters(), 1e-3),
                                dataset=ds, epochs=1, batch_size=8, generator_seed=0, smooth_coef=-1.0)
    finally:
        env66.close()


def test_policy_selection_uses_collision_then_success_and_stage() -> None:
    clean = dict(success_rate=.8, collision_rate=0.0, mean_max_stage=4.0)
    collision = {**clean, "success_rate": .9, "collision_rate": .1}
    more_success = {**clean, "success_rate": .9}
    more_stage = {**clean, "mean_max_stage": 4.5}
    assert _compute_validation_score(clean, clean) > _compute_validation_score(clean, collision)
    assert _compute_validation_score(clean, more_success) > _compute_validation_score(clean, clean)
    assert _compute_validation_score(clean, more_stage) > _compute_validation_score(clean, clean)
