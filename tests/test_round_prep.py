"""Round-prep features: eval provenance / failure buckets (logging only), DAgger lift-window weights +
smoothness loss + collision-weighted selection, and SAC fine-tune guards (anchor floor, critic-plateau
unfreeze, rollback). None of them may change a success / gate decision or the saved plain SAC .zip."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import Logger

from pure_rl.distill import DAggerDataset, dagger_selection_score, train_student_actor
from pure_rl.env import PureRLPickPlace10HzEnv
from pure_rl.evaluate import FAILURE_CATEGORIES, classify_failure, write_evaluation
from pure_rl.observation import PRIVILEGED_OBS_SIZE
from pure_rl.train import ActorAnchorCallback, ActorFreezeCallback, _compute_validation_score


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
    env66 = PureRLPickPlace10HzEnv(eval_mode=True)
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
        # Smoothness term adds a non-negative penalty and actually reduces consecutive action jumps.
        s3, s4 = fresh(), fresh()
        train_student_actor(student=s3, optimizer=torch.optim.Adam(s3.policy.actor.parameters(), 1e-2),
                            dataset=ds, epochs=60, batch_size=16, generator_seed=1)
        train_student_actor(student=s4, optimizer=torch.optim.Adam(s4.policy.actor.parameters(), 1e-2),
                            dataset=ds, epochs=60, batch_size=16, generator_seed=1, smooth_coef=5.0)

        def jump(m: SAC) -> float:
            with torch.no_grad():
                mean, _, _ = m.policy.actor.get_action_dist_params(torch.as_tensor(obs[:, :66]))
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


def test_dagger_selection_score_collision_weight() -> None:
    c = dict(success_rate=0.9, collision_rate=0.1, mean_margin_mm=5.0, mean_yaw_dev_deg=3.0, mean_rms_da=0.2)
    s = dict(success_rate=0.8, collision_rate=0.0, mean_margin_mm=4.0, mean_yaw_dev_deg=2.0, mean_rms_da=0.2)
    assert dagger_selection_score(c, s) == _compute_validation_score(c, s)  # legacy default
    hi = dagger_selection_score(c, s, 6.0)
    assert hi[0] == pytest.approx(1.7 - 0.6) and hi[1:] == _compute_validation_score(c, s)[1:]


def _tiny_sac(env: PureRLPickPlace10HzEnv) -> SAC:
    model = SAC("MlpPolicy", env, learning_starts=8, batch_size=8, buffer_size=400, gradient_steps=1,
                policy_kwargs={"net_arch": [32, 32]}, device="cpu", seed=20124, verbose=0)
    model.set_logger(Logger(folder=None, output_formats=[]))
    return model


def test_anchor_floor_keeps_lambda() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        model = _tiny_sac(env)
        cb = ActorAnchorCallback(100, lambda_floor=0.4)
        cb.init_callback(model)
        model.num_timesteps = 0
        cb.on_training_start({}, {})
        model.num_timesteps = 0
        cb.on_step()
        model.num_timesteps = 10_000  # far beyond anchor_steps
        cb.on_step()
        assert cb._last_lambda == pytest.approx(0.4)
        with pytest.raises(ValueError):
            ActorAnchorCallback(100, lambda_floor=1.5)
    finally:
        env.close()


def test_actor_freeze_critic_plateau_unfreeze() -> None:
    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        model = _tiny_sac(env)
        model.learn(total_timesteps=40)  # fills the replay buffer (>= probe_size rows)
        # Legacy default: unchanged fixed window.
        assert not ActorFreezeCallback(10).plateau_enabled
        cb = ActorFreezeCallback(10, max_freeze_steps=1000, plateau_tol=0.05, plateau_interval=5, probe_size=16)
        assert cb.plateau_enabled
        cb.init_callback(model)
        model.num_timesteps = 0
        cb.on_training_start({}, {})
        # Critic never changes here -> the probe is perfectly stable; unfreeze only after the minimum.
        for t in range(0, 10, 5):
            model.num_timesteps = t
            cb.on_step()
            assert cb.frozen
        for t in range(10, 60, 5):
            model.num_timesteps = t
            cb.on_step()
            if not cb.frozen:
                break
        assert not cb.frozen and cb.unfreeze_reason == "critic_plateau" and cb.unfrozen_at >= 10
        # Max cap wins when the probe never settles.
        cb2 = ActorFreezeCallback(10, max_freeze_steps=30, plateau_tol=1e-12, plateau_interval=1, probe_size=16)
        cb2.init_callback(model)
        model.num_timesteps = 0
        cb2.on_training_start({}, {})
        for t in range(0, 31):
            model.num_timesteps = t
            with torch.no_grad():  # shift every critic head's output bias: the probe keeps moving
                for q_net in model.policy.critic.q_networks:
                    q_net[-1].bias.add_(0.5)
            cb2.on_step()
        assert not cb2.frozen and cb2.unfreeze_reason == "max_freeze" and cb2.unfrozen_at == 30
    finally:
        env.close()


def test_qbc_actor_callback_moves_only_actor_after_start(tmp_path: Path) -> None:
    from pure_rl.train import QBCActorCallback

    env = PureRLPickPlace10HzEnv(eval_mode=True)
    try:
        model = _tiny_sac(env)
        model.learn(total_timesteps=40)  # replay buffer >= batch
        actor0 = [p.detach().clone() for p in model.policy.actor.parameters()]
        critic0 = [p.detach().clone() for p in model.policy.critic.parameters()]
        cb = QBCActorCallback(alpha=0.1, updates=3, lr=1e-3, batch_size=16, start_after=20)
        cb.init_callback(model)
        model.num_timesteps = 100
        cb.on_training_start({}, {})
        model.num_timesteps = 110  # before start_after: no update
        cb.on_step()
        assert cb.total_updates == 0
        assert all(torch.equal(a, b) for a, b in zip(actor0, model.policy.actor.parameters()))
        model.num_timesteps = 120
        cb.on_step()
        assert cb.started_at == 120 and cb.total_updates == 3
        assert any(not torch.equal(a, b) for a, b in zip(actor0, model.policy.actor.parameters()))
        assert all(torch.equal(a, b) for a, b in zip(critic0, model.policy.critic.parameters()))
        assert all(p.grad is None for p in model.policy.actor.parameters())
        assert all(p.requires_grad for p in model.policy.critic.parameters())
        # Still a plain SB3 SAC .zip.
        model.save(str(tmp_path / "m"))
        SAC.load(str(tmp_path / "m.zip"), device="cpu")
        with pytest.raises(ValueError):
            QBCActorCallback(alpha=0.0)
    finally:
        env.close()


def test_stage0_monotone_shaping_v21():
    from pure_rl.reward import PotentialInput, RewardWeights, compute_potential

    def phi(d, g, w):
        inp = PotentialInput(False, False, False, False, False, 0, g, d, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, d_pocket=d)
        return compute_potential(inp, w)

    legacy, v21 = RewardWeights(), RewardWeights(s0_monotone=1.0)
    ds = [0.08, 0.05, 0.04, 0.03, 0.028, 0.02, 0.015, 0.01, 0.008, 0.004, 0.0]
    # Legacy: open-gripper potential dips inside 28 mm (the hover trap); default stays legacy.
    assert phi(0.008, 0.5, legacy)[0] < phi(0.028, 0.5, legacy)[0]
    assert phi(0.02, 0.3, None) == phi(0.02, 0.3, legacy)
    for g in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65):
        vals = [phi(d, g, v21) for d in ds]
        assert all(s == 0 for _, s in vals)
        assert all(b[0] > a[0] for a, b in zip(vals, vals[1:])), g  # strictly increasing as d -> 0
        assert max(v for v, _ in vals) < 1.0
    # Closing inside the pocket beats staying open there; closing far away does not.
    assert phi(0.005, 0.05, v21)[0] > phi(0.005, 0.5, v21)[0]
    assert phi(0.06, 0.05, v21)[0] < phi(0.06, 0.5, v21)[0]


def test_split_post_lift_stages_v22():
    import itertools

    from pure_rl.reward import PotentialInput, RewardStepInput, RewardWeights, compute_potential, compute_step_reward

    w = RewardWeights(s0_monotone=1.0, s_split=1.0)

    def phi(**kw):
        base = dict(has_lifted=True, resting_inside=False, fully_released=False, bottom_xy_inside=False,
                    both_jaws=True, hold_steps=0, q_grip=0.0, d3_eef_cube=0.0, dxy_eef_cube=0.0,
                    dxy_cube_tgt=0.10, h_bottom=0.03, margin_mm=-50.0, psi_ee=0.0, psi_cube=0.0)
        base.update(kw)
        return compute_potential(PotentialInput(**base), w)

    hs = [0.0, 0.02, 0.049, 0.05, 0.07, 0.09, 0.13, 0.19]
    ds = [0.0, 0.005, 0.015, 0.016, 0.05, 0.10, 0.20, 0.30]
    lift = [phi(h_bottom=h, dxy_cube_tgt=d)[0] for h, d in itertools.product(hs, ds) if h < 0.05 and d > 0.015]
    carry = [phi(h_bottom=h, dxy_cube_tgt=d)[0] for h, d in itertools.product(hs, ds) if h >= 0.05 and d > 0.015]
    descend = [phi(h_bottom=h, dxy_cube_tgt=d)[0] for h, d in itertools.product(hs, ds) if d <= 0.015]
    release = [phi(resting_inside=True, q_grip=g, h_bottom=0.0, dxy_cube_tgt=0.0) for g in (0.0, 0.1, 0.3, 0.6)]
    retreat = [phi(resting_inside=True, fully_released=True, dxy_eef_cube=x, hold_steps=k)[0]
               for x in (0.0, 0.05, 0.1) for k in (0, 10, 21)]
    # Every stage's maximum is below the next stage's minimum.
    assert max(lift) < min(carry) and max(carry) < min(descend)
    assert max(descend) < min(p for p, _ in release) and max(p for p, _ in release) < min(retreat)
    assert [s for _, s in release] == [4] * 4
    # Carry is higher closer to the target; above the soft band it is lower.
    assert phi(h_bottom=0.06, dxy_cube_tgt=0.05)[0] > phi(h_bottom=0.06, dxy_cube_tgt=0.15)[0]
    assert phi(h_bottom=0.06, dxy_cube_tgt=0.10)[0] > phi(h_bottom=0.19, dxy_cube_tgt=0.10)[0]
    # Descend saturates at the release height (no pull toward opening at the floor).
    assert phi(h_bottom=0.008, dxy_cube_tgt=0.0)[0] == phi(h_bottom=0.002, dxy_cube_tgt=0.0)[0]
    assert phi(h_bottom=0.008, dxy_cube_tgt=0.0)[0] > phi(h_bottom=0.05, dxy_cube_tgt=0.0)[0]
    # Legacy weights keep the v2.0 potential.
    legacy = compute_potential(PotentialInput(True, False, False, False, True, 0, 0.0, 0.0, 0.0, 0.1, 0.03, -50.0, 0.0, 0.0),
                               RewardWeights())
    assert legacy[1] == 2 and legacy[0] < 3.0

    def step(**kw):
        base = dict(phi_prev=6.0, phi_next=6.0, is_success=False, out_of_workspace=False, prev_has_lifted=True,
                    has_lifted=True, lift_milestone_paid=True, both_jaws=False, margin_mm=5.0, final_yaw=0.0,
                    any_robot_obstacle_in_step=False, step_min_mon_clr_mm=100.0, cube_xy_disp_mm=0.0,
                    shield_hard=False, shield_vel_scale=1.0, action=np.zeros(6), prev_action=np.zeros(6))
        base.update(kw)
        return compute_step_reward(RewardStepInput(**base), w)[1]

    assert step(released_once=True, robot_cube_contact_in_step=True)["release_touch"] == pytest.approx(-0.5)
    assert step(released_once=True, cube_xy_disp_mm=4.0)["release_touch"] == pytest.approx(-0.1)
    assert step(released_once=False, robot_cube_contact_in_step=True)["release_touch"] == 0.0
    assert "release_touch" not in compute_step_reward(
        RewardStepInput(**{**dict(phi_prev=0.0, phi_next=0.0, is_success=False, out_of_workspace=False,
                                  prev_has_lifted=False, has_lifted=False, lift_milestone_paid=False, both_jaws=False,
                                  margin_mm=0.0, final_yaw=0.0, any_robot_obstacle_in_step=False,
                                  step_min_mon_clr_mm=100.0, cube_xy_disp_mm=0.0, shield_hard=False,
                                  shield_vel_scale=1.0, action=np.zeros(6), prev_action=np.zeros(6))}),
        RewardWeights())[1]
