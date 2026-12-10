"""20 Hz Pick-and-Place Gymnasium environment for standard SB3 SAC."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from . import DEFAULT_CONFIG_PATH, PROJECT_ROOT
from .action import ACTION_DIM, DRIVER_CONTROL_HZ, FRAME_SKIP, JOINT_NAMES, READY_QPOS, ActionInterface, driver_rate_limit
from .judge import PickPlaceJudge, SimStepContacts, StepFacts, cube_xy_in_workspace, target_contains_bottom
from .kinematics import SPAWN_X, SPAWN_Y, JawFaceDistances, SceneMonitor
from .latency import DRConfig
from .model_cache import load_model
from .observation import ACTOR_OBS_SIZE, PRIVILEGED_OBS_SIZE, ObservationBuilder, expected_version_for_obs_mode
from .reward import (
    SAME_SAMPLE_VERSIONS, PickPlacePotential, ReleaseDisplacementMonitor, compute_step_reward, configured_reward_version,
    cube_between_jaws, pair_distance,
)
from .reward_hs1 import HS1_VERSION, HS1State, HandSetPotential
from .reward_hs2 import HS2_VERSION, StableGraspPotential
from .reward_hs3 import HS3_VERSION, StraddlePotential, cube_straddled
from .reward_hs4 import HS4_VERSION, ContactSlopePotential
from .reward_hs5 import HS5_VERSION, ContactGraspPotential
from .reward_hs6 import HS6_VERSION, GripForcePotential
from .reward_hs7 import HS7_VERSION, BestProgressPotential, best_progress_reward
from .reward_hs8 import HS8_VERSION, PlacePotential, place_reward
from .reward_hs9 import HS9_VERSION, CarryRefundPotential, carry_refund_reward
from .reward_hs10 import HS10_VERSION, CarrySignalPotential, carry_signal_reward
from .reward_hs11 import HS11_VERSION, PostLiftPotential, post_lift_reward
from .reward_hs12 import HS12_VERSION, HeldCubePotential, held_cube_reward
from .reward_hs13 import HS13_VERSION, lifted_floor_reward
from .reward_hs14 import HS14_VERSION, DenseStagePotential, dense_stage_reward
from .reward_pbt1 import PBT1_VERSION, LevelPotential, pbt_reward
from .reward_pbt2 import PBT2_VERSION
from .reward_pbt3 import PBT3_VERSION, SideGraspPotential, pbt3_reward
from .reward_pbt4 import PBT4_VERSION, PushAwarePotential, pbt4_reward
from .reward_pbt5 import PBT5_VERSION, pbt5_reward
from .reward_pbt6 import PBT6_VERSIONS, pbt6_reward
from .reward_pbt7 import PBT7_VERSIONS, LiftInPlacePotential, pbt7_reward
from .reward_pbt8 import PBT8_VERSION, HeightCreditPotential, pbt8_reward
from .reward_pbt9 import PBT9_VERSION, PBT10_VERSION, pbt9_reward
from .reward_pbt11 import PBT11_VERSION, WideCarryPotential
from .reward_hs11 import LIFT_LEVEL as HS11_LIFT_LEVEL

HS_VERSIONS = (HS1_VERSION, HS2_VERSION, HS3_VERSION, HS4_VERSION, HS5_VERSION, HS6_VERSION, HS7_VERSION, HS8_VERSION, HS9_VERSION, HS10_VERSION, HS11_VERSION, HS12_VERSION, HS13_VERSION, HS14_VERSION, PBT1_VERSION, PBT2_VERSION, PBT3_VERSION, PBT4_VERSION, PBT5_VERSION, *PBT6_VERSIONS, *PBT7_VERSIONS, PBT8_VERSION, PBT9_VERSION, PBT10_VERSION, PBT11_VERSION)  # Hand-set staged rewards (HS1State interface)
from .timing import CONTROL_HZ, DT, HOLD_STEPS_REQUIRED, MAX_STEPS
from .vision import CubeObservation, cube_top_visible

PLACEMENT_ERROR_M = 0.005  # TERM_PROJECT.pdf section 1.1, each spawn axis
OFFICIAL_SEED_RANGE = (0, 10)
RESET_STAGES = ("ready",)
# Everything besides the MuJoCo integration state that an episode carries forward.
_EPISODE_ATTRS = (
    "q_target", "judge", "_robot_floor", "_monitor_hit", "_min_monitor_clear_mm", "_reached_grasp", "_reached_enclosed_grasp", "_reached_same_sample_enclosed",
    "_reached_place", "_reached_release", "_max_stage", "_vision_read_substep", "_joint_read_substep",
    "_prev_action", "cube_observation", "_q_obs", "_history", "_potential", "_grasp_penalties",
    "_grasp_depth_m", "_phi", "_spawn", "all_visible", "n_visible", "_both_jaw_substeps", "_both_jaw_steps",
    "_ep_terms", "_ep_drag_mm", "_ep_h_peak",
)
_MJ_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    with Path(config_path or DEFAULT_CONFIG_PATH).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


class PureRLPickPlace20HzEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(CONTROL_HZ)}

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        model_xml_path: str | Path | None = None,
        dr_config: DRConfig | None = None,
        eval_mode: bool = True,
        seed_offset: int = 0,
        allow_official_seeds: bool = False,
        render_mode: str | None = None,
        obs_mode: str = "actor",
        visited_state_resets: bool | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.config_path = None if config_path is None else str(Path(config_path).resolve())
        self.full_config = load_config(config_path)
        self.reward_version = configured_reward_version(self.full_config)
        self.environment_version = expected_version_for_obs_mode(obs_mode, self.reward_version)
        self.gamma = float(self.full_config["training"]["gamma"])
        xml = self.full_config["task"]["model_xml"]
        self.model_xml_path = Path(model_xml_path or PROJECT_ROOT / xml).resolve()

        self.eval_mode = bool(eval_mode)
        # pbt6 (user decision 2026-12-09): latched by this environment's first successful episode, never reset;
        # from then on the floor drag cost applies in stage 0 too (reward_pbt6.py).
        self._succeeded_once = False
        self.dr_config = dr_config if dr_config is not None else (
            DRConfig.clean() if self.eval_mode else DRConfig.latency()
        )
        self.seed_offset = int(seed_offset)
        self.allow_official_seeds = bool(allow_official_seeds)
        self.max_steps = MAX_STEPS
        self.model = load_model(self.model_xml_path)
        # Optional gripper force limit (N*m, symmetric), hs6: the MJCF STS3215 limit is 3.35 N*m.
        grip_force = self.full_config["task"].get("gripper_force_limit_nm")
        if grip_force is not None:
            self.model.actuator_forcerange[self.model.actuator("gripper").id] = (-float(grip_force), float(grip_force))
        # Optional floor-contact tolerance (hs13): consecutive contact steps allowed, deepest allowed penetration.
        run_limit = self.full_config["task"].get("floor_touch_steps")
        self._floor_run_limit = None if run_limit is None else int(run_limit)
        depth = self.full_config["task"].get("floor_depth_mm")
        self._floor_depth_mm = None if depth is None else float(depth)
        # pbt1: robot floor contact and collisions are recorded but do not end the episode.
        self._contact_ends = bool(self.full_config["task"].get("robot_contact_ends", True))
        # pbt4: a cube-out end is a truncation (bootstrapped), so ending the episode never escapes the entropy cost.
        self._cube_out_bootstraps = bool(self.full_config["task"].get("cube_out_bootstraps", False))
        self.data = mujoco.MjData(self.model)
        # pbt2: task.action_mode xyz_grip4 = gripperframe xyz + absolute gripper, wrist by rule (action.py).
        self.action_interface = ActionInterface(self.model, mode=str(self.full_config["task"].get("action_mode", "joint6")),
                                                collision_rejection=bool(self.full_config["task"].get("collision_rejection", True)),
                                                eef_x_max=self.full_config["task"].get("eef_x_max"))
        self.mon = SceneMonitor(self.model)
        self._step_contacts = SimStepContacts(self.mon)
        # pbt9 (user decision 2026-12-10): cube-out x limit past the target's far edge (0.415); CUBE_X[1] 0.41 sat inside it.
        x_max = self.full_config["task"].get("cube_out_x_max")
        self._step_contacts.cube_x_max = None if x_max is None else float(x_max)
        # Week11 lecture 3.3 identifies this site on the moving jaw as the observation reference.
        self._fingertip_site = self.model.site("moving_fingertip").id
        self._moving_jaw_bid = self.model.body("moving_jaw_so101_v1").id
        self._jaw_faces = JawFaceDistances(self.model, self.mon)
        self.act_ids = np.array([self.model.actuator(name).id for name in JOINT_NAMES])
        # pbt5 (user decision 2026-12-09): task.ready_qpos replaces the week6 ready pose (the SO-101 folded rest pose).
        ready = self.full_config["task"].get("ready_qpos")
        self.q_ready = READY_QPOS.copy() if ready is None else np.asarray(ready, dtype=np.float64).reshape(len(JOINT_NAMES))
        self._timestep = float(self.model.opt.timestep)
        self._driver_dt = 1.0 / DRIVER_CONTROL_HZ
        self._driver_substeps = round(self._driver_dt / self._timestep)
        if not np.isclose(self._timestep * FRAME_SKIP, DT) or not np.isclose(
            self._driver_substeps * self._timestep, self._driver_dt
        ):
            raise ValueError("Model timestep must match the week11 control period and week6 driver ticks")

        self._obs_builder = ObservationBuilder(self.model, self.action_interface.ranges,
                                               eef_x_max=self.full_config["task"].get("eef_x_max"))
        if self.obs_mode == "privileged":
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(PRIVILEGED_OBS_SIZE,), dtype=np.float32)
        else:
            self.observation_space = self._obs_builder.space
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.action_interface.action_dim,), dtype=np.float32)
        self._last_actor_obs = np.zeros(ACTOR_OBS_SIZE, dtype=np.float32)

        # Visited-state resets (Go-Explore, Ecoffet et al. 2021): training episodes may restart from
        # the first eligible state of a stage that this worker's own rollouts entered.
        # Evaluation always starts from the PDF ready pose.
        if visited_state_resets is None:
            visited_state_resets = bool(self.full_config["training"].get("visited_state_resets", False))
        self.visited_state_resets = bool(visited_state_resets) and not self.eval_mode
        self.confirm_grasp_at_archive = bool(self.full_config["training"].get("confirm_grasp_at_archive", True))
        self.stage_archive: dict[int, list[tuple[np.ndarray, dict[str, Any], np.ndarray]]] = {}
        self._reset_stage = "ready"
        self._start_stage = 0
        self._mj_state_size = mujoco.mj_stateSize(self.model, _MJ_STATE)

        self._rng = np.random.default_rng([self.seed_offset, 0x5EED])
        self._dr_rng = np.random.default_rng([self.seed_offset, 0xD12])
        self._renderer: mujoco.Renderer | None = None

    def set_dr_config(self, dr_config: DRConfig) -> None:
        self.dr_config = dr_config

    def get_q_meas(self) -> np.ndarray:
        return self.data.qpos[self.action_interface.qadr]

    def _tcp_gt(self) -> np.ndarray:
        return self.data.site_xpos[self.action_interface.sid_eef]

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.mon.cube_bid].copy()

    def _gripperframe(self) -> np.ndarray:
        """Model TCP site between the jaws (week11 EEF reference)."""
        return self.data.site_xpos[self.action_interface.sid_eef].copy()

    def _jaw_mid(self) -> np.ndarray:
        """Midpoint of the two jaw sites: gripperframe (fixed jaw face) and moving_fingertip."""
        return 0.5 * (self.data.site_xpos[self.action_interface.sid_eef] + self.data.site_xpos[self._fingertip_site])

    def _jaw_pivot(self) -> np.ndarray:
        """Moving-jaw hinge: origin of the MJCF body that carries the gripper joint."""
        return self.data.xpos[self._moving_jaw_bid]

    def _pair_distance(self) -> float:
        """reward.pair_distance (B8 e_pair) of the MJCF jaw meshes and the cube side faces."""
        return pair_distance(*self._jaw_faces(self.data))

    def _closing_axis(self) -> np.ndarray:
        """gripperframe z: the direction the moving jaw opens along (measured on the MJCF model)."""
        return self.data.site_xmat[self.action_interface.sid_eef].reshape(3, 3)[:, 2].copy()

    def _moving_fingertip(self) -> np.ndarray:
        return self.data.site_xpos[self._fingertip_site]

    def _remember_cube(self, visible: bool) -> None:
        self.cube_observation.update(visible, self._cube_pos()[:2], self.mon.cube_yaw(self.data))

    def _update_vision(self) -> None:
        self.all_visible, self.n_visible = cube_top_visible(self.model, self.data)
        if self._vision_read_substep == FRAME_SKIP:
            self._remember_cube(self.all_visible)

    def _set_cube_pose(self, x: float, y: float, z: float, yaw: float) -> None:
        hy = 0.5 * yaw
        start = self.mon.cube_qadr
        self.data.qpos[start : start + 7] = x, y, z, np.cos(hy), 0.0, 0.0, np.sin(hy)
        start = self.mon.cube_dadr
        self.data.qvel[start : start + 6] = 0.0

    def _set_ready_joints(self) -> None:
        self.data.qpos[self.action_interface.qadr] = self.q_ready
        self.data.qvel[self.action_interface.dadr] = 0.0
        self.data.ctrl[self.act_ids] = self.q_ready

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            seed = int(seed)
            if OFFICIAL_SEED_RANGE[0] <= seed < OFFICIAL_SEED_RANGE[1] and not self.allow_official_seeds:
                raise ValueError(f"Seed {seed} is sealed for the official Gate 5 evaluation.")
        stage = (options or {}).get("reset_stage")
        if stage is not None and stage not in RESET_STAGES:
            raise ValueError(f"Unknown reset_stage {stage!r}; expected one of {RESET_STAGES}")
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._dr_rng = np.random.default_rng([seed, 101])

        # Full PDF spawn intervals. Reset settling is outside the episode clock.
        self._spawn = (
            float(self._rng.uniform(*SPAWN_X)),
            float(self._rng.uniform(*SPAWN_Y)),
            float(self._rng.uniform(-np.pi, np.pi)),
        )
        x, y, yaw = self._spawn
        if not self.eval_mode:
            # Keep the placed centre inside the PDF spawn area, including near its edges.
            x += self._rng.uniform(max(-PLACEMENT_ERROR_M, SPAWN_X[0] - x), min(PLACEMENT_ERROR_M, SPAWN_X[1] - x))
            y += self._rng.uniform(max(-PLACEMENT_ERROR_M, SPAWN_Y[0] - y), min(PLACEMENT_ERROR_M, SPAWN_Y[1] - y))
            self._spawn = (x, y, yaw)
        mujoco.mj_resetData(self.model, self.data)
        self._set_ready_joints()
        self._set_cube_pose(x, y, float(self.model.body("object_cube").pos[2]), yaw)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self._set_ready_joints()
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        contacts = self.mon.contacts(self.data)
        if contacts["robot_cube"] or contacts["robot_obstacle"]:
            raise RuntimeError("Ready pose must be clear of the cube and obstacles")

        self.q_target = self.q_ready.copy()
        self.judge = PickPlaceJudge(floor_run_limit=self._floor_run_limit, floor_depth_mm=self._floor_depth_mm,
                                    contact_ends=self._contact_ends)
        self._step_contacts.restart()
        self._robot_floor = self._monitor_hit = False
        self._min_monitor_clear_mm = self.mon.min_monitor_clearance_mm(self.data)
        self._reached_grasp = self._reached_place = self._reached_release = False
        self._reached_enclosed_grasp = self._reached_same_sample_enclosed = False
        self._max_stage = 0
        self._ep_terms: dict[str, float] = {}  # episode sums for the training log (train.StageMonitorCallback)
        self._ep_drag_mm = 0.0
        self._ep_h_peak = 0.0
        self._vision_read_substep, self._joint_read_substep = self.dr_config.sample_read_substeps(
            self._dr_rng, self._timestep
        )
        self._prev_action = np.zeros(ACTION_DIM)
        self.cube_observation = CubeObservation()
        self._update_vision()
        # A valid spawn can be partly occluded at ready. Retain the PDF spawn prior
        # until the first fully visible camera sample.
        if self._vision_read_substep != FRAME_SKIP:
            self._remember_cube(self.all_visible)
        self._q_obs = self.get_q_meas()
        snap = self._obs_builder.make_snap(self._q_obs, self._prev_action)
        self._history = [snap, snap.copy()]
        cube = self._cube_pos()
        e_pair0 = self._pair_distance()
        if not np.isfinite(e_pair0):
            raise RuntimeError("Ready pose must give a finite two-jaw approach distance")
        if self.reward_version in HS_VERSIONS:
            # hs1-hs6: hand-set constants in the reward only (pure_rl/reward_hs1.py .. reward_hs6.py).
            potential_cls = {HS2_VERSION: StableGraspPotential, HS3_VERSION: StraddlePotential, HS4_VERSION: ContactSlopePotential,
                             HS5_VERSION: ContactGraspPotential, HS6_VERSION: GripForcePotential,
                             HS7_VERSION: BestProgressPotential, HS8_VERSION: PlacePotential,
                             HS9_VERSION: CarryRefundPotential, HS10_VERSION: CarrySignalPotential,
                             HS11_VERSION: PostLiftPotential, HS12_VERSION: HeldCubePotential, HS13_VERSION: HeldCubePotential, HS14_VERSION: DenseStagePotential, PBT1_VERSION: LevelPotential, PBT2_VERSION: LevelPotential, PBT3_VERSION: SideGraspPotential, PBT4_VERSION: PushAwarePotential, PBT5_VERSION: SideGraspPotential, **{v: SideGraspPotential for v in PBT6_VERSIONS}, **{v: LiftInPlacePotential for v in PBT7_VERSIONS}, PBT8_VERSION: HeightCreditPotential, PBT9_VERSION: HeightCreditPotential, PBT10_VERSION: HeightCreditPotential, PBT11_VERSION: WideCarryPotential}.get(
                self.reward_version, HandSetPotential)
            self._potential = potential_cls(
                self._step_contacts.board_top,
                self.action_interface.ranges[-1, 1],
                self.action_interface.ranges[-1, 0],
            )
        else:
            self._potential = PickPlacePotential(
                e_pair0,
                self._step_contacts.board_top,
                self.action_interface.ranges[-1, 1],
                self.action_interface.ranges[-1, 0],
                reward_version=self.reward_version,
            )
        self._grasp_penalties = ReleaseDisplacementMonitor(cube)
        self._grasp_depth_m: float | None = None
        self._both_jaw_substeps = self._both_jaw_steps = 0
        self._phi = 0.0

        facts = StepFacts(
            cube_floor=contacts["cube_floor"],
            robot_cube=contacts["robot_cube"],
            margin_mm=self.mon.target_margin_mm(self.data),
            all_visible=self.all_visible,
        )
        self.judge.released = not contacts["robot_cube"]
        self.judge.resting_inside = contacts["cube_floor"] and target_contains_bottom(facts.margin_mm)
        self.judge.retreated = self.all_visible
        self._reset_stage = "ready"
        self._start_stage = self._archived_stage = 0
        if self.visited_state_resets and stage is None and self.stage_archive:
            choices = [0, *sorted(self.stage_archive)]
            pick = int(choices[self._rng.integers(len(choices))])
            if pick:
                states = self.stage_archive[pick]
                return self._restore(pick, states[int(self._rng.integers(len(states)))])
        return self._observation(None, facts), {
            **self._scene_info(),
            "margin_mm": facts.margin_mm,
            "stage_idx": 0,
            "phi": self._phi,
            "is_success": False,
            "failure_reason": "",
        }

    def _snapshot(self, obs: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        state = np.empty(self._mj_state_size)
        mujoco.mj_getState(self.model, self.data, state, _MJ_STATE)
        extra = copy.deepcopy({name: getattr(self, name) for name in _EPISODE_ATTRS})
        return state, extra, obs.copy()

    def _both_jaws_at_saved_pose(self) -> bool:
        # mj_step's contacts describe the pre-integration sample. Kinematics has been refreshed
        # at the control boundary, so query contacts for the exact pose the archive will restore.
        mujoco.mj_collision(self.model, self.data)
        contacts = self.mon.contacts(self.data)
        if self.reward_version in SAME_SAMPLE_VERSIONS + HS_VERSIONS:
            # v21 also needs the cube inside the jaw wedge at the pose the archive will restore;
            # hs3 - hs6 also accept the jaws straddling the cube (reward_hs3.cube_straddled).
            inside = self.mon.cube_between_jaws(self.data) or (
                self.reward_version in (HS3_VERSION, HS4_VERSION, HS5_VERSION, HS6_VERSION, HS7_VERSION, HS8_VERSION, HS9_VERSION, HS10_VERSION, HS11_VERSION, HS12_VERSION, HS13_VERSION, HS14_VERSION, PBT1_VERSION, PBT2_VERSION, PBT3_VERSION, PBT4_VERSION, PBT5_VERSION, *PBT6_VERSIONS, *PBT7_VERSIONS, PBT8_VERSION, PBT9_VERSION, PBT10_VERSION, PBT11_VERSION)
                and cube_straddled(self._gripperframe(), self._moving_fingertip(), self._cube_pos()))
            return contacts["fixed"] and contacts["moving"] and inside
        return contacts["fixed"] and contacts["moving"]

    def _restore(self, stage: int, snapshot: tuple[np.ndarray, dict[str, Any], np.ndarray]):
        state, extra, obs = snapshot
        mujoco.mj_setState(self.model, self.data, state, _MJ_STATE)
        mujoco.mj_forward(self.model, self.data)
        extra = copy.deepcopy(extra)
        self._step_contacts.restart()
        for name, value in extra.items():
            setattr(self, name, value)
        self._reset_stage = f"visited_stage_{stage}"
        self._start_stage = self._archived_stage = stage
        if isinstance(self._potential, CarryRefundPotential):
            self._potential.restart()  # hs9: the refund counts only progress made after the restart
        self._last_actor_obs = obs[:ACTOR_OBS_SIZE].copy()
        j = self.judge
        return obs.copy(), {
            **self._scene_info(),
            "stage_idx": stage,
            "phi": self._phi,
            "is_success": False,
            "failure_reason": "",
            "elapsed_steps": j.n_steps,
        }

    def _scene_info(self) -> dict[str, Any]:
        return {
            "spawn_xy": self._spawn[:2],
            "spawn_yaw_rad": self._spawn[2],
            "reset_stage": self._reset_stage,
            "episode_max_steps": self.max_steps,
            "all_visible": self.all_visible,
            "n_visible": self.n_visible,
            "observed_xy": self.cube_observation.xy.copy(),
            "observed_yaw": self.cube_observation.yaw,
            "observation_visible": self.cube_observation.all_visible,
            "vision_latency_s": (FRAME_SKIP - self._vision_read_substep) * self._timestep,
            "joint_latency_s": (FRAME_SKIP - self._joint_read_substep) * self._timestep,
        }

    def get_last_actor_obs(self) -> np.ndarray:
        return self._last_actor_obs.copy()

    def _observation(self, q_obs_prev: np.ndarray | None, facts: StepFacts) -> np.ndarray:
        actor = self._obs_builder.build(
            q_meas=self._q_obs,
            q_meas_prev=q_obs_prev,
            tcp_meas=self.action_interface.eef_for_joints(self._q_obs),
            cube_xy=self.cube_observation.xy,
            cube_yaw=self.cube_observation.yaw,
            all_visible=self.cube_observation.all_visible,
            prev_action=self._prev_action,
            elapsed_time_s=self.data.time,
            history=self._history,
        )
        self._last_actor_obs = actor.copy()
        if self.obs_mode == "actor":
            return actor
        j = self.judge
        extra = self._obs_builder.privileged_extra(
            cube_pos=self._cube_pos(),
            cube_vel=self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3],
            cube_yaw=self.mon.cube_yaw(self.data),
            moving_fingertip=self._moving_fingertip(),
            h_bottom=self.mon.cube_bottom_above_surface(self.data),
            fixed_jaw=facts.fixed_jaw,
            moving_jaw=facts.moving_jaw,
            lifted=j.lifted,
            resting_inside=j.resting_inside,
            released=j.released,
            all_visible=j.retreated,
            hold_fraction=j.hold_fraction,
            floor_touched=(min(1.0, j.floor_run / (self._floor_run_limit + 1)) if self.reward_version in (PBT3_VERSION, PBT4_VERSION, PBT5_VERSION, *PBT6_VERSIONS, *PBT7_VERSIONS, PBT8_VERSION, PBT9_VERSION, PBT10_VERSION, PBT11_VERSION)
                           else 1.0 if not self._contact_ends and not j.clean  # pbt1: the bonus is lost
                           else self.judge.floor_run / (self._floor_run_limit + 1) if self._floor_run_limit is not None
                           else self._robot_floor),
            placed=self._grasp_penalties.has_placed,
            potential_refs=self._potential.references(),
            grip_range=self.action_interface.ranges[-1],
        )
        return np.concatenate([actor, extra])

    def inject_cube_displacement(self, disp_m: float, rng: np.random.Generator) -> bool:
        """Gate 3 diagnostic only: move the cube in-plane without creating robot contact."""
        qadr, dadr = self.mon.cube_qadr, self.mon.cube_dadr
        xy = self.data.qpos[qadr : qadr + 2]
        original = xy.copy()
        # Numerical sampling budget for finding an admissible direction.
        for yaw in rng.uniform(-np.pi, np.pi, size=32):
            candidate = original + disp_m * np.array([np.cos(yaw), np.sin(yaw)])
            if not cube_xy_in_workspace(candidate):
                continue
            xy[:] = candidate
            mujoco.mj_forward(self.model, self.data)
            if not self.mon.contacts(self.data)["robot_cube"]:
                self.data.qvel[dadr : dadr + 6] = 0.0
                mujoco.mj_forward(self.model, self.data)
                return True
        xy[:] = original
        mujoco.mj_forward(self.model, self.data)
        return False

    def _capture_observation(self, substep: int) -> None:
        if substep == self._joint_read_substep:
            self._q_obs = self.get_q_meas()
        if substep == self._vision_read_substep and substep < FRAME_SKIP:
            mujoco.mj_kinematics(self.model, self.data)
            visible, _ = cube_top_visible(self.model, self.data)
            self._remember_cube(visible)

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=np.float64).reshape(self.action_interface.action_dim)
        if not np.all(np.isfinite(a)):
            raise ValueError("action contains NaN or infinity")
        a = np.clip(a, -1.0, 1.0)
        a_prev = np.asarray(self._prev_action, dtype=np.float64).copy()
        q_obs_prev = self._q_obs
        self._history = [
            self._obs_builder.make_snap(q_obs_prev, self._prev_action), self._history[0],
        ]
        q_meas = self.get_q_meas()
        interface = self.action_interface
        res = interface.compute_target(self.data.qpos, a, q_meas, interface.eef_base(self.data), self.q_target)
        a6 = interface.embed(a)  # observation and potential see the 6D slots (pbt2: wrist slots 0)
        self.q_target = res.q_target

        self._capture_observation(0)
        for substep in range(FRAME_SKIP):
            if substep % self._driver_substeps == 0:
                self.data.ctrl[self.act_ids] = driver_rate_limit(
                    self.data.ctrl[self.act_ids], self.q_target, self._driver_dt
                )
            mujoco.mj_step(self.model, self.data)
            self._step_contacts.observe_substep(self.data)
            self._capture_observation(substep + 1)

        mujoco.mj_kinematics(self.model, self.data)
        self._update_vision()
        facts = self._step_contacts.finish(self.data, self.all_visible)
        j = self.judge
        j.advance(facts)
        # Strict rule: any touch. hs13: the judge's floor failure (short touches allowed).
        self._robot_floor = j.floor_contact if self._floor_run_limit is not None else self._robot_floor or facts.robot_floor
        self._monitor_hit |= facts.robot_monitor
        clearance_mm = self.mon.min_monitor_clearance_mm(self.data)
        self._min_monitor_clear_mm = min(self._min_monitor_clear_mm, clearance_mm)
        self._prev_action = a6

        cube = self._cube_pos()
        moving_fingertip = self._moving_fingertip()
        if j.lifted and self._grasp_depth_m is None:
            self._grasp_depth_m = float(np.linalg.norm(cube - moving_fingertip))
        between_jaws = cube_between_jaws(self._jaw_pivot(), self._gripperframe(), self._moving_fingertip(), cube)
        self._reached_enclosed_grasp |= facts.both_jaws and between_jaws
        self._reached_same_sample_enclosed |= facts.enclosed_grasp_substeps > 0
        if self.reward_version in HS_VERSIONS:
            site_rot = self.data.site_xmat[interface.sid_eef].reshape(3, 3)
            site_vel = np.zeros(6)
            # cvel of the step-end state (mj_step leaves the pre-integration one; kinematics is fresh).
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_comVel(self.model, self.data)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, interface.sid_eef, site_vel, 0)
            cube_vel = self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3]
            potential = self._potential.observe(j, HS1State(
                board_top=self._step_contacts.board_top,
                tcp=self._gripperframe(),
                fingertip=moving_fingertip.copy(),
                finger_axis=site_rot[:, 0].copy(),
                closing_axis=site_rot[:, 2].copy(),
                cube=cube,
                cube_rot=self.data.xmat[self.mon.cube_bid].reshape(3, 3).copy(),
                cube_speed=float(np.linalg.norm(self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3])),
                cube_xy_speed=float(np.linalg.norm(self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 2])),
                cube_bottom=self.mon.cube_bottom_above_surface(self.data),
                grip=float(self.data.qpos[interface.qadr[-1]]),
                jaw_gap=float(np.linalg.norm(self._gripperframe() - moving_fingertip)),
                between_jaws=between_jaws,
                both_jaws=facts.both_jaws,
                enclosed_fraction=facts.enclosed_grasp_substeps / FRAME_SKIP,
                robot_cube=facts.robot_cube,
                n_visible=self.n_visible,
                monitor_clear_mm=clearance_mm,
                action=a6,
                prev_action=a_prev,
                jaw_pivot=self._jaw_pivot().copy(),
                pair_distance=float(self._pair_distance()),
                slip_speed=float(np.linalg.norm(cube_vel - site_vel[3:])),
            ))
        else:
            potential = self._potential.observe(
                j,
                both_jaws=facts.both_jaws,
                airborne_grasp_fraction=facts.airborne_grasp_substeps / FRAME_SKIP,
                both_jaw_fraction=facts.both_jaw_substeps / FRAME_SKIP,
                enclosed_fraction=facts.enclosed_grasp_substeps / FRAME_SKIP,
                jaw_gap=float(np.linalg.norm(self._gripperframe() - self._moving_fingertip())),
                between_jaws=between_jaws,
                cube=cube,
                pair_distance=self._pair_distance,
                closing_axis=self._closing_axis(),
                cube_rot=self.data.xmat[self.mon.cube_bid].reshape(3, 3),
                grip=self.data.qpos[interface.qadr[-1]],
                n_visible=self.n_visible,
            )
        self._grasp_penalties.observe(j, cube=cube, both_jaws=facts.both_jaws)
        prev_phi = self._phi
        self._phi = potential.value
        # Floor contact ends the episode without the week11 -100 (v13): with step rewards >= 0,
        # ending early already loses the rest of the stream. v12 with -100 against about +5 of
        # approach progress kept the teacher ~100 mm from the cube.
        failed = bool(j.failure_reason) and j.failure_reason != "floor_contact"
        # pbt1: a success counts only without collisions and floor contact beyond the tolerance.
        success_ok = j.success and (self._contact_ends or j.clean)
        if self.reward_version in (PBT9_VERSION, PBT10_VERSION, PBT11_VERSION):
            # pbt9 / pbt10 (pbt9 with the gripperframe x bound 0.45, config only): pbt8 with stage-0 drag 0.3 per mm after the first success (reward_pbt9.py).
            reward, terms = pbt9_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        drag_mm=facts.robot_floor_drag_mm, stage=potential.stage,
                                        succeeded_before=self._succeeded_once)
            self._succeeded_once |= bool(j.success)
        elif self.reward_version == PBT8_VERSION:
            # pbt8: pbt3's potential plus a height credit linear to 40 mm, pbt7's drag cost (reward_pbt8.py).
            reward, terms = pbt8_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        drag_mm=facts.robot_floor_drag_mm, stage=potential.stage,
                                        succeeded_before=self._succeeded_once)
            self._succeeded_once |= bool(j.success)
        elif self.reward_version in PBT7_VERSIONS:
            # pbt7: pbt6a with a 40 mm lift in place before the carry; the success bonus needs it (reward_pbt7.py).
            reward, terms = pbt7_reward(self.reward_version, prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        lifted_in_place=self._potential.lifted_in_place,
                                        drag_mm=facts.robot_floor_drag_mm, stage=potential.stage,
                                        succeeded_before=self._succeeded_once)
            self._succeeded_once |= bool(j.success and self._potential.lifted_in_place)
        elif self.reward_version in PBT6_VERSIONS:
            # pbt6a / pbt6b: pbt5 with the floor cost per mm of robot drag on the floor (reward_pbt6.py).
            reward, terms = pbt6_reward(self.reward_version, prev_phi, self._phi, self.gamma, success=j.success,
                                        clean=j.clean, failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        drag_mm=facts.robot_floor_drag_mm, stage=potential.stage,
                                        succeeded_before=self._succeeded_once)
            self._succeeded_once |= bool(j.success)
        elif self.reward_version == PBT5_VERSION:
            # pbt5: pbt3 plus a cost for robot floor contact from stage 1 on (reward_pbt5.py).
            reward, terms = pbt5_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        floor_fraction=facts.robot_floor_substeps / FRAME_SKIP, stage=potential.stage)
        elif self.reward_version == PBT4_VERSION:
            # pbt4: pbt3 with between-the-jaws credit in stage 0 and a cost for sliding the cube (reward_pbt4.py).
            reward, terms = pbt4_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit,
                                        push_m=self._potential.push_m)
        elif self.reward_version == PBT3_VERSION:
            # pbt3: pbt1's form on the five-stage side-grasp potential, plus a cost while stuck on the floor.
            reward, terms = pbt3_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                        failed=bool(j.failure_reason),
                                        floor_stuck=self._floor_run_limit is not None and j.floor_run > self._floor_run_limit)
        elif self.reward_version in (PBT1_VERSION, PBT2_VERSION):
            # pbt1: potential-based shaping + stage-weighted time cost; only the cube leaving fails (reward_pbt1.py).
            reward, terms = pbt_reward(prev_phi, self._phi, self.gamma, success=j.success, clean=j.clean,
                                       failed=bool(j.failure_reason))
        elif self.reward_version == HS14_VERSION:
            # hs14: Markov per-step pay of the current stage and progress, convex by stage (reward_hs14.py).
            reward, terms = dense_stage_reward(self._potential.step_pay(self._phi, failed=bool(j.failure_reason)),
                                               success=j.success, failed=failed, floor_touched=self._robot_floor)
        elif self.reward_version == HS13_VERSION:
            # hs13: hs12's hold pay; the floor cost only after the lift level was reached (reward_hs13.py).
            gain, d_post = self._potential.step_gains(self._phi, failed=bool(j.failure_reason))
            reward, terms = lifted_floor_reward(
                gain, d_post, self._potential.hold_score(failed=bool(j.failure_reason)),
                success=j.success, failed=failed, floor_contact=j.failure_reason == "floor_contact",
                lifted_before=self._potential.best is not None and self._potential.best >= HS11_LIFT_LEVEL - 1e-9,
                floor_touched=self._robot_floor)
        elif self.reward_version == HS12_VERSION:
            # hs12: hs11 plus a per-step pay while the cube is carried and a fixed floor-contact cost (reward_hs12.py).
            gain, d_post = self._potential.step_gains(self._phi, failed=bool(j.failure_reason))
            reward, terms = held_cube_reward(gain, d_post, self._potential.hold_score(failed=bool(j.failure_reason)),
                                             success=j.success, failed=failed,
                                             floor_contact=j.failure_reason == "floor_contact",
                                             floor_touched=self._robot_floor)
        elif self.reward_version == HS11_VERSION:
            # hs11: hs7's gain up to 4/7, two-way post-lift potential difference above it (reward_hs11.py).
            gain, d_post = self._potential.step_gains(self._phi, failed=bool(j.failure_reason))
            reward, terms = post_lift_reward(gain, d_post, success=j.success, failed=failed,
                                             floor_touched=self._robot_floor)
        elif self.reward_version == HS10_VERSION:
            # hs10: hs7's gain; a lost lift or floor contact takes back the post-lift progress (reward_hs10.py).
            gain = self._potential.gain(self._phi)
            taken = self._potential.take_back(floor_contact=j.failure_reason == "floor_contact")
            reward, terms = carry_signal_reward(gain, taken, success=j.success, failed=failed,
                                                floor_touched=self._robot_floor)
        elif self.reward_version == HS9_VERSION:
            # hs9: hs8 with the floor contact taking back only post-lift progress of this episode (reward_hs9.py).
            gain = self._potential.gain(self._phi)
            reward, terms = carry_refund_reward(gain, self._potential.best, self._potential.refund_base(),
                                                success=j.success, failed=failed,
                                                floor_contact=j.failure_reason == "floor_contact",
                                                floor_touched=self._robot_floor)
        elif self.reward_version == HS8_VERSION:
            # hs8: hs7's gain, and the floor contact that ends the episode takes the progress back (reward_hs8.py).
            gain = self._potential.gain(self._phi)
            reward, terms = place_reward(gain, self._potential.best, success=j.success, failed=failed,
                                         floor_contact=j.failure_reason == "floor_contact",
                                         floor_touched=self._robot_floor)
        elif self.reward_version == HS7_VERSION:
            # hs7 pays the gain over the episode-best level (reward_hs7.py); the best is a potential latch.
            reward, terms = best_progress_reward(self._potential.gain(self._phi), success=j.success,
                                                 failed=failed, floor_touched=self._robot_floor)
        else:
            reward, terms = compute_step_reward(self._phi, success=j.success, failed=failed,
                                                floor_touched=self._robot_floor)
        # Built after the potential update so the privileged references match this step's Phi.
        obs = self._observation(q_obs_prev, facts)
        self._max_stage = max(self._max_stage, potential.stage)
        self._reached_grasp |= facts.both_jaws
        self._both_jaw_substeps += facts.both_jaw_substeps
        self._both_jaw_steps += facts.both_jaws
        self._reached_place |= j.lifted and j.resting_inside
        self._reached_release |= j.lifted and j.resting_inside and j.released
        if (
            self.visited_state_resets
            and potential.stage > max(self._start_stage, self._archived_stage)
            and not (j.terminated or j.done)
            # A start must still allow a valid success: no floor contact so far, and time left for
            # at least the PDF 2 s hold.
            and not self._robot_floor
            and not j.collision  # pbt1: collisions no longer end the episode
            and j.floor_run == 0  # hs13: a restart never starts inside a floor-contact run
            and MAX_STEPS - j.n_steps >= HOLD_STEPS_REQUIRED
            and (potential.stage not in self._potential.grasp_stages or not self.confirm_grasp_at_archive
                 or self._both_jaws_at_saved_pose())
        ):
            # A one-sample touch can score stage 2 but need not provide a usable grasp at reset.
            self.stage_archive.setdefault(potential.stage, []).append(self._snapshot(obs))
            self._archived_stage = potential.stage

        for key, value in terms.items():
            self._ep_terms[key] = self._ep_terms.get(key, 0.0) + float(value)
        self._ep_drag_mm += float(facts.robot_floor_drag_mm)
        self._ep_h_peak = max(self._ep_h_peak, float(getattr(self._potential, "h_peak", 0.0)))
        info = {
            **self._scene_info(),
            "is_success": success_ok,
            "is_success_rule": success_ok,
            "task_done": j.success,  # pbt1: also a success after a collision or floor contact
            "failure_reason": j.failure_reason,
            "has_lifted": j.lifted,
            "lift_reset_count": j.lift_reset_count,
            "hold_steps": j.hold_steps,
            "resting_inside": j.resting_inside,
            "fully_released": j.released,
            "retreated": j.retreated,
            "both_jaws": facts.both_jaws,
            "fixed_jaw_contact": facts.fixed_jaw,
            "moving_jaw_contact": facts.moving_jaw,
            "both_jaw_substeps": facts.both_jaw_substeps,
            "airborne_grasp_substeps": facts.airborne_grasp_substeps,
            # B8 metric: share of the physics substeps of the both-jaw steps that kept both jaws on.
            "both_jaw_substep_frac": (
                self._both_jaw_substeps / (FRAME_SKIP * self._both_jaw_steps) if self._both_jaw_steps else None
            ),
            "robot_cube_contact": facts.robot_cube,
            "margin_mm": facts.margin_mm,
            "final_yaw_deg": float(np.degrees(self.mon.cube_yaw(self.data))),
            "elapsed_time_s": float(self.data.time),
            "elapsed_steps": j.n_steps,
            "any_robot_obstacle": facts.robot_obstacle,
            "any_robot_floor": facts.robot_floor,
            "any_monitor_hit": facts.robot_monitor,
            "any_other_obstacle": facts.other_obstacle,
            "episode_collision": j.collision,
            "episode_robot_floor": self._robot_floor,
            "floor_touch_steps": j.floor_touch_steps,
            "max_floor_run": j.max_floor_run,
            "episode_monitor_hit": self._monitor_hit,
            "min_monitor_clear_mm": self._min_monitor_clear_mm,
            "step_min_monitor_clear_mm": clearance_mm,
            "ik_rejected": res.ik_rejected,
            "collision_rejected": res.collision_rejected,
            "out_of_workspace": j.out_of_workspace,
            "stage_idx": potential.stage,
            "max_stage_reached": self._max_stage,
            "reached_grasp": self._reached_grasp,
            # v20 metric: both jaws on the cube while it is between the jaws.
            "reached_enclosed_grasp": self._reached_enclosed_grasp,
            # v21 same-sample facts (both jaws on the cube and the cube in the wedge in one sample).
            "enclosed_grasp_substeps": facts.enclosed_grasp_substeps,
            "enclosed_airborne_substeps": facts.enclosed_airborne_substeps,
            "longest_enclosed_run": facts.longest_enclosed_run,
            "step_end_enclosed": bool(facts.both_jaws and between_jaws),
            "reached_same_sample_enclosed_grasp": self._reached_same_sample_enclosed,
            "reached_lift": j.ever_lifted,
            # pbt7: 40 mm lift within 10 mm of the spawn (reward_pbt7.LiftInPlacePotential)
            "lifted_in_place": bool(getattr(self._potential, "lifted_in_place", False)),
            "grasp_depth_m": self._grasp_depth_m,
            "release_displacement_m": self._grasp_penalties.release_displacement_m,
            "reached_place": self._reached_place,
            "reached_release": self._reached_release,
            "phi_prev": prev_phi,
            "phi": self._phi,
            "reward_terms": terms,
            "potential_terms": potential.terms,
            "episode_terms": dict(self._ep_terms),
            "episode_drag_mm": self._ep_drag_mm,
            "episode_h_peak_mm": 1000.0 * self._ep_h_peak,
        }
        terminated = j.terminated and not (self._cube_out_bootstraps and j.failure_reason == "out_of_workspace")
        return obs, reward, terminated, j.done and not terminated, info

    def render_camera(self, camera_name: str = "top_view") -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def render(self) -> np.ndarray | None:
        return self.render_camera()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
