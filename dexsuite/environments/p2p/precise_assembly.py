"""PreciseAssembly on Franka + LEAP in Genesis: a port of their ``PreciseAssemblyEnv`` (play2perfect @ f67ef45,
isaacsimenvs/tasks/precise_assembly/), on the P2P tasks spec's box-built problems (``_problems``).

Same structure as theirs: Play with one object and a kinematic receptive fixture placed at random on the table,
the goals the problem's insertion subgoals in the fixture frame (goal_mode ``preInsertAndFinal``: pre-insert,
then final), a fixed success tolerance (insertion_success_tolerance x keypoint_scale) instead of Play's
curriculum, at most ``len(goals)`` successes, then (``enable_retract``) a retract phase rewarded for moving the
fingertips away while the object stays at the goal. Their random-goal and transport modes are kept as config
fields but only ``preInsertAndFinal`` without random goals is built and checked here (their default).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from dexsuite.core.registry import register_env

from . import _franka_leap as fl
from ._blocks import OBJECT_BASE_SIZE
from ._math import quat_apply, quat_from_angle_axis, quat_mul, random_orientation
from ._problems import PROBLEMS, write_urdf
from .play import TABLE_SIZE, PlayCfg, P2PPlayEnv, TerminationCfg, apply_overrides


@dataclass
class PreciseAssemblyCfg:
    problem: str = "bigpeg.tol10mm"
    goal_mode: str = "preInsertAndFinal"
    #: None: the tasks spec's rule (section 1, 12-04): +-(the table's half-length - the fixture's half-length along x
    #: - 5 mm), so the fixture never hangs past the edge (bigpeg 10 mm: +-0.1725 m as lane T's T5; the flip pocket
    #: +-0.1385). Their own +-0.1875 was sized for their 80 mm hole; lane D's port used it for every problem.
    hole_x_range: tuple | None = None
    hole_y_range: tuple = (-0.1, 0.1)
    hole_yaw_range_deg: float = 0.0
    goal_xy_obs_noise: float = 0.002
    goal_yaw_obs_noise_deg: float = 0.0
    random_goal_fraction: float = 0.0
    random_goal_max_successes: int = 5
    lift_bonus_fade_threshold: float = 2.0
    insertion_success_tolerance: float | None = None  # None: the problem's (0.01)
    enable_retract: bool = True
    retract_reward_scale: float = 1.0
    retract_distance_threshold: float = 0.1
    retract_success_bonus: float = 1000.0
    retract_success_tolerance: float = 0.005
    force_lift_reward_active: bool = False
    enable_dropped_on_table_term: bool = False
    dropped_on_table_z_margin: float = 0.05
    dropped_on_table_ft_distance: float = 0.15


@dataclass
class PreciseAssemblyEnvCfg(PlayCfg):
    precise_assembly: PreciseAssemblyCfg = field(default_factory=PreciseAssemblyCfg)


def _default_pa_cfg() -> PreciseAssemblyEnvCfg:
    cfg = PreciseAssemblyEnvCfg()
    # Their PreciseAssembly.yaml termination section.
    cfg.termination = TerminationCfg(
        episode_length=600, success_tolerance=0.075, target_success_tolerance=0.01, success_steps=10,
        max_consecutive_successes=2,
    )
    return cfg


def _xyzw_to_wxyz(q):
    return torch.cat((q[..., 3:4], q[..., 0:3]), dim=-1)


@register_env("p2p_precise_assembly")
class P2PPreciseAssemblyEnv(P2PPlayEnv):
    def _default_cfg(self):
        return _default_pa_cfg()

    def __init__(self, *, num_envs=None, cfg=None, **kw):
        if cfg is not None and not isinstance(cfg, PreciseAssemblyEnvCfg):
            cfg = apply_overrides(_default_pa_cfg(), cfg)
        pa = (cfg or _default_pa_cfg()).precise_assembly
        if pa.goal_mode != "preInsertAndFinal" or pa.random_goal_fraction > 0.0:
            raise NotImplementedError("only goal_mode preInsertAndFinal without random goals is ported")
        self.problem = PROBLEMS[pa.problem]
        if pa.insertion_success_tolerance is None:
            pa.insertion_success_tolerance = self.problem.insertion_success_tolerance
        if pa.hole_x_range is None:
            half = max(abs(b.pos[0]) + b.size[0] / 2 for b in self.problem.fixture_boxes)
            r = round(TABLE_SIZE[0] / 2 - half - 0.005, 6)
            pa.hole_x_range = (-r, r)
        super().__init__(num_envs=num_envs, cfg=cfg or _default_pa_cfg(), **kw)
        self._configure_problem_buffers()

    # -- scene -------------------------------------------------------------------------------------------

    def _object_morphs(self):
        from ._blocks import BlockPool

        bbox = np.array([self.problem.object_bbox])
        self.pool = BlockPool(sizes=bbox, densities=np.array([self.problem.object_density]), masses=np.array([self.problem.object_mass]),
                              inertias=np.zeros((1, 3)))
        z = self.cfg.reset.table_reset_z + self.cfg.reset.table_object_z_offset
        path = write_urdf(self.problem.name.replace(".", "_") + "_object", self.problem.object_boxes, density=self.problem.object_density)
        return [self.gs.morphs.URDF(file=path, pos=(0.0, 0.0, z), fixed=False)]

    def _add_task_entities(self) -> None:
        gs = self.gs
        c = self.cfg.reset
        self.table = self.scene.add_entity(
            gs.morphs.Box(size=TABLE_SIZE, pos=(c.table_reset_xy[0], c.table_reset_xy[1], c.table_reset_z), fixed=True,
                         batch_fixed_verts=True),
            material=gs.materials.Rigid(friction=fl.FRICTION_TABLE),
        )
        self.object = self.scene.add_entity(
            self._object_morphs()[0],
            material=gs.materials.Rigid(friction=fl.FRICTION_OBJECT),
            surface=gs.surfaces.Default(color=(0.2, 0.4, 0.9)),
        )
        self.n_variants = 1
        fx = write_urdf(self.problem.name.replace(".", "_") + "_fixture", self.problem.fixture_boxes)
        top = c.table_reset_z + TABLE_SIZE[2] / 2
        self.hole = self.scene.add_entity(
            gs.morphs.URDF(file=fx, pos=(0.0, 0.0, top + self.problem.hole_z_offset), fixed=True,
                           batch_fixed_verts=True),
            material=gs.materials.Rigid(friction=fl.FRICTION_OBJECT),
            surface=gs.surfaces.Default(color=(0.6, 0.6, 0.6)),
        )

    def _add_goal_viz(self) -> None:
        gs = self.gs
        path = write_urdf(self.problem.name.replace(".", "_") + "_goal", self.problem.object_boxes, density=self.problem.object_density)
        m = gs.morphs.URDF(file=path, pos=(0.0, 0.0, 1.0), fixed=False, collision=False)
        self.goal_viz = self.scene.add_entity(
            m, material=gs.materials.Rigid(gravity_compensation=1.0),
            surface=gs.surfaces.Default(color=(0.1, 0.8, 0.1), opacity=0.4),
        )

    def _set_per_env_object_inertia(self) -> None:
        return  # one object, its URDF's own inertial

    # -- buffers -------------------------------------------------------------------------------------------

    def _allocate_state_buffers(self) -> None:
        super()._allocate_state_buffers()
        N, dev = self.num_envs, self.device
        bbox = torch.tensor(self.problem.object_bbox, device=dev, dtype=torch.float32)
        # their cfg.assets.object_scale is the object's extents / object_base_size
        self._object_scale_per_env = (bbox / OBJECT_BASE_SIZE).expand(N, -1).contiguous()
        rew = self.cfg.reward
        corners = torch.tensor(((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)), device=dev, dtype=torch.float32)
        self._keypoint_offsets = corners.unsqueeze(0) * (
            self._object_scale_per_env * rew.object_base_size * rew.keypoint_scale * 0.5
        ).unsqueeze(1)
        self._object_mass = torch.full((N, 1), self.problem.object_mass, device=dev)

    def _configure_problem_buffers(self) -> None:
        N, dev = self.num_envs, self.device
        poses = torch.tensor(self.problem.insert_pose_rel_receptive, dtype=torch.float32, device=dev)
        self._insert_pos_rel = poses[:, 0:3].contiguous()
        self._insert_quat_wxyz = _xyzw_to_wxyz(poses[:, 3:7]).contiguous()
        self._num_total_insertion_goals = len(self.problem.insert_pose_rel_receptive)
        self.cfg.termination.max_consecutive_successes = self._num_total_insertion_goals
        self.hole_pos = torch.zeros(N, 3, device=dev)
        self.hole_quat_wxyz = torch.zeros(N, 4, device=dev)
        self.hole_quat_wxyz[:, 0] = 1.0
        self.is_random_goal_env = torch.zeros(N, dtype=torch.bool, device=dev)
        self.env_max_goals = torch.full((N,), self._num_total_insertion_goals, dtype=torch.long, device=dev)
        self.prev_episode_env_max_goals = self.env_max_goals.clone()
        pa = self.cfg.precise_assembly
        self.insertion_success_tolerance = float(pa.insertion_success_tolerance)
        self.retract_success_bonus = float(int(pa.random_goal_max_successes) * self.cfg.reward.reach_goal_bonus)
        self.lift_bonus_active = True
        self.retract_phase = torch.zeros(N, dtype=torch.bool, device=dev)
        self.retract_succeeded = torch.zeros_like(self.retract_phase)
        self._just_entered_retract = torch.zeros_like(self.retract_phase)
        self._just_retracted = torch.zeros_like(self.retract_phase)
        self.goal_pos_obs_noise = torch.zeros(N, 3, device=dev)
        fields = list(self.cfg.obs.obs_list)
        from .play import obs_field_sizes

        sizes = obs_field_sizes()
        start = 0
        self._goal_kp_obs_slice = None
        for f in fields:
            if f == "keypoints_rel_goal":
                self._goal_kp_obs_slice = slice(start, start + sizes[f])
            start += sizes[f]
        self._table_half_height = TABLE_SIZE[2] / 2
        self._pa_ready = True

    # -- resets ---------------------------------------------------------------------------------------------

    def _reset_idx(self, env_ids) -> None:
        if getattr(self, "_pa_ready", False):
            self.prev_episode_env_max_goals[env_ids] = self.env_max_goals[env_ids]
        super()._reset_idx(env_ids)
        if getattr(self, "_pa_ready", False):
            self._reset_peg_episode(env_ids)

    def reset(self):
        if not getattr(self, "_pa_ready", False):
            self._configure_problem_buffers()
        return super().reset()

    def _reset_object_pose(self, env_ids) -> None:
        if self.problem.start_mode != "upright_yaw" or self.cfg.reset.fixed_start_pose is not None:
            return super()._reset_object_pose(env_ids)
        cfg = self.cfg.reset
        n = env_ids.numel()
        noise = torch.empty(n, 3, device=self.device).uniform_(-1.0, 1.0)
        pos = torch.stack(
            (
                cfg.table_reset_xy[0] + noise[:, 0] * cfg.reset_position_noise_x,
                cfg.table_reset_xy[1] + noise[:, 1] * cfg.reset_position_noise_y,
                self._table_z_per_env[env_ids] + cfg.table_object_z_offset + noise[:, 2] * cfg.reset_position_noise_z,
            ),
            dim=-1,
        )
        yaw = (torch.rand(n, device=self.device) * 2 - 1) * math.pi  # tasks spec 4: base down, yaw uniform +-180
        z = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(n, -1)
        quat = quat_from_angle_axis(yaw, z)
        self._write_object_pose(env_ids, pos, quat)
        self._object_init_z[env_ids] = pos[:, 2]

    def _write_hole(self, env_ids) -> None:
        gi, order = self._gsorted(env_ids)
        self.hole.set_pos(self.hole_pos[env_ids][order], envs_idx=gi)
        self.hole.set_quat(self.hole_quat_wxyz[env_ids][order], envs_idx=gi)

    def _reset_peg_episode(self, env_ids) -> None:
        """Their _reset_peg_episode (insertion envs only, no prelude)."""
        n = env_ids.numel()
        pa = self.cfg.precise_assembly
        self.env_max_goals[env_ids] = self._num_total_insertion_goals
        table_top_z = self._table_z_per_env[env_ids] + self._table_half_height
        tx, ty = (float(v) for v in self.cfg.reset.table_reset_xy)
        self.hole_pos[env_ids, 0] = tx + torch.empty(n, device=self.device).uniform_(*pa.hole_x_range)
        self.hole_pos[env_ids, 1] = ty + torch.empty(n, device=self.device).uniform_(*pa.hole_y_range)
        self.hole_pos[env_ids, 2] = table_top_z + self.problem.hole_z_offset
        if pa.hole_yaw_range_deg > 0.0:
            yaw = (torch.rand(n, device=self.device) * 2 - 1) * pa.hole_yaw_range_deg * (math.pi / 180.0)
            z = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(n, -1)
            hq = quat_from_angle_axis(yaw, z)
        else:
            hq = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(n, -1).contiguous()
        self.hole_quat_wxyz[env_ids] = hq
        self._write_hole(env_ids)
        self.goal_pos_obs_noise[env_ids] = 0.0
        if pa.goal_xy_obs_noise > 0.0:
            self.goal_pos_obs_noise[env_ids, 0:2] = torch.empty(n, 2, device=self.device).uniform_(
                -pa.goal_xy_obs_noise, pa.goal_xy_obs_noise
            )
        self.retract_phase[env_ids] = False
        self.retract_succeeded[env_ids] = False
        self._just_entered_retract[env_ids] = False
        self._just_retracted[env_ids] = False
        self._clear_goal_trackers(env_ids)
        self._write_goal_pose(env_ids)

    def _write_goal_pose(self, env_ids) -> None:
        sub = (self._successes[env_ids] % self.env_max_goals[env_ids]).long()
        hq = self.hole_quat_wxyz[env_ids]
        self.goal_pos[env_ids] = self.hole_pos[env_ids] + quat_apply(hq, self._insert_pos_rel[sub])
        self.goal_rot[env_ids] = quat_mul(hq, self._insert_quat_wxyz[sub])

    def _reset_goal_pose(self, env_ids, mode: str) -> None:
        if getattr(self, "_pa_ready", False):
            self._write_goal_pose(env_ids)
        else:
            super()._reset_goal_pose(env_ids, mode)

    # -- success, dones, rewards, obs -----------------------------------------------------------------------

    def _object_is_plain_box(self) -> bool:
        """Decision 20: one box (the big peg), as lane TI's rule (one link, one box collision); not the flip block."""
        return len(self.problem.object_boxes) == 1

    def _keypoint_success_tolerance_m(self):
        return self.insertion_success_tolerance * self.cfg.reward.keypoint_scale

    def _curriculum_eligible_mask(self):
        return None

    def _wrench_dr_active_mask(self):
        return ~self.retract_phase if getattr(self, "_pa_ready", False) else None

    def _get_dones(self):
        self._update_tolerance_curriculum()
        self._compute_intermediate_values()
        pa = self.cfg.precise_assembly
        is_success = self._is_success.clone()
        if pa.enable_retract:
            is_success &= ~self.retract_phase
        self._is_success = is_success
        self._successes += is_success.long()
        self._successes.copy_(torch.minimum(self._successes, self.env_max_goals))
        success_ids = is_success.nonzero(as_tuple=False).squeeze(-1)
        if success_ids.numel() > 0:
            self.episode_length_buf[success_ids] = 0
        self._just_entered_retract[:] = False
        self._just_retracted[:] = False
        if pa.enable_retract:
            just_entered = (self._successes >= self.env_max_goals) & ~self.retract_phase & ~self.is_random_goal_env
            self._just_entered_retract.copy_(just_entered)
            self.retract_phase |= just_entered
            object_at_goal = self._keypoints_max_dist <= pa.retract_success_tolerance * self.cfg.reward.keypoint_scale
            mean_ft = self._curr_fingertip_distances.mean(dim=-1)
            just_retracted = (mean_ft > pa.retract_distance_threshold) & self.retract_phase & ~self.retract_succeeded & object_at_goal
            self._just_retracted.copy_(just_retracted)
            self.retract_succeeded |= just_retracted
        if success_ids.numel() > 0:
            next_goal = is_success & (self._successes < self.env_max_goals) & ~self.retract_phase
            ids = next_goal.nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() > 0:
                self._clear_goal_trackers(ids)
                self._write_goal_pose(ids)
        fall = self.obj_pos[:, 2] < 0.1
        if pa.enable_retract:
            max_successes = self.retract_succeeded | ((self._successes >= self.env_max_goals) & self.is_random_goal_env)
            hand_far = (self._curr_fingertip_distances.max(dim=-1).values > 1.5) & ~self.retract_phase
        else:
            max_successes = self._successes >= self.env_max_goals
            hand_far = self._curr_fingertip_distances.max(dim=-1).values > 1.5
        if pa.enable_dropped_on_table_term:
            top = self._table_z_per_env + self._table_half_height
            dropped = (self.obj_pos[:, 2] < top + pa.dropped_on_table_z_margin) & (
                self._curr_fingertip_distances.mean(dim=-1) > pa.dropped_on_table_ft_distance
            ) & ~self.retract_phase
        else:
            dropped = torch.zeros_like(fall)
        terminated = fall | max_successes | hand_far | dropped
        truncated = self.episode_length_buf >= self.max_episode_length
        self._termination_reasons = {"fall": fall, "max_successes": max_successes, "hand_far": hand_far,
                                     "dropped": dropped, "timeout": truncated}
        return terminated, truncated

    def _get_rewards(self):
        reward = self._compute_rewards()
        pa = self.cfg.precise_assembly
        mean_rg_eps = 0.0  # no random-goal envs
        if self.lift_bonus_active and mean_rg_eps >= float(pa.lift_bonus_fade_threshold):
            self.lift_bonus_active = False
        if self.lift_bonus_active and pa.force_lift_reward_active:
            lift_mask = torch.ones(self.num_envs, device=self.device)
        elif self.lift_bonus_active:
            lift_mask = self.is_random_goal_env.float()
        else:
            lift_mask = torch.zeros(self.num_envs, device=self.device)
        lr, lb = self._reward_terms["lifting_rew"], self._reward_terms["lift_bonus_rew"]
        reward = reward - lr - lb + lr * lift_mask + lb * lift_mask
        self._reward_terms["lifting_rew"] = lr * lift_mask
        self._reward_terms["lift_bonus_rew"] = lb * lift_mask
        self._reward_terms["total_reward"] = reward
        self.extras["lift_bonus_active"] = float(self.lift_bonus_active)
        if pa.enable_retract:
            at_goal = (self._keypoints_max_dist <= pa.retract_success_tolerance * self.cfg.reward.keypoint_scale).float()
            mean_ft = self._curr_fingertip_distances.mean(dim=-1)
            retract_rew = (mean_ft * pa.retract_reward_scale * at_goal + self._just_retracted.float() * self.retract_success_bonus) * self.retract_phase.float()
            already = self.retract_phase & ~self._just_entered_retract
            pen = self._reward_terms["kuka_actions_penalty"] + self._reward_terms["hand_actions_penalty"]
            reward = torch.where(already, pen + retract_rew, reward)
            self._reward_terms["retract_rew"] = retract_rew
            self._reward_terms["total_reward"] = reward
            self.extras["retract_phase_ratio"] = self.retract_phase.float().mean()
            self.extras["retract_success_ratio"] = self.retract_succeeded.float().mean()
        self._log_step_metrics()
        ratio = self._successes.float() / self.env_max_goals.clamp_min(1).float()
        ef = self.extras.setdefault("episode_final", {})
        ef["success_ratio"] = ratio
        ef["all_goals_hit"] = (self._successes >= self.env_max_goals).float()
        if pa.enable_retract:
            ef["retract_success"] = self.retract_succeeded.float()
        prev = self._prev_episode_successes.float() / self.prev_episode_env_max_goals.clamp_min(1).float()
        self.extras["success_ratio"] = prev.mean()
        self.extras["all_goals_hit_ratio"] = (self._prev_episode_successes >= self.prev_episode_env_max_goals).float().mean()
        self.extras["insertion_success_tolerance"] = float(pa.insertion_success_tolerance)
        return reward

    def _get_observations(self):
        obs = self._build_observations()
        if self._goal_kp_obs_slice is not None:
            pol = obs["policy"]
            pol[:, self._goal_kp_obs_slice].view(self.num_envs, -1, 3).sub_(self.goal_pos_obs_noise.unsqueeze(1))
            clip = self.cfg.obs.clamp_abs_observations
            obs["policy"] = pol.clamp(-clip, clip)
        return obs
