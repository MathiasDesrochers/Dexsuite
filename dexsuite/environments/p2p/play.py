"""Play on Franka + LEAP in Genesis: a port of their ``PlayEnv`` (play2perfect @ f67ef45).

Their env is an Isaac Lab ``DirectRLEnv`` whose task math lives in ``isaacsimenvs/tasks/play/utils/``
(``action_utils``, ``obs_utils``, ``reward_utils``, ``reset_utils``, ``termination_utils``,
``goal_sampling``, ``logging_utils``). This file keeps that math line by line (each function says which of
theirs it ports) and keeps DirectRLEnv's step order: actions -> ``decimation`` physics steps -> dones
(goal hits resample the goal) -> rewards -> reset of done envs -> observations.

What changes, and why (also in the lane D sheet):
- **The robot:** DexSuite's ``franka`` + ``leap`` with the P2P robot spec's drives (``_franka_leap``), 23 joints,
  4 fingertips (their KUKA + Sharpa: 29 and 5).
- **The objects:** the spec's 1,000-block play set, one block per env, env ``i`` getting block ``i % 1000`` as
  their round-robin does. Genesis 0.4.3 builds them as one heterogeneous entity (a box variant per block); it
  hands variants to envs in contiguous chunks, so this env keeps a fixed permutation between its env order
  (theirs) and Genesis' (``_g``). Per-block density: Genesis gives the entity one density, so each env's
  mass, inertia and inverse weight are rescaled after the build to the block's own density.
- **Env origins:** Genesis' parallel envs share one frame, so every ``env_origins`` term is zero.
- **Friction:** the spec's pairs under Genesis' max(a, b) (fingertips 1.0, the rest 0.5), noslip on.
- **Goal object:** a pose in tensors (their kinematic GoalViz only carries the pose); drawn only in clips.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from dexsuite.core.registry import register_env

from . import _franka_leap as fl
from ._blocks import OBJECT_BASE_SIZE, block_pool
from ._box_symmetry import nearest_goal_rot
from ._math import (
    quat_apply,
    quat_from_angle_axis,
    quat_mul,
    random_orientation,
    to_xyzw,
)

# Their obs_utils constants
NUM_KEYPOINTS = 4
KEYPOINT_CORNERS = ((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1))
TABLE_SIZE = (0.475, 0.4, 0.3)  # their assets/urdf/table_narrow.urdf


# ------------------------------------------------------------------------------------------------------
# Config: their PlayEnvCfg sections with Play.yaml's values (cfg/task/Play.yaml), same keys.
# ------------------------------------------------------------------------------------------------------


def _classic_narrowphase() -> None:
    """Genesis' collider picks its narrow phase in __init__, just before _init_collision_fields(): force the classic
    (CPU) path on the GPU by switching the flag off at that point. Process-wide, once."""
    from genesis.engine.solvers.rigid.collider.collider import Collider

    if getattr(Collider, "_p2p_classic_narrowphase", False):
        return
    orig = Collider._init_collision_fields

    def _init(self, *a, **k):
        self._use_split_narrowphase = False
        return orig(self, *a, **k)

    Collider._init_collision_fields = _init
    Collider._p2p_classic_narrowphase = True


@dataclass
class SimCfg:
    dt: float = 1.0 / 120.0  # Play.yaml sim.dt
    decimation: int = 2  # Play.yaml decimation
    episode_length_s: float = 10.0
    noslip_iterations: int = 10  # noslip on (plan decision 2); 10 as PTL's lab preset
    constraint_iterations: int = 50  # Genesis' default
    #: Genesis reserves 5 contacts per pair and noslip a dense (4 x contacts + ~100)^2 matrix per env (150 MB at
    #: its default 300 pairs, so 4,096 envs can't build). Measured (lane D, 12-04, CPU): at most 12 contacts per env
    #: in random Play, 20 in the scripted close and lift, whose results at 16 pairs equal those at 300.
    max_collision_pairs: int = 16
    #: True: Genesis drops no self-collision pair on its own, so the robot spec's list (section 5) is the filter
    #: (Genesis' default drops every pair overlapping at qpos0). Lane TD, TD0 (12-05).
    enable_neutral_collision: bool = True
    #: Genesis' broad-phase buffer per env = max_collision_pairs x this (its default 8 gives 128 candidate pairs, which
    #: overflowed at 12,288 envs, lane D's D5). Lane TD, TD1 (12-05): see the sheet for the measured need.
    #: PhysX caps a rigid body's angular speed (its default for a rigid dynamic: 100 rad/s; their object sets none).
    #: Genesis 0.4.3 has no cap: a block knocked to ~350 rad/s spins up without any contact until the constraint
    #: solver returns NaN and the whole run raises (lane TD, 12-05, random-action Play on md's CPU). So the port caps
    #: the object's angular speed after every physics step. 0 turns it off.
    object_max_angular_velocity: float = 100.0
    #: Genesis 0.4.3 on CUDA runs a "split" narrow phase (work queues, fixed thread pools); on the CPU the classic one.
    #: With the split one a 1,536-env PreciseAssembly step hung in the constraint solver at multiplier 16 (lane TD,
    #: hormoz, 12-05). False forces the classic path on the GPU too (the CPU's, which ran every check).
    gpu_split_narrowphase: bool = False  # lane TD runs the classic path (see above)
    collision_broad_phase_multiplier: int = 16
    #: Genesis substeps per physics step (lane G, G4): its contact time constant has a floor of 2 x the substep, 16.7 ms at
    #: 1/120 s with 1 substep; 2 gives 8.3 ms (as dt 1/240) at the same control loop. External forces persist across
    #: substeps (Genesis clears them after the step). 1 = the port as before.
    substeps: int = 1


@dataclass
class AssetsCfg:
    num_blocks: int = 1000  # tasks spec 2
    blocks_seed: int = 42
    shuffle_assets: bool = True
    block_size_min: tuple = (0.06, 0.03, 0.03)
    block_size_max: tuple = (0.16, 0.07, 0.07)
    #: Tasks spec 1-2 (12-05): each block weighs its print, PLA with a 0.8 mm shell and an infill in this range.
    block_infill_range: tuple = (0.10, 0.15)
    #: The rule before 12-05 (300-500 kg/m^3); used only when block_infill_range is None.
    block_density_range: tuple = (300.0, 500.0)


@dataclass
class ObsCfg:
    state_list: tuple = (
        "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "palm_vel",
        "object_rot", "object_vel", "fingertip_pos_rel_palm", "keypoints_rel_palm",
        "keypoints_rel_goal", "object_scales", "closest_keypoint_max_dist",
        "closest_fingertip_dist", "lifted_object", "progress", "successes", "reward",
    )
    obs_list: tuple = (
        "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot",
        "object_rot", "fingertip_pos_rel_palm", "keypoints_rel_palm",
        "keypoints_rel_goal", "object_scales",
    )
    clamp_abs_observations: float = 10.0


@dataclass
class ActionCfg:
    arm_moving_average: float = 0.1
    hand_moving_average: float = 0.1
    dof_speed_scale: float = 1.5


@dataclass
class RewardCfg:
    keypoint_rew_scale: float = 200.0
    keypoint_scale: float = 1.5
    object_base_size: float = 0.04
    fixed_size: tuple = (0.141, 0.03025, 0.0271)
    fixed_size_keypoint_reward: bool = True
    lifting_rew_scale: float = 20.0
    lifting_bonus: float = 300.0
    lifting_bonus_threshold: float = 0.15
    distance_delta_rew_scale: float = 50.0
    reach_goal_bonus: float = 1000.0
    kuka_actions_penalty_scale: float = 0.03
    hand_actions_penalty_scale: float = 0.003
    fingertip_distance_from_pad: bool = False
    #: Decision 18 (12-07): subtracted from the reward at the step the fall termination fires (the block below 0.1 m,
    #: off the table). 0 = theirs (their port dropped the legacy fallPenalty). The test round's 'fall' arm: 300.
    fall_penalty: float = 0.0


@dataclass
class ResetCfg:
    reset_position_noise_x: float = 0.1
    reset_position_noise_y: float = 0.1
    reset_position_noise_z: float = 0.02
    fixed_start_pose: Any = None
    reset_dof_pos_random_interval_arm: float = 0.1
    #: Decision 18 (lane TD's Q6): a scale per arm joint (joint1..7) on the arm noise above; all 1 = theirs. Their noise
    #: moves each joint 10 % of the way to a random point of its range, so at the table-mounted base (joint 3 at -1.48 of
    #: +-2.90) about 17-21 % of resets start with the hand on the table, joint 3's noise alone 23 % (Genesis, 512 resets);
    #: joint 3 at 0.5 brings it to 0.6-0.8 %. A tuple of 7, or a string "1,1,0.5,1,1,1,1".
    reset_dof_pos_arm_scales: Any = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    reset_dof_pos_random_interval_fingers: float = 0.1
    reset_dof_vel_random_interval: float = 0.5
    table_reset_z: float = 0.38
    table_reset_z_range: float = 0.01
    table_object_z_offset: float = 0.25
    table_reset_xy: tuple = (0.0, 0.0)
    goal_sampling_type: str = "delta"
    delta_goal_distance: float = 0.1
    delta_rotation_degrees: float = 90.0
    target_volume_mins: tuple = (-0.35, -0.2, 0.6)
    target_volume_maxs: tuple = (0.35, 0.2, 0.95)
    target_volume_region_scale: float = 1.0
    fixed_goal_pose: Any = None


@dataclass
class TerminationCfg:
    episode_length: int = 600
    success_tolerance: float = 0.02
    target_success_tolerance: float = 0.01
    eval_success_tolerance: Any = None
    success_steps: int = 10
    max_consecutive_successes: int = 50
    force_consecutive_near_goal_steps: bool = False
    tolerance_curriculum_increment: float = 0.9
    tolerance_curriculum_interval: int = 3000
    tolerance_curriculum_success_threshold: float = 3.0


@dataclass
class DomainRandomizationCfg:
    use_obs_delay: bool = True
    obs_delay_max: int = 3
    use_action_delay: bool = True
    action_delay_max: int = 3
    use_object_state_delay_noise: bool = True
    object_state_delay_max: int = 10
    object_state_xyz_noise_std: float = 0.01
    object_state_rotation_noise_degrees: float = 5.0
    object_scale_noise_multiplier_range: tuple = (1.0, 1.0)
    joint_velocity_obs_noise_std: float = 0.1
    force_scale: float = 20.0
    force_prob_range: tuple = (0.001, 0.1)
    force_decay: float = 0.0
    force_decay_interval: float = 0.08
    force_only_when_lifted: bool = True
    torque_scale: float = 2.0
    torque_prob_range: tuple = (0.001, 0.1)
    torque_decay: float = 0.0
    torque_decay_interval: float = 0.08
    torque_only_when_lifted: bool = True


@dataclass
class RobotCfg:
    #: The hand's training ranges (robot spec 3, decision 13, 12-06): "A" (main, both sims), "B" (Isaac's variant),
    #: "maker" (the MJCF's physical ranges, what every run used before 12-06).
    hand_ranges: str = "A"
    #: "old" (0, 0.4, 0.2) m, identity, the pilots' base; "table" the table-mounted one (robot spec 5-6, decision 17's
    #: long runs): sets base_pos, base_quat and arm_default_q together. "" keeps the three fields as given (= old).
    base: str = ""
    base_pos: tuple = fl.BASE_POS
    base_quat: tuple = fl.BASE_QUAT
    arm_default_q: tuple = fl.ARM_DEFAULT_Q
    #: The torque cap on every hand joint, N m (robot spec 4: 0.23, an estimate at 450 mA). Decision 18's 'str' arm: 0.46.
    hand_effort_limit: float = fl.HAND_EFFORT
    self_collision: bool = True  # Genesis' default; their KUKA Play has it off (question for the overview)
    #: What the hand collides with (lane G, G6): "boxes" (the MJCF's, the default) or "hulls" (Isaac's convex hulls,
    #: with Isaac's decision-12 filter pairs md-bs). See _franka_leap.HAND_COLLISIONS.
    hand_collision: str = "boxes"
    #: How the hand's position drive is integrated (lane G, step 7; P2P code review section 3). "implicit": Genesis' own
    #: position control (the default, every run before), whose integrator adds kv x dt to each position-controlled joint's
    #: inertia, so a finger saturated at the cap accelerates at about 57 % of torque / inertia at 1/120 s. "explicit": the
    #: same law, kp (target - q) - kv qdot clamped to the force range, computed here every physics step and applied as a
    #: force command (Genesis adds no kv x dt for forced joints), as PhysX clamps its drive. The arm stays implicit.
    hand_drive: str = "implicit"
    #: Decision 20 (the round's 'soft' arm: 0.86): the hand's drive stiffness, N m/rad on all 16 joints; <= 0 (-1) = the
    #: spec's 3.0. Damping and the cap unchanged. Lane TI's env.hand_stiffness.
    hand_stiffness: float = -1.0


@dataclass
class RenderCfg:
    enabled: bool = False
    res: tuple = (640, 480)
    eye: tuple = (0.5, -1.5, 1.2)  # their PlayEnvCfg.viewer
    lookat: tuple = (0.0, 0.4, 0.5)
    fov: float = 40.0
    show_goal: bool = True


@dataclass
class PlayCfg:
    num_envs: int = 4096
    sim: SimCfg = field(default_factory=SimCfg)
    assets: AssetsCfg = field(default_factory=AssetsCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)
    action: ActionCfg = field(default_factory=ActionCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    reset: ResetCfg = field(default_factory=ResetCfg)
    termination: TerminationCfg = field(default_factory=TerminationCfg)
    domain_randomization: DomainRandomizationCfg = field(default_factory=DomainRandomizationCfg)
    robot: RobotCfg = field(default_factory=RobotCfg)
    render: RenderCfg = field(default_factory=RenderCfg)
    #: Decision 20 (the round's 'sym' arm): a plain box's goal is the nearest of its 4 equal poses, for the keypoint
    #: distance and keypoints_rel_goal (_box_symmetry.py; lane TI's box_symmetry). Off: theirs.
    box_symmetry: bool = False


def apply_overrides(cfg, overrides: dict | None):
    """Overlay a nested dict (YAML sections) or dotted keys ("termination.success_steps": 5) onto cfg."""
    if not overrides:
        return cfg
    for key, value in overrides.items():
        if "." in key:
            head, rest = key.split(".", 1)
            apply_overrides(getattr(cfg, head), {rest: value})
        elif dataclasses.is_dataclass(getattr(cfg, key, None)) and isinstance(value, dict):
            apply_overrides(getattr(cfg, key), value)
        else:
            if not hasattr(cfg, key):
                raise KeyError(f"unknown config key {key!r} in {type(cfg).__name__}")
            setattr(cfg, key, tuple(value) if isinstance(value, list) else value)
    return cfg


# Their obs_utils.OBS_FIELD_SIZES, sized for the robot (23 joints, 4 fingertips).
def obs_field_sizes(num_joints: int = fl.NUM_JOINTS, num_fingertips: int = fl.NUM_FINGERTIPS) -> dict[str, int]:
    return {
        "joint_pos": num_joints,
        "joint_vel": num_joints,
        "prev_action_targets": num_joints,
        "palm_pos": 3,
        "palm_rot": 4,
        "palm_vel": 6,
        "object_rot": 4,
        "object_vel": 6,
        "fingertip_pos_rel_palm": 3 * num_fingertips,
        "keypoints_rel_palm": 3 * NUM_KEYPOINTS,
        "keypoints_rel_goal": 3 * NUM_KEYPOINTS,
        "object_scales": 3,
        "closest_keypoint_max_dist": 1,
        "closest_fingertip_dist": num_fingertips,
        "lifted_object": 1,
        "progress": 1,
        "successes": 1,
        "reward": 1,
    }


def compute_obs_dim(field_list) -> int:
    sizes = obs_field_sizes()
    return sum(sizes[f] for f in field_list)


def _ensure_genesis(precision: str = "32") -> None:
    import genesis as gs

    if gs._initialized:
        return
    gs.init(
        backend=gs.gpu if torch.cuda.is_available() else gs.cpu,
        logging_level="warning",
        precision=precision,
        performance_mode=True,
    )


def _sample_log_uniform(lo_hi, n: int) -> torch.Tensor:
    """Their action_utils.sample_log_uniform."""
    lo, hi = lo_hi
    return torch.exp(torch.empty(n).uniform_(math.log(lo + 1e-12), math.log(hi + 1e-12)))


@register_env("p2p_play")
class P2PPlayEnv:
    """Their Play task on Franka + LEAP. Batched torch API: step(actions (N, 23)) -> obs dict, reward,
    terminated, truncated, extras (Isaac Lab DirectRLEnv semantics)."""

    def __init__(
        self,
        *,
        robot=None,
        cameras=None,
        sim=None,
        render_mode: str | None = None,
        num_envs: int | None = None,
        cfg: dict | PlayCfg | None = None,
        seed: int | None = None,
    ):
        del cameras, render_mode
        self.cfg = cfg if isinstance(cfg, PlayCfg) else apply_overrides(self._default_cfg(), cfg)
        fl.resolve_base(self.cfg.robot)
        if robot is not None:
            single = getattr(robot, "single", None)
            manip = getattr(single, "manipulator", None)
            grip = getattr(single, "gripper", None)
            if (manip, grip) not in (("franka", "leap"), ("franka", "leap_right"), (None, None)):
                raise ValueError(f"p2p tasks are built for franka + leap, got {manip} + {grip}")
        if num_envs is None:
            num_envs = int(getattr(sim, "n_envs", 0) or self.cfg.num_envs)
        self.num_envs = int(num_envs)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        _ensure_genesis()
        import genesis as gs

        self.gs = gs
        self.device = gs.device
        self._build_scene()
        self._allocate_state_buffers()
        self.extras: dict[str, Any] = {}

    # Subclasses (PreciseAssembly) swap the defaults.
    def _default_cfg(self) -> PlayCfg:
        return PlayCfg()

    # --------------------------------------------------------------------------------------------------
    # Scene (their scene_utils.setup_scene)
    # --------------------------------------------------------------------------------------------------

    def _object_morphs(self):
        """One Genesis box per block (the heterogeneous object entity's variants)."""
        a = self.cfg.assets
        self.pool = block_pool(
            n=a.num_blocks, seed=a.blocks_seed, size_min=a.block_size_min, size_max=a.block_size_max,
            density_range=a.block_density_range, shuffle=a.shuffle_assets, infill_range=a.block_infill_range,
        )
        self._rho0 = float(np.mean(self.pool.densities))  # the entity's one density; each env rescaled to its own
        z = self.cfg.reset.table_reset_z + self.cfg.reset.table_object_z_offset
        return [self.gs.morphs.Box(size=tuple(float(v) for v in s), pos=(0.0, 0.0, z)) for s in self.pool.sizes]

    def _add_task_entities(self) -> None:
        """Table and object (Play). PreciseAssembly adds its fixture here too."""
        gs = self.gs
        c = self.cfg.reset
        self.table = self.scene.add_entity(
            gs.morphs.Box(size=TABLE_SIZE, pos=(c.table_reset_xy[0], c.table_reset_xy[1], c.table_reset_z), fixed=True,
                         batch_fixed_verts=True),
            material=gs.materials.Rigid(friction=fl.FRICTION_TABLE),
        )
        morphs = self._object_morphs()
        self.object = self.scene.add_entity(
            morphs if len(morphs) > 1 else morphs[0],
            material=gs.materials.Rigid(rho=self._rho0, friction=fl.FRICTION_OBJECT),
            surface=gs.surfaces.Default(color=(0.55, 0.27, 0.07)),
        )
        self.n_variants = len(morphs)

    def _build_scene(self) -> None:
        gs = self.gs
        cfg = self.cfg
        if not cfg.sim.gpu_split_narrowphase:
            _classic_narrowphase()
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=cfg.sim.dt, substeps=int(cfg.sim.substeps)),
            rigid_options=gs.options.RigidOptions(
                dt=cfg.sim.dt,
                noslip_iterations=cfg.sim.noslip_iterations,
                iterations=cfg.sim.constraint_iterations,
                enable_self_collision=cfg.robot.self_collision,
                max_collision_pairs=cfg.sim.max_collision_pairs,
                enable_neutral_collision=cfg.sim.enable_neutral_collision,
                multiplier_collision_broad_phase=cfg.sim.collision_broad_phase_multiplier,
            ),
            vis_options=gs.options.VisOptions(show_world_frame=False, rendered_envs_idx=[0]),
            show_viewer=False,
        )
        self.scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=fl.FRICTION_TABLE))
        self._robot = fl.add_franka_leap(self.scene, self.num_envs, cfg.robot.base_pos, cfg.robot.base_quat,
                                         hand_collision=cfg.robot.hand_collision)
        self._add_task_entities()
        self.goal_viz = None
        if cfg.render.enabled and cfg.render.show_goal:
            self._add_goal_viz()
        self.cam = None
        if cfg.render.enabled:
            self.cam = self.scene.add_camera(
                res=tuple(cfg.render.res), pos=tuple(cfg.render.eye), lookat=tuple(cfg.render.lookat),
                fov=cfg.render.fov, GUI=False,
            )
        self.scene.build(n_envs=self.num_envs, env_spacing=(1.2, 1.2))
        self.solver = self.scene.sim.rigid_solver
        self.robot = fl.finish_franka_leap(self._robot, cfg.robot.hand_effort_limit, cfg.robot.hand_stiffness)
        self.hand_ranges = fl.set_hand_training_ranges(self.solver, self.robot, cfg.robot.hand_ranges)
        if cfg.robot.hand_drive not in ("implicit", "explicit"):
            raise ValueError(f"robot.hand_drive must be implicit or explicit, got {cfg.robot.hand_drive!r}")
        self._hand_explicit = cfg.robot.hand_drive == "explicit"
        if self._hand_explicit:
            r_ = self.robot

            def _row(x):
                x = torch.as_tensor(x, device=gs.device, dtype=torch.float32)
                return x[0] if x.dim() == 2 else x

            self._hand_kp = _row(r_.hand.get_dofs_kp(dofs_idx_local=r_.hand_dofs))
            self._hand_kv = _row(r_.hand.get_dofs_kv(dofs_idx_local=r_.hand_dofs))
            lo, hi = r_.hand.get_dofs_force_range(dofs_idx_local=r_.hand_dofs)
            self._hand_flo, self._hand_fhi = _row(lo), _row(hi)
        self.self_collision_dropped = fl.apply_spec_self_collision_filter(self.solver, self.robot) if cfg.robot.self_collision else []
        if cfg.robot.self_collision and cfg.robot.hand_collision == "hulls":
            self.self_collision_dropped += fl.apply_link_pairs_filter(self.solver, self.robot, fl.HULL_EXTRA_FILTER)
        self.friction_info = fl.set_contact_frictions(self.solver, self.robot)
        self._make_env_permutation()
        self._set_per_env_object_inertia()
        self._obj_link_global = int(self.object.links[0].idx)

    def _add_goal_viz(self) -> None:
        """A collision-free copy of the object, kinematically placed at the goal (clips only)."""
        gs = self.gs
        morphs = []
        for m in self._object_morphs():
            m.collision = False
            morphs.append(m)
        self.goal_viz = self.scene.add_entity(
            morphs if len(morphs) > 1 else morphs[0],
            material=gs.materials.Rigid(gravity_compensation=1.0),
            surface=gs.surfaces.Default(color=(0.1, 0.8, 0.1), opacity=0.4),
        )

    # --------------------------------------------------------------------------------------------------
    # Env order (theirs) <-> Genesis order
    # --------------------------------------------------------------------------------------------------

    def _make_env_permutation(self) -> None:
        """Env i gets variant i % N (their round robin). Genesis gives variant v a contiguous chunk of envs
        (kinematic_solver._balanced_variant_mapping), so env i lives in Genesis env start[i % N] + i // N."""
        B, N = self.num_envs, self.n_variants
        if N <= 1 or B <= N:
            g = np.arange(B)
        else:
            base, extra = B // N, B % N
            sizes = np.r_[np.full(extra, base + 1), np.full(N - extra, base)]
            start = np.r_[0, np.cumsum(sizes)[:-1]]
            i = np.arange(B)
            g = start[i % N] + i // N
        assert sorted(g.tolist()) == list(range(B))
        self._g = torch.as_tensor(g, device=self.device, dtype=torch.long)
        self._g_inv = torch.empty_like(self._g)
        self._g_inv[self._g] = torch.arange(B, device=self.device)

    def _gsorted(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Genesis env indices of policy env ids, sorted, and the order that sorts the data with them."""
        gi = self._g[ids]
        order = torch.argsort(gi)
        return gi[order], order

    def _set_per_env_object_inertia(self) -> None:
        """Each env's block gets its own density's mass, inertia and inverse weight.

        Genesis computed each variant's inertial with the entity's one density (rho); every env's block is
        rescaled to the pool's density for its variant. Mass and inertia scale with density at fixed shape,
        the inverse weights with its inverse.
        """
        if self.n_variants <= 1:
            return
        # Genesis internals: the same kernel in 0.4.3 and 1.2.3 (decision 2's candidate); its link-info argument
        # is solver.links_info in 0.4.3 and solver.dyn_info in 1.2.3.
        from genesis.engine.solvers.kinematic_solver import _balanced_variant_mapping
        from genesis.engine.solvers.rigid import rigid_solver as _rs

        kernel_update_heterogeneous_link_info = _rs.kernel_update_heterogeneous_link_info
        link_info = self.solver.dyn_info if hasattr(self.solver, "dyn_info") else self.solver.links_info

        link = self.object.links[0]
        B, N = self.num_envs, self.n_variants
        var = _balanced_variant_mapping(N, B)  # Genesis env -> variant
        k = self.pool.densities[var] / self._rho0  # (B,)
        geom_starts = np.array([link._variant_geom_ranges[v][0] for v in var], dtype=np.int32)
        geom_ends = np.array([link._variant_geom_ranges[v][1] for v in var], dtype=np.int32)
        vgeom_starts = np.array([link._variant_vgeom_ranges[v][0] for v in var], dtype=np.int32)
        vgeom_ends = np.array([link._variant_vgeom_ranges[v][1] for v in var], dtype=np.int32)
        mass = np.array([link._variant_inertial[v][0] for v in var], dtype=np.float32) * k
        pos = np.array([link._variant_inertial[v][1] for v in var], dtype=np.float32)
        quat = np.array([link._variant_inertial[v][2] for v in var], dtype=np.float32)
        inertia = np.array([link._variant_inertial[v][3] for v in var], dtype=np.float32) * k[:, None, None]
        gs = self.gs
        kernel_update_heterogeneous_link_info(
            link.idx, geom_starts.astype(gs.np_int), geom_ends.astype(gs.np_int), vgeom_starts.astype(gs.np_int),
            vgeom_ends.astype(gs.np_int), mass.astype(gs.np_float), pos.astype(gs.np_float),
            quat.astype(gs.np_float), inertia.astype(gs.np_float), link_info,
        )
        # Inverse weights (contact softness) are a by-product of mass and inertia in Genesis 0.4.3: recompute
        # them the way its own armature setter does (rigid_solver.set_dofs_armature), keeping the state.
        qs_idx = torch.arange(self.solver.n_qs, dtype=gs.tc_int, device=gs.device)
        qpos_cur = self.solver.get_qpos(qs_idx=qs_idx)
        self.solver._init_invweight_and_meaninertia(envs_idx=None, force_update=True)
        self.solver.set_qpos(qpos_cur, qs_idx=qs_idx)
        # What the policy-order env holds: their env._object_mass (N, 1).
        self._object_mass_genesis = torch.as_tensor(mass, device=self.device, dtype=torch.float32)

    # --------------------------------------------------------------------------------------------------
    # Reading Genesis (policy order)
    # --------------------------------------------------------------------------------------------------

    def _refresh(self) -> None:
        g = self._g
        r = self.robot
        qa = r.arm.get_dofs_position(dofs_idx_local=r.arm_dofs)
        qh = r.hand.get_dofs_position(dofs_idx_local=r.hand_dofs)
        va = r.arm.get_dofs_velocity(dofs_idx_local=r.arm_dofs)
        vh = r.hand.get_dofs_velocity(dofs_idx_local=r.hand_dofs)
        self.joint_pos_raw = torch.cat((qa, qh), dim=-1)[g]
        self.joint_vel_raw = torch.cat((va, vh), dim=-1)[g]
        links = [r.palm_link_local] + list(r.tip_links_local)
        lp = r.hand.get_links_pos(links_idx_local=links)[g]
        lq = r.hand.get_links_quat(links_idx_local=links)[g]
        lv = r.hand.get_links_vel(links_idx_local=links)[g]
        la = r.hand.get_links_ang(links_idx_local=links)[g]
        self.palm_pos_w, self.palm_rot_w = lp[:, 0], lq[:, 0]
        self.palm_vel_w = torch.cat((lv[:, 0], la[:, 0]), dim=-1)
        self.ft_body_pos_w, self.ft_body_rot_w = lp[:, 1:], lq[:, 1:]
        self.obj_pos = self.object.get_pos()[g]
        self.obj_rot = self.object.get_quat()[g]
        self.obj_linvel = self.object.get_vel()[g]
        self.obj_angvel = self.object.get_ang()[g]

    # --------------------------------------------------------------------------------------------------
    # Writing Genesis
    # --------------------------------------------------------------------------------------------------

    def _write_joint_state(self, ids, q, v) -> None:
        gi, order = self._gsorted(ids)
        r = self.robot
        q, v = q[order], v[order]
        r.arm.set_dofs_position(q[:, :7], dofs_idx_local=r.arm_dofs, envs_idx=gi, zero_velocity=False)
        r.hand.set_dofs_position(q[:, 7:], dofs_idx_local=r.hand_dofs, envs_idx=gi, zero_velocity=False)
        r.arm.set_dofs_velocity(v[:, :7], dofs_idx_local=r.arm_dofs, envs_idx=gi)
        r.hand.set_dofs_velocity(v[:, 7:], dofs_idx_local=r.hand_dofs, envs_idx=gi)

    def _write_targets(self, ids=None) -> None:
        r = self.robot
        explicit = getattr(self, "_hand_explicit", False)
        if ids is None:
            t = self._cur_targets[self._g_inv]
            r.arm.control_dofs_position(t[:, :7], dofs_idx_local=r.arm_dofs)
            if explicit:
                self._apply_hand_torque(t[:, 7:])
            else:
                r.hand.control_dofs_position(t[:, 7:], dofs_idx_local=r.hand_dofs)
        else:
            gi, order = self._gsorted(ids)
            t = self._cur_targets[ids][order]
            r.arm.control_dofs_position(t[:, :7], dofs_idx_local=r.arm_dofs, envs_idx=gi)
            if not explicit:  # explicit: the hand's torque is recomputed for every env at the next physics step
                r.hand.control_dofs_position(t[:, 7:], dofs_idx_local=r.hand_dofs, envs_idx=gi)

    def _apply_hand_torque(self, target) -> None:
        """robot.hand_drive=explicit: Genesis' position-drive law, applied as a force (target in Genesis env order)."""
        r = self.robot
        q = r.hand.get_dofs_position(dofs_idx_local=r.hand_dofs)
        v = r.hand.get_dofs_velocity(dofs_idx_local=r.hand_dofs)
        tau = self._hand_kp * (target - q) - self._hand_kv * v
        tau = torch.maximum(torch.minimum(tau, self._hand_fhi), self._hand_flo)
        r.hand.control_dofs_force(tau, dofs_idx_local=r.hand_dofs)

    def _write_object_pose(self, ids, pos, quat) -> None:
        gi, order = self._gsorted(ids)
        self.object.set_pos(pos[order], envs_idx=gi, zero_velocity=True)
        self.object.set_quat(quat[order], envs_idx=gi, zero_velocity=True)

    def _write_goal_viz(self) -> None:
        if self.goal_viz is None:
            return
        gi = self._g_inv
        self.goal_viz.set_pos(self.goal_pos[gi], zero_velocity=True)
        self.goal_viz.set_quat(self.goal_rot[gi], zero_velocity=True)

    def _write_table_z(self, ids, z) -> bool:
        """Per-env table height; Genesis may refuse to move a fixed entity per env (then the table stays)."""
        gi, order = self._gsorted(ids)
        pos = torch.zeros(len(ids), 3, device=self.device)
        pos[:, 0] = self.cfg.reset.table_reset_xy[0]
        pos[:, 1] = self.cfg.reset.table_reset_xy[1]
        pos[:, 2] = z[order]
        try:
            self.table.set_pos(pos, envs_idx=gi)
            return True
        except Exception:  # noqa: BLE001
            return False

    # --------------------------------------------------------------------------------------------------
    # Buffers (their reset_utils.allocate_state_buffers)
    # --------------------------------------------------------------------------------------------------

    def _allocate_state_buffers(self) -> None:
        cfg, dev, N = self.cfg, self.device, self.num_envs
        dr, rew = cfg.domain_randomization, cfg.reward
        self.num_joints = fl.NUM_JOINTS
        self.num_fingertips = fl.NUM_FINGERTIPS
        self.num_obs = compute_obs_dim(cfg.obs.obs_list)
        self.num_states = compute_obs_dim(cfg.obs.state_list)
        self.num_actions = self.num_joints
        self.step_dt = cfg.sim.dt * cfg.sim.decimation
        self.max_episode_length = math.ceil(cfg.sim.episode_length_s / self.step_dt)

        r = self.robot
        la = r.arm.get_dofs_limit(dofs_idx_local=r.arm_dofs)
        lh = r.hand.get_dofs_limit(dofs_idx_local=r.hand_dofs)
        lo = torch.cat((torch.as_tensor(la[0]), torch.as_tensor(lh[0])), dim=-1).to(dev)
        hi = torch.cat((torch.as_tensor(la[1]), torch.as_tensor(lh[1])), dim=-1).to(dev)
        if lo.ndim == 2:
            lo, hi = lo[0], hi[0]
        self._joint_lower, self._joint_upper = lo.float(), hi.float()
        self._arm_lower = self._joint_lower[:7].expand(N, -1)
        self._arm_upper = self._joint_upper[:7].expand(N, -1)
        self._hand_lower = self._joint_lower[7:].expand(N, -1)
        self._hand_upper = self._joint_upper[7:].expand(N, -1)
        self._default_joint_pos = torch.tensor(
            tuple(cfg.robot.arm_default_q) + (0.0,) * len(fl.HAND_JOINTS), device=dev
        ).expand(N, -1)

        self._cur_targets = torch.zeros(N, self.num_actions, device=dev)
        self._prev_targets = torch.zeros(N, self.num_actions, device=dev)

        # Per-env block, their round robin (env i -> pool i % N).
        idx = torch.arange(N, device=dev) % len(self.pool)
        self._object_index = idx
        self._object_scale_per_env = torch.as_tensor(self.pool.scales_normalized, device=dev, dtype=torch.float32)[idx]
        self._object_size_per_env = torch.as_tensor(self.pool.sizes, device=dev, dtype=torch.float32)[idx]
        self._object_mass = torch.as_tensor(self.pool.masses, device=dev, dtype=torch.float32)[idx].unsqueeze(-1)

        corners = torch.tensor(KEYPOINT_CORNERS, device=dev, dtype=torch.float32)
        self._keypoint_offsets = corners.unsqueeze(0) * (
            self._object_scale_per_env * rew.object_base_size * rew.keypoint_scale * 0.5
        ).unsqueeze(1)
        self._keypoint_offsets_fixed = (
            corners * (0.5 * rew.keypoint_scale * torch.tensor(rew.fixed_size, device=dev)).unsqueeze(0)
        ).unsqueeze(0).expand(N, -1, -1).contiguous()

        lo_, hi_ = dr.object_scale_noise_multiplier_range
        self._object_scale_multiplier = torch.empty(N, 3, device=dev).uniform_(lo_, hi_)

        self._lifted_object = torch.zeros(N, dtype=torch.bool, device=dev)
        self._closest_keypoint_max_dist = torch.full((N,), -1.0, device=dev)
        self._closest_fingertip_dist = torch.full((N, self.num_fingertips), -1.0, device=dev)
        self._successes = torch.zeros(N, dtype=torch.long, device=dev)
        self._near_goal_steps = torch.zeros(N, dtype=torch.long, device=dev)

        self._current_success_tolerance = float(cfg.termination.success_tolerance)
        self._prev_episode_successes = torch.zeros(N, dtype=torch.long, device=dev)
        self._frame_counter = 0
        self._last_curriculum_update = 0

        self._object_init_z = torch.full((N,), cfg.reset.table_reset_z + cfg.reset.table_object_z_offset, device=dev)
        self._table_z_per_env = torch.full((N,), cfg.reset.table_reset_z, device=dev)
        self._table_moves = True

        self._object_state_queue = torch.zeros(N, max(1, dr.object_state_delay_max), 13, device=dev)
        self._obs_queue = torch.zeros(N, max(1, dr.obs_delay_max), self.num_obs, device=dev)
        self._action_queue = torch.zeros(N, max(1, dr.action_delay_max), self.num_actions, device=dev)

        self._random_force_prob = _sample_log_uniform(dr.force_prob_range, N).to(dev)
        self._random_torque_prob = _sample_log_uniform(dr.torque_prob_range, N).to(dev)
        self._object_forces = torch.zeros(N, 1, 3, device=dev)
        self._object_torques = torch.zeros(N, 1, 3, device=dev)

        self._keypoints_max_dist = torch.zeros(N, device=dev)
        self._curr_fingertip_distances = torch.zeros(N, self.num_fingertips, device=dev)
        self._near_goal = torch.zeros(N, dtype=torch.bool, device=dev)
        self._is_success = torch.zeros(N, dtype=torch.bool, device=dev)

        self.goal_pos = torch.zeros(N, 3, device=dev)
        self.goal_rot = torch.zeros(N, 4, device=dev)
        self.goal_rot[:, 0] = 1.0

        self.reward_buf = torch.zeros(N, device=dev)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=dev)
        self.common_step_counter = 0
        self._termination_reasons: dict[str, torch.Tensor] = {}
        self._reward_terms: dict[str, torch.Tensor] = {}
        self._hold_object_pose = None  # debug: (pos, quat) written after physics every step

        self._pad_offsets = torch.tensor(fl.FINGERTIP_PAD_OFFSETS, device=dev, dtype=torch.float32)
        self._palm_center_offset = torch.tensor(fl.PALM_CENTER_OFFSET, device=dev, dtype=torch.float32)

    # --------------------------------------------------------------------------------------------------
    # Gym-ish API
    # --------------------------------------------------------------------------------------------------

    def reset(self):
        """DirectRLEnv.reset: every env through _reset_idx, then observations."""
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(ids)
        self._refresh()
        obs = self._get_observations()
        return obs, self.extras

    def step(self, actions: torch.Tensor):
        """DirectRLEnv.step."""
        actions = actions.to(self.device)
        self._pre_physics_step(actions)
        for _ in range(self.cfg.sim.decimation):
            self._apply_action()
            self._physics_step()
            self._cap_object_angular_velocity()
        if self._hold_object_pose is not None:
            pos, quat = self._hold_object_pose
            ids = torch.arange(self.num_envs, device=self.device)
            self._write_object_pose(ids, pos, quat)
        self._refresh()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        terminated, truncated = self._get_dones()
        self.reward_buf = self._get_rewards()
        terminated = self._end_broken_envs(terminated)
        reset = terminated | truncated
        reset_ids = reset.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)
            self._refresh()
        self._write_goal_viz()
        obs = self._get_observations()
        return obs, self.reward_buf, terminated, truncated, self.extras

    # -- Genesis' per-env errors (lane TD, 12-05) -----------------------------------------------------------
    _OVERFLOW_BITS = 0b011  # broad-phase candidates, contact pairs (genesis.utils.array_class.ErrorCode)
    _NAN_BITS = 0b11000  # invalid constraint force, invalid acceleration

    def _physics_step(self) -> None:
        """scene.step(), with Genesis' per-env errors handled per env (see _end_broken_envs)."""
        for _ in range(3):
            try:
                self.scene.step()
                return
            except Exception as e:  # noqa: BLE001
                if not self._clear_env_errors(e):
                    raise
        self.scene.step()

    def _clear_env_errors(self, exc) -> bool:
        from genesis.utils.misc import qd_to_torch

        err = qd_to_torch(self.solver._errno).reshape(-1).to(self.device).long()
        bad_g = torch.nonzero(err != 0, as_tuple=False).reshape(-1)
        if bad_g.numel() == 0 or bool(((err[bad_g] & ~(self._OVERFLOW_BITS | self._NAN_BITS)) != 0).any()):
            return False
        if not hasattr(self, "sim_error_counts"):
            self.sim_error_counts = {"overflow": 0, "nan": 0}
            self._broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        nan_g = bad_g[(err[bad_g] & self._NAN_BITS) != 0]
        self.sim_error_counts["overflow"] += int(((err[bad_g] & self._OVERFLOW_BITS) != 0).sum())
        self.sim_error_counts["overflow_broad"] = self.sim_error_counts.get("overflow_broad", 0) + int(((err[bad_g] & 1) != 0).sum())
        self.sim_error_counts["overflow_contacts"] = self.sim_error_counts.get("overflow_contacts", 0) + int(((err[bad_g] & 2) != 0).sum())
        self.sim_error_counts["nan"] += int(nan_g.numel())
        if nan_g.numel():
            self._broken[self._g_inv[nan_g]] = True
        import genesis as gs

        if gs.use_zerocopy:
            qd_to_torch(self.solver._errno, copy=False)[bad_g.to(gs.device)] = 0
        else:
            from genesis.engine.solvers.rigid.abd.misc import kernel_set_zero

            kernel_set_zero(bad_g.to(gs.device).to(gs.tc_int), self.solver._errno)
        return True

    def _end_broken_envs(self, terminated: torch.Tensor) -> torch.Tensor:
        """Envs whose physics returned NaN this step (or whose state or reward isn't finite) end now, reward 0."""
        bad = ~torch.isfinite(self.reward_buf) | ~torch.isfinite(self.obj_pos).all(-1) | ~torch.isfinite(self.joint_pos_raw).all(-1)
        if hasattr(self, "_broken"):
            bad = bad | self._broken
        if not bool(bad.any()):
            return terminated
        if not hasattr(self, "sim_error_counts"):
            self.sim_error_counts = {"overflow": 0, "nan": 0}
            self._broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.sim_error_counts["ended"] = self.sim_error_counts.get("ended", 0) + int(bad.sum())
        self.reward_buf = torch.where(bad, torch.zeros_like(self.reward_buf), self.reward_buf)
        self._broken[:] = False
        return terminated | bad

    def _cap_object_angular_velocity(self) -> None:
        """PhysX's maxAngularVelocity on the object (SimCfg.object_max_angular_velocity): scale the free joint's
        angular velocity down to the cap where it's above (the norm is the same in any frame)."""
        cap = float(self.cfg.sim.object_max_angular_velocity)
        if cap <= 0.0:
            return
        w = torch.linalg.norm(self.object.get_ang(), dim=-1)
        over = w > cap
        if not bool(over.any()):
            return
        ids = torch.nonzero(over, as_tuple=False).reshape(-1)
        v = self.object.get_dofs_velocity(envs_idx=ids).clone()
        v[:, 3:6] *= (cap / w[ids]).unsqueeze(-1)
        self.object.set_dofs_velocity(v, envs_idx=ids)
        self._ang_capped = getattr(self, "_ang_capped", 0) + int(ids.numel())

    def render(self):
        if self.cam is None:
            return None
        self._write_goal_viz()
        rgb = self.cam.render(rgb=True)[0]
        return rgb[0] if getattr(rgb, "ndim", 3) == 4 else rgb

    def close(self) -> None:
        try:
            self.scene.destroy()
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------------------------------------------
    # Hooks (their play_env.PlayEnv)
    # --------------------------------------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        self.episode_length_buf[env_ids] = 0
        self._reset_env_state(env_ids)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._apply_action_pipeline(actions)
        self._apply_wrench_dr()

    def _apply_action(self) -> None:
        self._write_targets()
        self._apply_object_wrench()

    def _get_dones(self):
        self._update_tolerance_curriculum()
        self._compute_intermediate_values()
        return self._compute_terminations()

    def _get_rewards(self) -> torch.Tensor:
        reward = self._compute_rewards()
        self._log_step_metrics()
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return self._build_observations()

    # --------------------------------------------------------------------------------------------------
    # action_utils
    # --------------------------------------------------------------------------------------------------

    def _apply_action_pipeline(self, actions: torch.Tensor) -> None:
        """Their apply_action_pipeline; canonical order is this env's internal order (no permutation)."""
        dr = self.cfg.domain_randomization
        act = self.cfg.action
        dt = self.step_dt
        actions = actions.clone()
        if dr.use_action_delay and dr.action_delay_max > 0:
            episode_start = (self.episode_length_buf == 0) & (self._successes == 0)
            if episode_start.any():
                self._action_queue[episode_start] = actions[episode_start].unsqueeze(1)
            self._action_queue = torch.roll(self._action_queue, shifts=1, dims=1)
            self._action_queue[:, 0, :] = actions
            delay_idx = torch.randint(0, self._action_queue.shape[1], (self.num_envs,), device=self.device)
            actions = self._action_queue[torch.arange(self.num_envs, device=self.device), delay_idx]

        arm_action = actions[:, :7]
        arm_raw = self._prev_targets[:, :7] + act.dof_speed_scale * dt * arm_action
        arm_raw = torch.clamp(arm_raw, self._arm_lower, self._arm_upper)
        arm_smoothed = act.arm_moving_average * arm_raw + (1.0 - act.arm_moving_average) * self._prev_targets[:, :7]
        arm_smoothed = torch.clamp(arm_smoothed, self._arm_lower, self._arm_upper)

        hand_action = actions[:, 7:]
        hand_raw = self._hand_lower + 0.5 * (hand_action + 1.0) * (self._hand_upper - self._hand_lower)
        hand_smoothed = act.hand_moving_average * hand_raw + (1.0 - act.hand_moving_average) * self._prev_targets[:, 7:]
        hand_smoothed = torch.clamp(hand_smoothed, self._hand_lower, self._hand_upper)

        self._cur_targets[:, :7] = arm_smoothed
        self._cur_targets[:, 7:] = hand_smoothed
        self._prev_targets = self._cur_targets.clone()

    def _apply_wrench_dr(self) -> None:
        """Their apply_wrench_dr (the sampling; Genesis applies it in every physics step)."""
        dr = self.cfg.domain_randomization
        dt_pol = self.step_dt
        if dr.force_decay > 0.0:
            self._object_forces *= dr.force_decay ** (dt_pol / dr.force_decay_interval)
        else:
            self._object_forces.zero_()
        if dr.torque_decay > 0.0:
            self._object_torques *= dr.torque_decay ** (dt_pol / dr.torque_decay_interval)
        else:
            self._object_torques.zero_()
        N, dev = self.num_envs, self.device
        force_fire = (torch.rand(N, device=dev) < self._random_force_prob).view(-1, 1, 1)
        torque_fire = (torch.rand(N, device=dev) < self._random_torque_prob).view(-1, 1, 1)
        mass = self._object_mass.unsqueeze(-1)
        new_force = torch.randn(N, 1, 3, device=dev) * mass * dr.force_scale
        new_torque = torch.randn(N, 1, 3, device=dev) * mass * dr.torque_scale
        self._object_forces = torch.where(force_fire, new_force, self._object_forces)
        self._object_torques = torch.where(torque_fire, new_torque, self._object_torques)
        if dr.force_only_when_lifted:
            self._object_forces *= self._lifted_object.float().view(-1, 1, 1)
        if dr.torque_only_when_lifted:
            self._object_torques *= self._lifted_object.float().view(-1, 1, 1)
        mask = self._wrench_dr_active_mask()
        if mask is not None:
            m = mask.float().view(-1, 1, 1)
            self._object_forces *= m
            self._object_torques *= m

    def _wrench_dr_active_mask(self):
        return None

    def _apply_object_wrench(self) -> None:
        if not (self._object_forces.any() or self._object_torques.any()):
            return
        gi = self._g_inv
        self.solver.apply_links_external_force(
            self._object_forces[gi], links_idx=[self._obj_link_global], ref="link_com", local=False
        )
        self.solver.apply_links_external_torque(
            self._object_torques[gi], links_idx=[self._obj_link_global], ref="link_com", local=False
        )

    # --------------------------------------------------------------------------------------------------
    # obs_utils
    # --------------------------------------------------------------------------------------------------

    @staticmethod
    def _apply_local_offset(pos_w, rot_wxyz, offset, batch_shape):
        offset_t = torch.as_tensor(offset, device=pos_w.device, dtype=pos_w.dtype).expand(*batch_shape, 3)
        shifted = quat_apply(rot_wxyz.reshape(-1, 4), offset_t.reshape(-1, 3)).reshape(*batch_shape, 3)
        return pos_w + shifted

    @staticmethod
    def _keypoints_world(center_pos, center_rot, kp_offsets):
        n_envs, k, _ = kp_offsets.shape
        rot_r = center_rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
        return center_pos.unsqueeze(1) + quat_apply(rot_r, kp_offsets.reshape(-1, 3)).reshape(n_envs, k, 3)

    def _episode_start(self) -> torch.Tensor:
        return (self.episode_length_buf == 0) & (self._successes == 0)

    def _sample_delay(self, queue, values, flush=None):
        if flush is not None and flush.any():
            queue[flush] = values[flush].unsqueeze(1).expand(-1, queue.shape[1], -1)
        queue = torch.roll(queue, shifts=1, dims=1)
        queue[:, 0, :] = values
        idx = torch.randint(0, queue.shape[1], (self.num_envs,), device=self.device)
        delayed = queue[torch.arange(self.num_envs, device=self.device), idx]
        return queue, delayed

    def _perturb_quat(self, q_wxyz, max_deg):
        n = q_wxyz.shape[0]
        axis = torch.nn.functional.normalize(torch.randn(n, 3, device=q_wxyz.device), dim=-1)
        angle = torch.empty(n, device=q_wxyz.device).uniform_(-max_deg, max_deg) * (math.pi / 180.0)
        return quat_mul(quat_from_angle_axis(angle, axis), q_wxyz)

    def _fingertip_pos_w(self, pad: bool) -> torch.Tensor:
        if not pad:
            return self.ft_body_pos_w
        return self._apply_local_offset(
            self.ft_body_pos_w, self.ft_body_rot_w, self._pad_offsets, (self.num_envs, self.num_fingertips)
        )

    def _keypoint_success_tolerance_m(self) -> float:
        return self._current_success_tolerance * self.cfg.reward.keypoint_scale

    def _object_is_plain_box(self) -> bool:
        """Play's block set: every block is one box, centred (_blocks.py)."""
        return True

    def _box_symmetry_mask(self):
        """Decision 20: the envs whose object takes the nearest of its 4 equal poses, or None with the option off."""
        if not self.cfg.box_symmetry:
            return None
        m = getattr(self, "_object_box_sym", None)
        if m is None:
            m = torch.full((self.num_envs,), bool(self._object_is_plain_box()), dtype=torch.bool, device=self.device)
            self._object_box_sym = m
            print(f"[box_symmetry] on: {int(m.sum())} of {self.num_envs} envs have a plain box", flush=True)
        return m

    def _compute_intermediate_values(self) -> None:
        """Their compute_intermediate_values."""
        rew_cfg, term_cfg = self.cfg.reward, self.cfg.termination
        obj_pos, obj_rot = self.obj_pos, self.obj_rot
        ft_pos = self._fingertip_pos_w(rew_cfg.fingertip_distance_from_pad)
        self._curr_fingertip_distances = torch.norm(ft_pos - obj_pos.unsqueeze(1), dim=-1)
        kp_offsets = self._keypoint_offsets_fixed if rew_cfg.fixed_size_keypoint_reward else self._keypoint_offsets
        obj_kp = self._keypoints_world(obj_pos, obj_rot, kp_offsets)
        # Decision 20: with box_symmetry on, a plain box's goal is the nearest of its 4 equal poses.
        goal_rot = nearest_goal_rot(obj_pos, obj_rot, self.goal_pos, self.goal_rot, kp_offsets, self._box_symmetry_mask())
        goal_kp = self._keypoints_world(self.goal_pos, goal_rot, kp_offsets)
        self._keypoints_max_dist = torch.norm(obj_kp - goal_kp, dim=-1).max(dim=-1).values
        sentinel = self._closest_keypoint_max_dist < 0.0
        self._closest_keypoint_max_dist = torch.where(sentinel, self._keypoints_max_dist, self._closest_keypoint_max_dist)
        sentinel_ft = self._closest_fingertip_dist < 0.0
        self._closest_fingertip_dist = torch.where(sentinel_ft, self._curr_fingertip_distances, self._closest_fingertip_dist)
        tol = self._keypoint_success_tolerance_m()
        self._near_goal = self._keypoints_max_dist <= tol
        ng = self._near_goal.long()
        if term_cfg.force_consecutive_near_goal_steps:
            self._near_goal_steps = (self._near_goal_steps + ng) * ng
        else:
            self._near_goal_steps = self._near_goal_steps + ng
        self._is_success = self._near_goal_steps >= term_cfg.success_steps

    def _build_observations(self) -> dict[str, torch.Tensor]:
        """Their build_observations (env origins are zero here)."""
        dr = self.cfg.domain_randomization
        joint_pos = 2.0 * (self.joint_pos_raw - self._joint_lower) / (self._joint_upper - self._joint_lower) - 1.0
        joint_vel = self.joint_vel_raw
        prev_targets = self._prev_targets

        palm_pos = self._apply_local_offset(self.palm_pos_w, self.palm_rot_w, self._palm_center_offset, (self.num_envs,))
        palm_rot = self.palm_rot_w
        palm_vel = self.palm_vel_w
        ft_pos_w = self._fingertip_pos_w(True)

        obj_pos, obj_rot = self.obj_pos, self.obj_rot
        obj_vel = torch.cat((self.obj_linvel, self.obj_angvel), dim=-1)
        goal_pos, goal_rot = self.goal_pos, self.goal_rot

        if dr.use_object_state_delay_noise:
            state = torch.cat((obj_pos, obj_rot, self.obj_linvel, self.obj_angvel), dim=-1)
            self._object_state_queue, delayed = self._sample_delay(self._object_state_queue, state, flush=self._episode_start())
            noisy_obj_pos = delayed[:, 0:3] + torch.randn_like(delayed[:, 0:3]) * dr.object_state_xyz_noise_std
            noisy_obj_rot = self._perturb_quat(delayed[:, 3:7], dr.object_state_rotation_noise_degrees)
            noisy_obj_vel = delayed[:, 7:13]
        else:
            noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = obj_pos, obj_rot, obj_vel

        kp_offsets = self._keypoint_offsets * self._object_scale_multiplier.unsqueeze(1)
        # Decision 20: the same nearest equal pose for keypoints_rel_goal (clean and noisy share goal_kp).
        goal_rot = nearest_goal_rot(obj_pos, obj_rot, goal_pos, goal_rot, kp_offsets, self._box_symmetry_mask())
        obj_kp = self._keypoints_world(obj_pos, obj_rot, kp_offsets)
        goal_kp = self._keypoints_world(goal_pos, goal_rot, kp_offsets)
        noisy_obj_kp = self._keypoints_world(noisy_obj_pos, noisy_obj_rot, kp_offsets)
        noisy_goal_kp = goal_kp

        obs_clean = {
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "prev_action_targets": prev_targets,
            "palm_pos": palm_pos,
            "palm_rot": to_xyzw(palm_rot),
            "palm_vel": palm_vel,
            "object_rot": to_xyzw(obj_rot),
            "object_vel": obj_vel,
            "fingertip_pos_rel_palm": ft_pos_w - palm_pos.unsqueeze(1),
            "keypoints_rel_palm": obj_kp - palm_pos.unsqueeze(1),
            "keypoints_rel_goal": obj_kp - goal_kp,
            "object_scales": self._object_scale_per_env * self._object_scale_multiplier,
            "closest_keypoint_max_dist": self._closest_keypoint_max_dist.unsqueeze(-1),
            "closest_fingertip_dist": self._closest_fingertip_dist,
            "lifted_object": self._lifted_object.float().unsqueeze(-1),
            "progress": torch.log(self.episode_length_buf.float() / 10.0 + 1.0).unsqueeze(-1),
            "successes": torch.log(self._successes.float() + 1.0).unsqueeze(-1),
            "reward": (self.reward_buf * 0.01).unsqueeze(-1),
        }
        obs_noisy = dict(obs_clean)
        obs_noisy["object_rot"] = to_xyzw(noisy_obj_rot)
        obs_noisy["object_vel"] = noisy_obj_vel
        obs_noisy["keypoints_rel_palm"] = noisy_obj_kp - palm_pos.unsqueeze(1)
        obs_noisy["keypoints_rel_goal"] = noisy_obj_kp - noisy_goal_kp
        if dr.joint_velocity_obs_noise_std > 0:
            obs_noisy["joint_vel"] = joint_vel + torch.randn_like(joint_vel) * dr.joint_velocity_obs_noise_std

        def stack(d, fields):
            return torch.cat([d[f].reshape(self.num_envs, -1) for f in fields], dim=-1)

        state_tensor = stack(obs_clean, self.cfg.obs.state_list)
        policy_tensor = stack(obs_noisy, self.cfg.obs.obs_list)
        if dr.use_obs_delay:
            self._obs_queue, policy_tensor = self._sample_delay(self._obs_queue, policy_tensor, flush=self._episode_start())
        clip = self.cfg.obs.clamp_abs_observations
        self._last_obs_clean = obs_clean
        return {"policy": policy_tensor.clamp(-clip, clip), "critic": state_tensor.clamp(-clip, clip)}

    # --------------------------------------------------------------------------------------------------
    # reward_utils
    # --------------------------------------------------------------------------------------------------

    def _compute_rewards(self) -> torch.Tensor:
        rew_cfg, term_cfg = self.cfg.reward, self.cfg.termination
        # lifting_reward
        z_lift = 0.05 + self.obj_pos[:, 2] - self._object_init_z
        lift_rew = torch.clamp(z_lift, 0.0, 0.5)
        prev_lifted = self._lifted_object
        lifted = (z_lift > rew_cfg.lifting_bonus_threshold) | prev_lifted
        just_crossed = lifted & ~prev_lifted
        lift_bonus_rew = rew_cfg.lifting_bonus * just_crossed.float()
        lift_rew = lift_rew * (~lifted).float() * rew_cfg.lifting_rew_scale
        self._lifted_object = lifted
        # distance_delta_reward
        deltas = self._closest_fingertip_dist - self._curr_fingertip_distances
        self._closest_fingertip_dist = torch.minimum(self._closest_fingertip_dist, self._curr_fingertip_distances)
        ft_rew = torch.clamp(deltas, 0.0, 10.0).sum(dim=-1) * (~self._lifted_object).float() * rew_cfg.distance_delta_rew_scale
        # keypoint_reward
        delta = self._closest_keypoint_max_dist - self._keypoints_max_dist
        self._closest_keypoint_max_dist = torch.minimum(self._closest_keypoint_max_dist, self._keypoints_max_dist)
        kp_rew = torch.clamp(delta, 0.0, 100.0) * self._lifted_object.float() * rew_cfg.keypoint_rew_scale
        # action_penalty (an L1 joint-velocity penalty, as theirs)
        kuka_pen = -rew_cfg.kuka_actions_penalty_scale * self.joint_vel_raw[:, :7].abs().sum(dim=-1)
        hand_pen = -rew_cfg.hand_actions_penalty_scale * self.joint_vel_raw[:, 7:].abs().sum(dim=-1)
        # reach_goal_bonus
        if term_cfg.force_consecutive_near_goal_steps:
            bonus = self._is_success.float() * rew_cfg.reach_goal_bonus
        else:
            bonus = self._near_goal.float() * (rew_cfg.reach_goal_bonus / term_cfg.success_steps)
        reward = lift_rew + lift_bonus_rew + ft_rew + kp_rew + kuka_pen + hand_pen + bonus
        fall_pen = None
        if rew_cfg.fall_penalty:  # decision 18; the fall termination is computed before the rewards each step
            fall_pen = -float(rew_cfg.fall_penalty) * self._termination_reasons["fall"].float()
            reward = reward + fall_pen
        self._reward_terms = {
            "fingertip_delta_rew": ft_rew,
            "lifting_rew": lift_rew,
            "lift_bonus_rew": lift_bonus_rew,
            "keypoint_rew": kp_rew,
            "kuka_actions_penalty": kuka_pen,
            "hand_actions_penalty": hand_pen,
            "bonus_rew": bonus,
            "total_reward": reward,
        }
        if fall_pen is not None:
            self._reward_terms["fall_penalty"] = fall_pen
        return reward

    # --------------------------------------------------------------------------------------------------
    # termination_utils
    # --------------------------------------------------------------------------------------------------

    def _update_tolerance_curriculum(self) -> None:
        self._frame_counter += 1
        term = self.cfg.termination
        if self._frame_counter - self._last_curriculum_update >= term.tolerance_curriculum_interval:
            successes = self._prev_episode_successes.float()
            mask = self._curriculum_eligible_mask()
            if mask is not None:
                successes = successes[mask]
            threshold = term.tolerance_curriculum_success_threshold
            if successes.numel() > 0 and successes.mean().item() >= threshold:
                new_tol = self._current_success_tolerance * term.tolerance_curriculum_increment
                new_tol = max(min(new_tol, term.success_tolerance), term.target_success_tolerance)
                self._current_success_tolerance = new_tol
                self._last_curriculum_update = self._frame_counter
        if term.eval_success_tolerance is not None:
            self._current_success_tolerance = float(term.eval_success_tolerance)

    def _curriculum_eligible_mask(self):
        return None

    def _compute_terminations(self):
        term_cfg = self.cfg.termination
        is_success = self._is_success
        self._successes = self._successes + is_success.long()
        goal_reset_ids = is_success.nonzero(as_tuple=False).squeeze(-1)
        if goal_reset_ids.numel() > 0:
            self._reset_goal_trackers(goal_reset_ids)
            self.episode_length_buf[goal_reset_ids] = 0
        fall = self.obj_pos[:, 2] < 0.1
        if term_cfg.max_consecutive_successes > 0:
            max_successes_reached = self._successes >= term_cfg.max_consecutive_successes
        else:
            max_successes_reached = torch.zeros_like(fall)
        hand_far = self._curr_fingertip_distances.max(dim=-1).values > 1.5
        terminated = fall | max_successes_reached | hand_far
        truncated = self.episode_length_buf >= self.max_episode_length
        self._termination_reasons = {"fall": fall, "max_successes": max_successes_reached, "hand_far": hand_far, "timeout": truncated}
        return terminated, truncated

    # --------------------------------------------------------------------------------------------------
    # logging_utils
    # --------------------------------------------------------------------------------------------------

    def _log_step_metrics(self) -> None:
        term_cfg = self.cfg.termination
        if term_cfg.max_consecutive_successes > 0:
            all_goals_hit = self._successes >= term_cfg.max_consecutive_successes
        else:
            all_goals_hit = torch.zeros_like(self._successes, dtype=torch.bool)
        episode_final = {"successes": self._successes.float(), "all_goals_hit": all_goals_hit.float()}
        episode_final.update({f"done_{k}": v.float() for k, v in self._termination_reasons.items()})
        self.extras["episode_cumulative"] = self._reward_terms
        self.extras["episode_final"] = episode_final
        self.extras["successes"] = self._prev_episode_successes.float()
        self.extras["current_success_tolerance"] = float(self._current_success_tolerance)

    # --------------------------------------------------------------------------------------------------
    # reset_utils
    # --------------------------------------------------------------------------------------------------

    def _randomize_robot_dof_state(self, env_ids) -> None:
        cfg = self.cfg.reset
        n = env_ids.numel()
        default_pos = self._default_joint_pos[:n]
        lower = self._joint_lower.expand(n, -1)
        upper = self._joint_upper.expand(n, -1)
        reset_scale = torch.zeros_like(default_pos)
        reset_scale[:, :7] = cfg.reset_dof_pos_random_interval_arm
        arm_scales = cfg.reset_dof_pos_arm_scales
        if isinstance(arm_scales, str):
            arm_scales = [float(x) for x in arm_scales.split(",")]
        if len(arm_scales) != 7:
            raise ValueError(f"reset.reset_dof_pos_arm_scales needs 7 values, got {arm_scales!r}")
        reset_scale[:, :7] *= torch.as_tensor([float(x) for x in arm_scales], device=reset_scale.device)
        reset_scale[:, 7:] = cfg.reset_dof_pos_random_interval_fingers
        sampled = lower + (upper - lower) * torch.rand_like(default_pos)
        joint_pos = torch.lerp(default_pos, sampled, reset_scale).clamp(lower, upper)
        joint_vel = torch.empty_like(default_pos).uniform_(-cfg.reset_dof_vel_random_interval, cfg.reset_dof_vel_random_interval)
        self._write_joint_state(env_ids, joint_pos, joint_vel)
        self._prev_targets[env_ids] = joint_pos
        self._cur_targets[env_ids] = joint_pos
        self._write_targets(env_ids)

    def _reset_table_pose(self, env_ids) -> None:
        cfg = self.cfg.reset
        n = env_ids.numel()
        dz = torch.empty(n, device=self.device).uniform_(-cfg.table_reset_z_range, cfg.table_reset_z_range)
        table_z = cfg.table_reset_z + dz
        if self._table_moves:
            self._table_moves = self._write_table_z(env_ids, table_z)
        if not self._table_moves:
            table_z = torch.full((n,), cfg.table_reset_z, device=self.device)
        self._table_z_per_env[env_ids] = table_z

    def _reset_object_pose(self, env_ids) -> None:
        cfg = self.cfg.reset
        n = env_ids.numel()
        if cfg.fixed_start_pose is not None:
            fixed = torch.as_tensor(cfg.fixed_start_pose, device=self.device, dtype=torch.float32)
            pos = fixed[:3].unsqueeze(0).expand(n, -1).clone()
            quat = fixed[3:].unsqueeze(0).expand(n, -1).clone()
        else:
            noise = torch.empty(n, 3, device=self.device).uniform_(-1.0, 1.0)
            pos = torch.stack(
                (
                    cfg.table_reset_xy[0] + noise[:, 0] * cfg.reset_position_noise_x,
                    cfg.table_reset_xy[1] + noise[:, 1] * cfg.reset_position_noise_y,
                    self._table_z_per_env[env_ids] + cfg.table_object_z_offset + noise[:, 2] * cfg.reset_position_noise_z,
                ),
                dim=-1,
            )
            quat = random_orientation(n, device=self.device)
        self._write_object_pose(env_ids, pos, quat)
        self._object_init_z[env_ids] = pos[:, 2]

    def _sample_goal(self, env_ids, mode: str):
        cfg = self.cfg.reset
        n = env_ids.numel()
        mins = torch.as_tensor(cfg.target_volume_mins, device=self.device, dtype=torch.float32)
        maxs = torch.as_tensor(cfg.target_volume_maxs, device=self.device, dtype=torch.float32)
        center, half = 0.5 * (mins + maxs), 0.5 * (maxs - mins) * cfg.target_volume_region_scale
        lo, hi = center - half, center + half
        if mode == "delta":
            prev_pos, prev_quat = self.goal_pos[env_ids], self.goal_rot[env_ids]
            pos_noise = (torch.rand(n, 3, device=self.device) * 2.0 - 1.0) * cfg.delta_goal_distance
            new_pos = torch.clamp(prev_pos + pos_noise, lo, hi)
            axis = torch.nn.functional.normalize(torch.randn(n, 3, device=self.device), dim=-1)
            angle = (torch.rand(n, device=self.device) * 2.0 - 1.0) * cfg.delta_rotation_degrees * (math.pi / 180.0)
            new_quat = quat_mul(quat_from_angle_axis(angle, axis), prev_quat)
        elif mode == "absolute":
            new_pos = lo + (hi - lo) * torch.rand(n, 3, device=self.device)
            new_quat = random_orientation(n, device=self.device)
        else:
            raise ValueError(f"unknown goal sampling mode: {mode}")
        return new_pos, new_quat

    def _reset_goal_pose(self, env_ids, mode: str) -> None:
        cfg = self.cfg.reset
        if cfg.fixed_goal_pose is not None:
            fixed = torch.as_tensor(cfg.fixed_goal_pose, device=self.device, dtype=torch.float32)
            self.goal_pos[env_ids] = fixed[:3]
            self.goal_rot[env_ids] = fixed[3:]
            return
        pos, quat = self._sample_goal(env_ids, mode)
        self.goal_pos[env_ids] = pos
        self.goal_rot[env_ids] = quat

    def _clear_goal_trackers(self, env_ids) -> None:
        self._closest_keypoint_max_dist[env_ids] = -1.0
        self._closest_fingertip_dist[env_ids] = -1.0
        self._near_goal_steps[env_ids] = 0

    def _reset_goal_trackers(self, env_ids) -> None:
        self._clear_goal_trackers(env_ids)
        self._reset_goal_pose(env_ids, mode=self.cfg.reset.goal_sampling_type)

    def _reset_env_state(self, env_ids) -> None:
        n = env_ids.numel()
        self._randomize_robot_dof_state(env_ids)
        self._reset_table_pose(env_ids)
        self._reset_object_pose(env_ids)
        self._reset_goal_pose(env_ids, mode="absolute")
        self._prev_episode_successes[env_ids] = self._successes[env_ids]
        self._clear_goal_trackers(env_ids)
        self._lifted_object[env_ids] = False
        self._successes[env_ids] = 0
        self._action_queue[env_ids] = 0.0
        self._obs_queue[env_ids] = 0.0
        self._object_state_queue[env_ids] = 0.0
        self._object_forces[env_ids] = 0.0
        self._object_torques[env_ids] = 0.0
        dr = self.cfg.domain_randomization
        self._random_force_prob[env_ids] = _sample_log_uniform(dr.force_prob_range, n).to(self.device)
        self._random_torque_prob[env_ids] = _sample_log_uniform(dr.torque_prob_range, n).to(self.device)
        lo, hi = dr.object_scale_noise_multiplier_range
        self._object_scale_multiplier[env_ids] = torch.empty(n, 3, device=self.device).uniform_(lo, hi)
