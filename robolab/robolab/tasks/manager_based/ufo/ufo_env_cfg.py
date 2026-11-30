"""Standalone UFO environment configuration (no inheritance from other tasks).

Observation groups (consumed by the FbCpr runner, which assembles the UFO
dict-obs state/history, context commands, and privileged state):
  - policy:  base_ang_vel(3) + projected_gravity(3) + joint_pos(24) + joint_vel(24) + last_action(24) = 78
  - critic:  local_self_obs (373), computed with the vendored UFO observation math
  - velocity_target_yaw: current root velocity in the yaw frame for the
    proprioceptive velocity estimator
  - transition_kinematics: terminal-safe heading and velocity metadata
"""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.managers import SceneEntityCfg

import isaaclab.sim as sim_utils
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg

from robolab.assets.robots.roboparty import RP1_24DOF_CFG
from robolab.sensors.terrain_contact import TerrainContactSensorCfg

from . import mdp
from .mdp.pufo_physics import PUFOMJWarpSolverCfg
from .lafan_selected import MOTION_DIR, MOTION_NAMES

@configclass
class UFOSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot = RP1_24DOF_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
    contact_forces = TerrainContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=4,
        track_friction_forces=True,
        track_air_time=False,
    )


@configclass
class UFOCommandsCfg:
    motion = mdp.UFOMotionCommandCfg(
        asset_name="robot",
        motion_dir=MOTION_DIR,
        motion_names=MOTION_NAMES,
        clip_overlap_seconds=2.0,
        phase_curriculum=True,
        eval_curriculum=True,
        # These references descend stairs absent from the flat training scene.
        excluded_motion_names=(
            "stairs_climbing_down_loop_R_102__A301_M",
            "stairs_climbing_down_stop_R_103__A301",
        ),
    )


@configclass
class UFOActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        class_type=mdp.BodyImpactJointPositionAction,
        asset_name="robot", joint_names=[".*"], scale=0.4, use_default_offset=True,
    )


@configclass
class UFOObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.25,
        )
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        local_self = ObsTerm(func=mdp.local_self_obs)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()

    @configclass
    class VelocityTargetCfg(ObsGroup):
        velocity_target_yaw = ObsTerm(func=mdp.pufo_velocity_target_yaw)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    velocity_target_yaw: VelocityTargetCfg = VelocityTargetCfg()

    @configclass
    class TransitionKinematicsCfg(ObsGroup):
        transition_kinematics = ObsTerm(func=mdp.pufo_transition_kinematics)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    transition_kinematics: TransitionKinematicsCfg = TransitionKinematicsCfg()


@configclass
class UFOEventCfg:
    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.05, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    randomize_rigid_body_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link", "waist_yaw_link"]),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    scale_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    scale_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    scale_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_joint"]),
            "friction_distribution_params": (0.8, 1.2),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    resample_motion = EventTerm(
        func=mdp.resample_motion_for_reset,
        mode="reset",
        params={"command_name": "motion"},
    )

    randomize_joint_calibration = EventTerm(
        func=mdp.randomize_joint_calibration,
        mode="reset",
        params={"offset_range": (-0.03, 0.03)},
    )
    reset_root_state = EventTerm(
        func=mdp.reset_root_state_from_motion,
        mode="reset",
        params={"command_name": "motion"},
    )
    reset_joint_state = EventTerm(
        func=mdp.reset_joint_state_from_motion,
        mode="reset",
        params={"command_name": "motion", "joint_pos_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )


@configclass
class UFORewardsCfg:
    penalty_action_rate = RewTerm(
        func=mdp.penalty_action_rate,
        weight=-0.2,
    )
    sound_suppression_acc_per_foot = RewTerm(
        func=mdp.sound_suppression_acc_per_foot,
        weight=-5e-3,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    limits_dof_pos = RewTerm(
        func=mdp.limits_dof_pos,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    penalty_body_impact = RewTerm(
        func=mdp.pufo_penalty_body_impact,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["waist_yaw_link", ".*_shoulder_.*_link", ".*_hip_.*_link"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["waist_yaw_link", ".*_shoulder_.*_link", ".*_hip_.*_link"],
                preserve_order=True,
            ),
            "force_threshold_ratio": 0.05,
            "smooth_l1_beta": 0.25,
            "impact_velocity_scale": 1.0,
            "impact_velocity_cap": 2.0,
            "severity_cap": 4.0,
        },
    )
    penalty_slippage = RewTerm(
        func=mdp.pufo_penalty_slippage,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll_link"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll_link"),
        },
    )
    penalty_ankle_roll = RewTerm(
        func=mdp.penalty_ankle_roll,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*ankle_roll.*")},
    )
    feet_stumble = RewTerm(
        func=mdp.pufo_feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll_link")},
    )

@configclass
class UFOTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class PhysicsPresetCfg(PresetCfg):
    isaacsim_physx = PhysxCfg()
    ovphysx = OvPhysxCfg()
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp = NewtonCfg(
        solver_cfg=PUFOMJWarpSolverCfg(
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            iterations=600,
            tolerance=1.0e-2,
            ls_iterations=80,
            update_data_interval=1,
            # Allocation limits, not solver accuracy; an overflow raises. njmax is per environment.
            # nconmax is a pool shared by all environments (nconmax * num_envs contacts) and sizes
            # the convex-collision work buffers, the largest simulator allocation.
            njmax=1024,
            nconmax=128,
        ),
        num_substeps=2,
        debug_mode=False,
    )
    default = newton_mjwarp


@configclass
class UFOEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(physics=PhysicsPresetCfg())
    scene: UFOSceneCfg = UFOSceneCfg()
    commands: UFOCommandsCfg = UFOCommandsCfg()
    actions: UFOActionsCfg = UFOActionsCfg()
    observations: UFOObservationsCfg = UFOObservationsCfg()
    events: UFOEventCfg = UFOEventCfg()
    rewards: UFORewardsCfg = UFORewardsCfg()
    terminations: UFOTerminationsCfg = UFOTerminationsCfg()

    def __post_init__(self):
        self.compute_final_obs = True
        self.scene.env_spacing = 5.0
        self.sim.physics_material = self.scene.terrain.physics_material
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        # The custom RoboParty actuator config is not Newton-native; use the
        # host-executed actuator path while keeping Newton as the physics solver.
        self.sim.use_newton_actuators = False
