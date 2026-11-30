# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import math

from isaaclab.managers import CurriculumTermCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import preset

from robolab.assets.robots.roboparty import RP1_24DOF_CFG, RP1_24DOF_OLD_PD_CFG
from robolab.utils.data_paths import motion_data_dir
import robolab.tasks.manager_based.amp.mdp as mdp

from .amp_env_cfg import AmpEnvCfg, CommandsCfg
from .mdp.commands import FilteredUniformVelocityCommandCfg
from .mdp.curriculums import VelocityTrackingCurriculum

# AMP discriminator end-effectors. Full-body key points duplicate joint_pos and
# make the disc too easy to saturate; ankles/knees/wrists match parkour AMP.
KEY_BODY_NAMES = [
    ".*_ankle_roll_link",
    ".*_knee_link",
    ".*_elbow_link",
    ".*_wrist_link",
    ".*_shoulder_pitch_link",
]
AMP_NUM_STEPS = 3


RP1_BODY_NAMES = tuple(RP1_24DOF_CFG.body_ordering)
_FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def configure_self_contact_sensors(scene, sensor_name, physics_dt, body_names):
    """Use native Newton filtering and per-body PhysX ground filters."""
    sensor = getattr(scene, sensor_name)
    # GA preserves terrain prim paths; the alternative covers older Newton mesh labels.
    terrain_shapes = ["/World/ground/.*|shape_[0-9]+"] if scene.terrain.terrain_type == "generator" else ["/World/ground/.*"]
    sensor.filter_shape_prim_expr = preset(
        default=terrain_shapes, isaacsim_physx=[], newton_mjwarp=terrain_shapes
    )
    ground_path = (
        "/World/ground/terrain/mesh" if scene.terrain.terrain_type == "generator"
        else "/World/ground/terrain/GroundPlane/CollisionPlane"
    )
    # PhysX supports only one sensor body per filtered contact sensor.
    for body in body_names:
        setattr(scene, "self_contact_" + body, preset(
            default=None,
            isaacsim_physx=ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/.*" + body,
                filter_prim_paths_expr=[ground_path],
                history_length=3,
                update_period=physics_dt,
            ),
            newton_mjwarp=None,
        ))


@configclass
class RP1AmpRewardsCfg:
    """Rewards of the official RP1-AMP-Run task (terms with zero weight there are omitted).

    Term names follow the official task so logs compare directly.
    """

    # -- Task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.5,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=1.5,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # -- Alive
    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    # -- Base Link
    link_ang_vel_xy_l2 = RewTerm(
        func=mdp.link_ang_vel_xy_l2, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link", "waist_yaw_link"])},
    )
    link_orientation = RewTerm(
        func=mdp.link_orientation, weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link", "waist_yaw_link"])},
    )
    low_height_penalty = RewTerm(
        func=mdp.low_height_penalty, weight=-2.0,
        params={"min_height": 0.65, "std": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    )

    # -- Joint
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-2e-4)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_jerk_l2 = RewTerm(func=mdp.action_jerk_l2, weight=-0.02)
    joint_rated_velocity = RewTerm(func=mdp.joint_rated_velocity_limit, weight=-0.05)
    joint_rated_effort = RewTerm(func=mdp.joint_rated_effort_limit, weight=-0.04)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
    joint_torque_saturation_l2 = RewTerm(
        func=mdp.joint_torque_saturation_l2, weight=-0.1,
        params={"limit_ratio": 0.95, "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.2,
        params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=[
                "left_shoulder_roll_joint", "right_shoulder_roll_joint",
                "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
                "left_wrist_joint", "right_wrist_joint",
            ], preserve_order=True
        )},
    )
    running_elbow_bend_exp = RewTerm(
        func=mdp.rp1_running_elbow_bend_exp, weight=0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["left_elbow_joint", "right_elbow_joint"], preserve_order=True
            ),
            "target_bend_deg": 105.0,
            "std_deg": 30.0,
            "zero_bend_deg": 90.0,
            "low_speed": 1.5,
            "high_speed": 2.0,
        },
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_hip_yaw_joint", "right_hip_yaw_joint"])},
    )

    # -- Feet
    high_speed_flight = RewTerm(
        func=mdp.high_speed_flight, weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET, preserve_order=True),
            "speed_gate": 1.5,
            "full_speed": 2.0,
            "target_flight_time": 0.12,
            "max_forward_lean": math.radians(15.0),
            "asset_cfg": SceneEntityCfg("robot", body_names=["waist_yaw_link"]),
        },
    )
    feet_air_time_low_speed = RewTerm(
        func=mdp.feet_air_time_low_speed, weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET, preserve_order=True),
            "threshold": 0.4,
            "low_speed": 0.8,
            "high_speed": 1.2,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    feet_distance = RewTerm(
        func=mdp.feet_distance_y, weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll.*"]), "min": 0.20, "max": 0.7},
    )
    knee_distance = RewTerm(
        func=mdp.feet_distance_y, weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_knee.*"]), "min": 0.14, "max": 0.7},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.3,
        params={
            "contact_history_length": 3,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_contact_force_l2 = RewTerm(
        func=mdp.feet_contact_force_l2, weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot"),
            "force_threshold": 1.5,
            "command_name": "base_velocity",
            "low_force_threshold": 1.0,
            "low_speed": 1.5,
            "high_speed": 2.0,
            # Worst substep counts twice as much as the interval mean.
            "peak_weight": 2.0 / 3.0,
            "mean_weight": 1.0 / 3.0,
        },
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_self_contacts, weight=-0.5,
        params={
            "ground_sensor_names": tuple("self_contact_" + body for body in RP1_BODY_NAMES),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )


@configclass
class RP1AmpCurriculumCfg:
    velocity_tracking = CurriculumTermCfg(
        func=VelocityTrackingCurriculum,
        params={
            "command_name": "base_velocity",
            "min_velocity": 1.0,
            "max_velocity": 3.0,
            "step_size": 0.1,
            "lin_vel_threshold": (0.60, 0.75),
            "ang_vel_threshold": (0.0, 0.0),
        },
    )


@configclass
class RP1CommandsCfg(CommandsCfg):
    # 5% standing, 70% single-axis, 25% mixed; yaw rate sampled directly (no heading command).
    base_velocity = FilteredUniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.05,
        single_axis_probability=0.7,
        min_abs_lin_velocity=0.4,
        min_abs_ang_velocity=0.4,
        heading_command=False,
        per_env_speed_caps=True,
        log_success_rate=False,
        debug_vis=True,
        ranges=FilteredUniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class RP1AmpEnvCfg(AmpEnvCfg):
    """RP1 locomotion with the rewards, speed curriculum and velocity command of the official RP1-AMP-Run."""

    rewards: RP1AmpRewardsCfg = RP1AmpRewardsCfg()
    curriculum: RP1AmpCurriculumCfg = RP1AmpCurriculumCfg()
    commands: RP1CommandsCfg = RP1CommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RP1_24DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.78)
        self.sim.use_newton_actuators = False
        configure_self_contact_sensors(self.scene, "contact_forces", self.sim.dt, RP1_BODY_NAMES)
        self.motion_data.motion_dataset.motion_data_dir = motion_data_dir("rp1")
        self.motion_data.motion_dataset.key_body_names = KEY_BODY_NAMES
        self.motion_data.motion_dataset.motion_data_weights = {

            "neutral_walk_ff_180_R_002__A534": 1.0,
            "neutral_walk_ff_180_R_002__A534_M": 1.0,
            # "walk_ff_loop_180_R_001__A048": 1.0,
            # "walk_arc_ccw_loop_L_002__A041": 1.0,
            # "walk_arc_cw_loop_001__A048": 1.0,
            
            # "run_start_180_R_001__A345": 1.0,
            # "run_stop_180_R_001__A345": 1.0,
            # "run_loop_180_R_003__A326": 1.0,

            # "jog_forward_A021": 1.0,
            # "jog_arc_ccw_loop_003__A041": 1.0,
            # "jog_arc_cw_loop_004__A045": 1.0,
            
            "stand_still": 1.0,
            "move_back": 1.0,
            "move_l": 1.0,
            "move_r": 1.0,
            "turn_l": 1.0,
            "turn_r": 1.0,

            # ACCAD male retargets (50Hz, hhtools -> 4-key xyzw)
            "B4_-_Stand_to_Walk_backwards_stageii": 1.0,
            "B1_-_stand_to_walk_stageii": 1.0,
            # "B9_-__Walk_turn_left_90_stageii": 1.0,
            # "B10_-__Walk_turn_left_45_stageii": 1.0,
            # "B13_-__Walk_turn_right_90_stageii": 1.0,
            # "B14_-__Walk_turn_right_45_t2_stageii": 1.0,
            # "B15_-__Walk_turn_around_stageii": 1.0,
            # "Walk_B16_-_Walk_turn_change_stageii": 1.0,

            "C1_-_stand_to_run_stageii": 1.0,
            "C3_-_run_stageii": 1.0,
            "C5_-_walk_to_run_stageii": 1.0,
            # "C11_-_run_turn_left_90_stageii": 1.0,
            # "C12_-_run_turn_left_45_stageii": 1.0,
            # "C14_-_run_turn_right_90_stageii": 1.0,
            # "C15_-_run_turn_right_45_stageii": 1.0,

        }
        self.motion_data.motion_dataset.sampling_mode = "command_match"
        self.motion_data.motion_dataset.command_name = "base_velocity"
        self.motion_data.motion_dataset.command_match_temperature = 0.5
        self.motion_data.motion_dataset.command_match_min_probability = 0.05
        self.motion_data.motion_dataset.command_match_direction_weight = 1.0
        self.motion_data.motion_dataset.command_match_direction_threshold = 0.3
        # Like official, zero commands use similarity sampling over the full library.
        self.motion_data.motion_dataset.command_match_cruise_speed_threshold = 0.3
        self.motion_data.motion_dataset.command_match_cruise_min_fraction = 0.1
        self.observations.disc.history_length = AMP_NUM_STEPS
        self.observations.disc.key_body_pos_b.params = {
            "asset_cfg": SceneEntityCfg("robot", body_names=KEY_BODY_NAMES, preserve_order=True)
        }
        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS

        self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["base_link", "waist_yaw_link"]
        )
        for term in vars(self.rewards).values():
            if term is not None and "command_name" in term.params:
                term.params["command_name"] = "base_velocity"
        self.observations.policy.velocity_commands.params["command_name"] = "base_velocity"
        self.observations.critic.velocity_commands.params["command_name"] = "base_velocity"
        self.curriculum.velocity_tracking.params["command_name"] = "base_velocity"


@configclass
class RP1AmpOldPDEnvCfg(RP1AmpEnvCfg):
    """Matched AMP experiment with only the legacy proportional/derivative gains."""

    def __post_init__(self):
        super().__post_init__()
        old_actuator = RP1_24DOF_OLD_PD_CFG.copy().actuators["all_joints"]
        self.scene.robot.actuators["all_joints"].stiffness = old_actuator.stiffness
        self.scene.robot.actuators["all_joints"].damping = old_actuator.damping


@configclass
class RP1AmpEnvCfg_PLAY(RP1AmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.velocity_tracking = None
        # Without the curriculum the caps would stay at the initial 1 m/s.
        self.commands.base_velocity.per_env_speed_caps = False
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 3.0)
        self.scene.num_envs = 1
        self.episode_length_s = 20.0
        self.observations.policy.enable_corruption = False
