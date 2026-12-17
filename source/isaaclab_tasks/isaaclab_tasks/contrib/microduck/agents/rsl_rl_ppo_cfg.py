# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MicroDuck walking rsl_rl_ppo_cfg."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from isaaclab_tasks.utils import preset

from ..flat_env_cfg import MICRODUCK_STEPS_PER_ITERATION

MICRODUCK_SYMMETRY_CFG = RslRlSymmetryCfg(
    use_data_augmentation=True,
    reflections={
        "y": {"left_(.*)": r"right_\1", "right_(.*)": r"left_\1", "(.*)_left": r"\1_right", "(.*)_right": r"\1_left"}
    },
    observations={
        "imu": ("angular_x", "angular_y", "angular_z", "x", "y", "z"),
        "base_lin_vel": ("x", "y", "z"),
        "base_ang_vel": ("angular_x", "angular_y", "angular_z"),
        "projected_gravity": ("x", "y", "z"),
        "joint_pos": ("joints",),
        "joint_vel": ("joints",),
        "actions": ("last_action",),
        "velocity_commands": ("x", "y", "angular_z"),
        "head_pose_commands": ("angular_y", "angular_y", "angular_z", "angular_x"),
        "body_pose_commands": ("x", "y", "z", "angular_x", "angular_y", "angular_z"),
        "foot_height": ("bodies",),
        "foot_air_time": ("bodies",),
        "foot_contact": ("bodies",),
        "foot_contact_forces": ("bodies", "x", "y", "z"),
    },
    actions={"joint_pos": ("joints",)},
)
"""Left/right reflection of MicroDuck's servos, feet, and deployed observations."""


@configclass
class MicroDuckPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner for the MicroDuck velocity-tracking tasks."""

    num_steps_per_env = MICRODUCK_STEPS_PER_ITERATION
    max_iterations = "${microduck_scale:50000,${env.ngpus},${env.nnodes}}"
    save_interval = "${microduck_scale:250,${env.ngpus},${env.nnodes}}"
    experiment_name = preset(default="microduck_velocity_flat", backlash="microduck_velocity_flat_backlash")
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=0.001,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class MicroDuckRoughPPORunnerCfg(MicroDuckPPORunnerCfg):
    """The same PPO recipe with a separate experiment directory for rough terrain."""

    experiment_name = preset(default="microduck_velocity_rough", backlash="microduck_velocity_rough_backlash")


@configclass
class MicroDuckSymmetricPPORunnerCfg(MicroDuckPPORunnerCfg):
    """The flat walking runner with left/right data augmentation and no mirror loss."""

    experiment_name = preset(
        default="microduck_velocity_flat_symmetry", backlash="microduck_velocity_flat_backlash_symmetry"
    )

    def __post_init__(self):
        self.algorithm.symmetry_cfg = MICRODUCK_SYMMETRY_CFG.copy()


@configclass
class MicroDuckRoughSymmetricPPORunnerCfg(MicroDuckSymmetricPPORunnerCfg):
    """The rough walking runner with the same symmetry augmentation."""

    experiment_name = preset(
        default="microduck_velocity_rough_symmetry", backlash="microduck_velocity_rough_backlash_symmetry"
    )
