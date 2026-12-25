# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from isaaclab_tasks.core.velocity.config.symmetry_cfg import ANGULAR, LEFT_RIGHT, VELOCITY_ACTIONS, XYZ

QUAT = ("qx", "qy", "qz", "qw")


@configclass
class G1MPMRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO with left/right mirrored samples and a mirror loss on the actor."""

    num_steps_per_env = 24
    max_iterations = 20_000
    save_interval = 1000
    experiment_name = "g1_29dof_mpm_rough"
    obs_groups = {"actor": ["policy", "command"], "critic": ["critic", "command", "privileged"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.1,
            reflections={"y": LEFT_RIGHT},
            observations={
                "base_ang_vel": ANGULAR,
                "projected_gravity": XYZ,
                "base_quat": QUAT,
                "base_lin_vel": XYZ,
                "joint_pos": ("joints",),
                "joint_vel": ("joints",),
                "actions": ("last_action",),
                "velocity_commands": ("x", "y", "angular_z", *QUAT),
                "foot_height": ("bodies",),
                "foot_contact": ("bodies",),
                "foot_contact_force": ("bodies", "fx", "fy", "fz"),
                "foot_air_time": ("bodies",),
                "particle_friction": (1.0,),
                "particle_density": (1.0,),
                "particle_young_modulus": (1.0,),
                "particle_yield_pressure": (1.0,),
            },
            actions=VELOCITY_ACTIONS,
        ),
    )


@configclass
class G1MPMFlatPPORunnerCfg(G1MPMRoughPPORunnerCfg):
    experiment_name = "g1_29dof_mpm_flat"
