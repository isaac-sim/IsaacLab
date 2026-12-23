# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

_ACTOR_CFG = RslRlMLPModelCfg(
    hidden_dims=[128, 128],
    activation="elu",
    obs_normalization=True,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
)


@configclass
class NavigationLidarPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Original unbounded speed mean for existing warehouse checkpoints."""

    num_steps_per_env = 32
    max_iterations = 400
    save_interval = 25
    experiment_name = "nova_carter_lidar_legacy"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = _ACTOR_CFG
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=True,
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
    )


@configclass
class BoundedSpeedPPORunnerCfg(NavigationLidarPPORunnerCfg):
    """Train a scan-only warehouse policy with a forward speed mean in the drive's range."""

    # Keep checkpoint selectors from silently picking a policy trained with the kinematic base.
    experiment_name = "nova_carter_lidar"
    actor = replace(_ACTOR_CFG, class_name=f"{__package__}.models:BoundedSpeedActor")
