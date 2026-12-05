# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""PPO configuration for the Asimov-1 velocity task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Asimov1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """RSL-RL runner configuration for Asimov-1 rough-terrain velocity tracking."""

    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "asimov1_rough"
    # The policy observes its own last action. Unbounded, a large enough action puts the actor in its
    # linear range, where the fed-back action grows by about 7% per step; the quadratic action-rate
    # penalty then explodes the returns and the value loss diverges to NaN. With the 0.25 action scale,
    # 20 is a 5 rad joint target: beyond the joint offsets the policy reaches (about 3.1 rad) plus the
    # largest torque-saturating error (effort limit / stiffness, about 0.6 rad).
    clip_actions = 20.0
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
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
    )
