# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL configurations of the Franka stack tasks."""

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class FrankaStackPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Train a Franka stacking policy from robot and cube state with PPO."""

    num_steps_per_env = 32
    max_iterations = 2500
    save_interval = 100
    experiment_name = "stack_franka"
    init_at_random_ep_len = False
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3, std_range=(0.05, 0.3)),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.90,
        desired_kl=0.01,
        max_grad_norm=1.0,
        use_cuda_graph=True,
    )


@configclass
class FrankaStackCameraPPORunnerCfg(FrankaStackPPORunnerCfg):
    """Fine-tune a camera policy with a critic on the full state."""

    max_iterations = 2000
    experiment_name = "stack_franka_camera"
    obs_groups = {"actor": ["policy", "image", "wrist_image"], "critic": ["critic"]}
    actor = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            activation="relu",
            norm="layer",
        ),
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.1, std_range=(0.05, 0.3)),
    )
    algorithm = replace(
        FrankaStackPPORunnerCfg().algorithm,
        num_learning_epochs=3,
        learning_rate=1.0e-5,
        schedule="fixed",
        use_mixed_precision=False,
    )


@configclass
class FrankaStackCameraDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Distill a state policy into a camera policy using student rollouts and the teacher's actions."""

    num_steps_per_env = 16
    max_iterations = 5000
    save_interval = 100
    experiment_name = "stack_franka_camera"
    init_at_random_ep_len = False
    obs_groups = {"student": ["policy", "image", "wrist_image"], "teacher": ["critic"]}
    student = replace(FrankaStackCameraPPORunnerCfg().actor, distribution_cfg=None)
    teacher = FrankaStackPPORunnerCfg().actor
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        gradient_length=1,
        learning_rate=1.0e-4,
        max_grad_norm=1.0,
    )
