# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configurations for tactile CNN, no-tactile asymmetric, and privileged-state nut threading."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from isaaclab_tasks.utils import PresetCfg


def _default_mlp_actor_cfg() -> RslRlMLPModelCfg:
    return RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            std_type="log",
            std_range=(0.01, 2.0),
        ),
    )


@configclass
class _NutThreadingBasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Shared PPO hyperparameters, critic, and schedule for all nut-threading modalities."""

    num_steps_per_env = 16
    max_iterations = 3000
    save_interval = 100
    clip_actions = 1.0
    actor: RslRlMLPModelCfg | RslRlCNNModelCfg = _default_mlp_actor_cfg()
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.000625,
        num_learning_epochs=4,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )


@configclass
class NutThreadingTactilePPORunnerCfg(_NutThreadingBasePPORunnerCfg):
    """Asymmetric PPO runner: CNN + MLP actor on tactile deformation maps, MLP critic on privileged state."""

    experiment_name = "nut_threading_tactile"
    obs_groups = {"actor": ["policy", "tactile"], "critic": ["policy", "critic"]}
    actor = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[32, 64, 64],
            kernel_size=[8, 4, 3],
            stride=[4, 2, 1],
            padding="none",
            activation="relu",
        ),
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            std_type="log",
            std_range=(0.01, 2.0),
        ),
    )


@configclass
class NutThreadingNoTactilePPORunnerCfg(_NutThreadingBasePPORunnerCfg):
    """Asymmetric no-tactile PPO runner: MLP actor on proprio + noisy nut/bolt pose, MLP critic on privileged state."""

    experiment_name = "nut_threading_no_tactile"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}


@configclass
class NutThreadingPrivilegedPPORunnerCfg(_NutThreadingBasePPORunnerCfg):
    """Privileged state-oracle PPO runner (MLP actor and critic) serving as tactile ablation upper bound."""

    experiment_name = "nut_threading_privileged"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class NutThreadingPPORunnerPresetsCfg(PresetCfg):
    """RSL-RL PPO runner presets keyed by observation modality (tactile default, no_tactile, privileged)."""

    default = NutThreadingTactilePPORunnerCfg()
    no_tactile = NutThreadingNoTactilePPORunnerCfg()
    privileged = NutThreadingPrivilegedPPORunnerCfg()
