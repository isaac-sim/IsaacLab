# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configurations for tactile CNN, no-tactile asymmetric, and privileged-state nut threading."""

from __future__ import annotations

import math
from dataclasses import field
from typing import Any

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from isaaclab_tasks.utils import PresetCfg

_MLP_HIDDEN_DIMS = [512, 256, 256, 128]
_STD_RANGE = (0.01, round(math.exp(2.0), 3))
_GAUSS_DIST_CFG = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log", std_range=_STD_RANGE)


def _layernorm_mlp_network_cfg() -> dict[str, Any]:
    return {
        "class_name": "rsl_rl.modules:MLP",
        "hidden_dims": list(_MLP_HIDDEN_DIMS),
        "activation": "elu",
        "norm": "layer",
    }


@configclass
class _LayerNormMLPModelCfg(RslRlMLPModelCfg):
    """Stock RSL-RL ``MLPModel`` configured with ``rsl_rl.modules.MLP(..., norm='layer')``."""

    hidden_dims: list[int] = field(default_factory=lambda: list(_MLP_HIDDEN_DIMS))
    activation: str = "elu"
    obs_normalization: bool = True
    network_cfg: dict[str, Any] = field(default_factory=_layernorm_mlp_network_cfg)


@configclass
class _LayerNormCNNModelCfg(RslRlCNNModelCfg):
    """Stock RSL-RL ``CNNModel`` configured with ``rsl_rl.modules.MLP(..., norm='layer')``."""

    hidden_dims: list[int] = field(default_factory=lambda: list(_MLP_HIDDEN_DIMS))
    activation: str = "elu"
    obs_normalization: bool = True
    network_cfg: dict[str, Any] = field(default_factory=_layernorm_mlp_network_cfg)


@configclass
class _NutThreadingBasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Shared PPO hyperparameters, LayerNorm MLP critic, and adaptive KL schedule."""

    num_steps_per_env = 16
    max_iterations = 3052  # 3052 * 16 * 1024 = 50,003,968 env steps
    save_interval = 500
    clip_actions = 1.0
    actor: RslRlMLPModelCfg | RslRlCNNModelCfg = _LayerNormMLPModelCfg(distribution_cfg=_GAUSS_DIST_CFG)
    critic = _LayerNormMLPModelCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.000625,  # 0.01 / 16 action dims
        num_learning_epochs=4,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class NutThreadingTactilePPORunnerCfg(_NutThreadingBasePPORunnerCfg):
    """Asymmetric PPO runner: CNN + LayerNorm MLP actor on tactile maps, LayerNorm MLP critic on privileged state."""

    experiment_name = "nut_threading_tactile"
    obs_groups = {"actor": ["policy", "tactile"], "critic": ["policy", "critic"]}
    actor = _LayerNormCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            # 60x60 -> 14x14 -> 6x6 -> 4x4; final 4x4 conv is an exact Linear(1024 -> 512) + ReLU projection.
            output_channels=[32, 64, 64, 512],
            kernel_size=[8, 4, 3, 4],
            stride=[4, 2, 1, 1],
            padding="none",
            activation="relu",
        ),
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log", std_range=_STD_RANGE),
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
