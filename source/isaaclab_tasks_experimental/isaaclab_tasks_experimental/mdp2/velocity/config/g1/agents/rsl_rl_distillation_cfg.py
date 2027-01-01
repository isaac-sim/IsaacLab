# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL configuration that distills the G1 height-scan policy into the depth-camera policy."""

from dataclasses import MISSING

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlSymmetryCfg,
)

from ..symmetry import G1_SYMMETRY_CFG
from .rsl_rl_ppo_cfg import G1RoughPPORunnerCfg


@configclass
class MirrorDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = f"{__package__}.distillation:MirrorDistillation"
    symmetry_cfg: RslRlSymmetryCfg = MISSING


@configclass
class G1RoughCameraRunnerCfg(RslRlDistillationRunnerCfg):
    seed = 42
    num_steps_per_env = 24
    max_iterations = 24000
    save_interval = 250
    experiment_name = "g1_rough_camera"
    obs_groups = {"student": ["proprio_history", "depth"], "teacher": ["proprio", "height_scan"]}
    student = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            padding="zeros",
            activation="relu",
            flatten=True,
        ),
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = replace(
        G1RoughPPORunnerCfg().actor, distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0)
    )
    algorithm = MirrorDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
        max_grad_norm=1.0,
        optimizer="adam",
        loss_type="mse",
        symmetry_cfg=G1_SYMMETRY_CFG,
    )
