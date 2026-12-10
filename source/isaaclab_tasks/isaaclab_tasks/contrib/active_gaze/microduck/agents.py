# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO agents of the MicroDuck active-vision tasks."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlRNNModelCfg

_MODELS = "isaaclab_tasks.contrib.active_gaze.microduck.models"


@configclass
class BoundedGaussianDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    """Configuration of :class:`~isaaclab_tasks.contrib.active_gaze.microduck.models.BoundedGaussianDistribution`."""

    class_name: str = f"{_MODELS}:BoundedGaussianDistribution"
    init_std: float = 0.5
    """The standard deviation training starts with, in units of a full action."""
    min_std: float = 0.05
    """Least standard deviation."""
    max_std: float = 0.5
    """Greatest standard deviation: the noise may shrink as the policy learns, and not grow past where it starts."""


@configclass
class TargetCuedReadoutCfg:
    """Configuration of :class:`~isaaclab_tasks.contrib.active_gaze.microduck.models.TargetCuedReadout`."""

    width: int = 128
    """Features the tokens are narrowed to, and of each query's result."""
    heads: int = 4
    """Attention heads."""
    free_queries: int = 3
    """Queries that do not depend on the instruction."""


@configclass
class TargetCuedModelCfg(RslRlRNNModelCfg):
    """Configuration of :class:`~isaaclab_tasks.contrib.active_gaze.microduck.models.TargetCuedModel`."""

    class_name: str = f"{_MODELS}:TargetCuedModel"
    rnn_type: str = "gru"
    rnn_hidden_dim: int = 128
    rnn_num_layers: int = 1
    readout_cfg: TargetCuedReadoutCfg = TargetCuedReadoutCfg()
    """The readout of the token map."""
    instruction_group: str = "instruction"
    """The observation group that holds which kind of object to reach."""


@configclass
class MicroDuckActiveVisionPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO for a recurrent actor that reads the tokens of a frozen DINOv3 for the object it is told to reach.

    The instruction is a query that attends over the 8 x 8 map of patch tokens, beside three queries that do not
    depend on it; a GRU remembers what they found and the body's senses, and an MLP gets the present features and
    the memory side by side. The actor's noise is bounded: resting the gaze on a thing, or following it, takes steps
    smaller than a full one. Household search lifts the upper bound. The critic is an MLP that sees where every
    object is.
    """

    num_steps_per_env = 24
    save_interval = 50
    obs_groups = {"actor": ["policy", "instruction", "retina"], "critic": ["critic"]}
    clip_actions = 1.0
    actor = TargetCuedModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=BoundedGaussianDistributionCfg(),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=4,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        # The adaptive schedule swung between its floor and its ceiling within twenty iterations.
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class MicroDuckHouseholdSearchPPORunnerCfg(MicroDuckActiveVisionPPORunnerCfg):
    """The shared recipe for household search, with no upper bound on the actor's noise.

    The objects of this task stand still, and its policy learns better when the noise is free to grow: over 2,400
    iterations on 8 GPUs it reached the target in 87.9% of episodes, against 82.1% with the shared bound of 0.5.
    """

    experiment_name = "microduck_household_search"
    max_iterations = 2400

    def __post_init__(self):
        super().__post_init__()
        self.actor.distribution_cfg.max_std = 1.0e6


@configclass
class MicroDuckHouseholdPursuitPPORunnerCfg(MicroDuckActiveVisionPPORunnerCfg):
    """The shared recipe for household pursuit."""

    experiment_name = "microduck_household_pursuit"
    max_iterations = 2000
