# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from .rnd_cfg import RslRlRndCfg
from .symmetry_cfg import RslRlSymmetryCfg

#########################
# Model configurations #
#########################


@configclass
class RslRlResidualMLPCfg:
    """Configuration of the residual BatchNorm network used by FlashSAC."""

    class_name: str = "ResidualMLP"
    """The network class resolved by RSL-RL."""

    hidden_dim: int = 256
    """Width of the residual stream."""

    num_blocks: int = 2
    """Number of residual blocks."""

    expansion: int = 4
    """Width multiplier inside each residual block."""

    batch_norm_momentum: float = 0.01
    """Momentum of the BatchNorm running statistics."""


@configclass
class RslRlMLPModelCfg:
    """Configuration for the MLP model."""

    class_name: str = "MLPModel"
    """The model class name. Defaults to MLPModel."""

    hidden_dims: list[int] = MISSING
    """The hidden dimensions of the MLP network."""

    activation: str = MISSING
    """The activation function for the MLP network."""

    obs_normalization: bool = False
    """Whether to normalize the observation for the model. Defaults to False."""

    distribution_cfg: DistributionCfg | None = None
    """The configuration for the output distribution. Defaults to None, in which case no distribution is used."""

    @configclass
    class DistributionCfg:
        """Configuration for the output distribution."""

        class_name: str = MISSING
        """The distribution class name."""

    @configclass
    class GaussianDistributionCfg(DistributionCfg):
        """Configuration for the Gaussian output distribution."""

        class_name: str = "GaussianDistribution"
        """The distribution class name. Default is GaussianDistribution."""

        init_std: float = MISSING
        """The initial standard deviation of the output distribution."""

        std_type: Literal["scalar", "log"] = "scalar"
        """The parameterization type of the output distribution's standard deviation. Default is scalar."""

        std_range: tuple[float, float] = (1e-6, 1e6)
        """The (min, max) range the output distribution's standard deviation is clamped to. Default is (1e-6, 1e6)."""

    @configclass
    class HeteroscedasticGaussianDistributionCfg(GaussianDistributionCfg):
        """Configuration for the heteroscedastic Gaussian output distribution."""

        class_name: str = "HeteroscedasticGaussianDistribution"
        """The distribution class name. Default is HeteroscedasticGaussianDistribution."""

    @configclass
    class SquashedGaussianDistributionCfg(DistributionCfg):
        """Reparameterized Gaussian with scalar or per-action lower and upper bounds."""

        class_name: str = "SquashedGaussianDistribution"
        """The distribution class resolved by RSL-RL."""

        action_range: tuple[float | list[float], float | list[float]] = (-1.0, 1.0)
        """Lower and upper bounds in the environment's raw action coordinates."""

        std_range: tuple[float, float] = (math.exp(-5.0), math.exp(2.0))
        """Clamping bounds for the Gaussian standard deviation before squashing."""

        init_std: float | None = None
        """Initial Gaussian standard deviation; None keeps the network's initialization."""


@configclass
class RslRlResidualMLPModelCfg(RslRlMLPModelCfg):
    """MLP model with an optional residual network implementation."""

    network_cfg: RslRlResidualMLPCfg | None = None
    """Optional network implementation; None keeps the standard MLP."""


@configclass
class RslRlQMLPModelCfg(RslRlResidualMLPModelCfg):
    """State-action critic using the same configurable networks as the actor."""

    class_name: str = "QMLPModel"
    """The critic model class resolved by RSL-RL."""


@configclass
class RslRlRNNModelCfg(RslRlMLPModelCfg):
    """Configuration for RNN model."""

    class_name: str = "RNNModel"
    """The model class name. Defaults to RNNModel."""

    rnn_type: str = MISSING
    """The type of RNN to use. Either "lstm" or "gru"."""

    rnn_hidden_dim: int = MISSING
    """The dimension of the RNN layers."""

    rnn_num_layers: int = MISSING
    """The number of RNN layers."""


@configclass
class RslRlCNNModelCfg(RslRlMLPModelCfg):
    """Configuration for CNN model."""

    class_name: str = "CNNModel"
    """The model class name. Defaults to CNNModel."""

    @configclass
    class CNNCfg:
        output_channels: tuple[int] | list[int] = MISSING
        """The number of output channels for each convolutional layer for the CNN."""

        kernel_size: int | tuple[int] | list[int] = MISSING
        """The kernel size for the CNN."""

        stride: int | tuple[int] | list[int] = 1
        """The stride for the CNN. Defaults to 1."""

        dilation: int | tuple[int] | list[int] = 1
        """The dilation for the CNN. Defaults to 1."""

        padding: Literal["none", "zeros", "reflect", "replicate", "circular"] = "none"
        """The padding for the CNN. Defaults to none."""

        norm: Literal["none", "batch", "layer"] | tuple[str] | list[str] = "none"
        """The normalization for the CNN. Defaults to none."""

        activation: str = MISSING
        """The activation function for the CNN."""

        max_pool: bool | tuple[bool] | list[bool] = False
        """Whether to use max pooling for the CNN. Defaults to False."""

        global_pool: Literal["none", "max", "avg"] = "none"
        """The global pooling for the CNN. Defaults to none."""

        flatten: bool = True
        """Whether to flatten the output of the CNN. Defaults to True."""

    cnn_cfg: CNNCfg = MISSING
    """The configuration for the CNN(s)."""


############################
# Algorithm configurations #
############################


@configclass
class RslRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm."""

    class_name: str = "PPO"
    """The algorithm class name. Defaults to PPO."""

    num_learning_epochs: int = MISSING
    """The number of learning epochs per update."""

    num_mini_batches: int = MISSING
    """The number of mini-batches per update."""

    learning_rate: float = MISSING
    """The learning rate for the policy."""

    schedule: str = MISSING
    """The learning rate schedule."""

    gamma: float = MISSING
    """The discount factor."""

    lam: float = MISSING
    """The lambda parameter for Generalized Advantage Estimation (GAE)."""

    entropy_coef: float = MISSING
    """The coefficient for the entropy loss."""

    desired_kl: float = MISSING
    """The desired KL divergence."""

    max_grad_norm: float = MISSING
    """The maximum gradient norm."""

    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    """The optimizer to use. Defaults to adam."""

    value_loss_coef: float = MISSING
    """The coefficient for the value loss."""

    use_clipped_value_loss: bool = MISSING
    """Whether to use clipped value loss."""

    clip_param: float = MISSING
    """The clipping parameter for the policy."""

    normalize_advantage_per_mini_batch: bool = False
    """Whether to normalize the advantage per mini-batch. Defaults to False.

    If True, the advantage is normalized over the mini-batches only.
    Otherwise, the advantage is normalized over the entire collected trajectories.
    """

    share_cnn_encoders: bool = False
    """Whether to share the CNN networks between actor and critic, in case CNNModels are used. Defaults to False."""

    use_mixed_precision: bool = False
    """Whether to run the policy update in bfloat16 autocast. Defaults to False."""

    use_cuda_graph: bool = False
    """Whether to capture all learning epochs of an update in one CUDA graph. Defaults to False.

    RSL-RL does not yet capture recurrent models or RND. Multi-GPU training runs the update eagerly.
    """

    rnd_cfg: RslRlRndCfg | None = None
    """The RND configuration. Defaults to None, in which case RND is not used."""

    symmetry_cfg: RslRlSymmetryCfg | None = None
    """The symmetry configuration. Defaults to None, in which case symmetry is not used."""


#########################
# Runner configurations #
#########################


@configclass
class RslRlBaseRunnerCfg:
    """Base configuration of the runner."""

    seed: int = 42
    """The seed for the experiment. Defaults to 42."""

    device: str = "cuda:0"
    """The device for the rl-agent. Defaults to cuda:0."""

    compute_final_obs: bool = False
    """Whether the environment must capture pre-reset observations."""

    torch_compile_mode: Literal["default", "max-autotune-no-cudagraphs"] | None = None
    """The :func:`torch.compile` mode for actor and critic. Defaults to None (disabled)."""

    num_steps_per_env: int = MISSING
    """The number of steps per environment per update."""

    init_at_random_ep_len: bool = True
    """Whether to randomize each environment's episode length before learning.

    Defaults to True. Disable this for curricula whose first recorded outcomes must come from
    complete episodes.
    """

    max_iterations: int = MISSING
    """The maximum number of iterations."""

    obs_groups: dict[str, list[str]] = MISSING
    """A mapping from observation groups to observation sets.

    The keys of the dictionary are predefined observation sets used by the underlying algorithm
    and values are lists of observation groups provided by the environment.

    For instance, if the environment provides a dictionary of observations with groups "policy", "images",
    and "privileged", these can be mapped to algorithmic observation sets as follows:

    .. code-block:: python

        obs_groups = {
            "actor": ["policy", "images"],
            "critic": ["policy", "privileged"],
        }

    This way, the actor will receive the "policy" and "images" observations, and the critic will
    receive the "policy" and "privileged" observations.

    For more details, please check ``vec_env.py`` in the rsl_rl library.
    """

    clip_actions: float | None = None
    """The clipping value for actions. If None, then no clipping is done. Defaults to None.

    .. note::
        This clipping is performed inside the :class:`RslRlVecEnvWrapper` wrapper.
    """

    check_for_nan: bool = True
    """Whether to check for NaN values coming from the environment."""

    save_interval: int = MISSING
    """The number of iterations between saves."""

    experiment_name: str = MISSING
    """The experiment name."""

    run_name: str = ""
    """The run name. Defaults to empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    logger: Literal["tensorboard", "neptune", "wandb"] = "tensorboard"
    """The logger to use. Defaults to tensorboard."""

    neptune_project: str = "isaaclab"
    """The neptune project name. Defaults to "isaaclab"."""

    wandb_project: str = "isaaclab"
    """The wandb project name. Defaults to "isaaclab"."""

    resume: bool = False
    """Whether to resume a previous training. Defaults to False.

    For distillation, resume restores a student checkpoint; a fresh student requires an explicit teacher checkpoint.
    """

    load_run: str = ".*"
    """The run directory to load. Defaults to ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Defaults to ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """


@configclass
class RslRlOnPolicyRunnerCfg(RslRlBaseRunnerCfg):
    """Configuration of the runner for on-policy algorithms."""

    class_name: str = "OnPolicyRunner"
    """The runner class name. Defaults to OnPolicyRunner."""

    actor: RslRlMLPModelCfg = MISSING
    """The actor configuration."""

    critic: RslRlMLPModelCfg = MISSING
    """The critic configuration."""

    algorithm: RslRlPpoAlgorithmCfg = MISSING
    """The algorithm configuration."""
