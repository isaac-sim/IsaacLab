# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The policy network of the MicroDuck active-vision tasks, and its bounded action noise."""

from __future__ import annotations

import torch
from rsl_rl.models import CNNModel, MLPModel
from rsl_rl.modules import RNN, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn


class BoundedGaussianDistribution(GaussianDistribution):
    """A Gaussian whose learned standard deviation is kept between two bounds.

    The tasks clip their actions to [-1, 1], so past a deviation of about one more noise costs a policy nothing, and
    PPO's entropy bonus then raises it without end, until every action sampled in training is a full step one way or
    the other. A gaze that moves by full steps cannot rest on a thing or follow it.

    RSL-RL's own range clamps the deviation where it is used, which leaves a parameter that has passed a bound with no
    gradient to bring it back. Here the parameter itself is put back inside the bounds before every use.

    Args:
        output_dim: Number of actions.
        init_std: The standard deviation training starts with.
        min_std: Least standard deviation.
        max_std: Greatest standard deviation.
        learn_std: Whether the standard deviation is learned.
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        min_std: float = 1.0e-6,
        max_std: float = 1.0e6,
        learn_std: bool = True,
    ) -> None:
        super().__init__(output_dim, init_std, (min_std, max_std), "scalar", learn_std)

    def update(self, mlp_output: torch.Tensor) -> None:
        with torch.no_grad():
            self.std_param.clamp_(self.std_range[0], self.std_range[1])
        super().update(mlp_output)


class TargetCuedReadout(nn.Module):
    """Reads a map of patch tokens for the thing the policy was told to find.

    Every token is brought to unit scale per feature, narrowed, and given a learned vector for its place on the map.
    A few queries then attend over the tokens, once: the first is the vector of the kind of thing to find, so what it
    gathers and where it gathers it from depend on the instruction; the others are the same whatever the instruction,
    and gather what else the scene holds. Each query's result leaves through a layer norm, so the readout's output has
    unit scale from its first step on, whatever its weights.

    Args:
        token_dim: Features of a token.
        patches: Tokens on the map.
        kinds: Kinds of thing the policy can be told to find: the size of the instruction.
        width: Features the tokens are narrowed to, and of each query's result.
        heads: Attention heads.
        free_queries: Queries that do not depend on the instruction.
    """

    output_channels = None
    """RSL-RL's CNN model asks this of an image encoder: ``None`` says the output is flat."""

    def __init__(
        self, token_dim: int, patches: int, kinds: int, width: int = 128, heads: int = 4, free_queries: int = 3
    ) -> None:
        super().__init__()
        self.standardise = EmpiricalNormalization(token_dim)
        self.embed = nn.Linear(token_dim, width)
        self.place = nn.Parameter(torch.empty(patches, width).normal_(std=0.02))
        self.token_norm = nn.LayerNorm(width)
        self.cues = nn.Parameter(torch.empty(kinds, width).normal_())
        """The query of each kind of thing, shape (kinds, width)."""
        self.free = nn.Parameter(torch.empty(free_queries, width).normal_())
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attended_norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.output_norm = nn.LayerNorm(width)
        self.output_dim = (1 + free_queries) * width

    def forward(self, tokens: torch.Tensor, instruction: torch.Tensor) -> torch.Tensor:
        """Read the tokens for the instructed kind.

        Args:
            tokens: The token map, shape (batch, token_dim, height, width).
            instruction: The kind to find as a one-hot vector, shape (batch, kinds).

        Returns:
            The instructed query's result, then the free queries', shape (batch, (1 + free_queries) * width).
        """
        cued = (instruction @ self.cues)[:, None]
        queries = torch.cat((cued, self.free.expand(len(tokens), -1, -1)), dim=1)
        return self.read(tokens, queries)[0].flatten(start_dim=1)

    def read(
        self, tokens: torch.Tensor, queries: torch.Tensor, with_weights: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Let queries attend over the tokens.

        Args:
            tokens: The token map, shape (batch, token_dim, height, width).
            queries: The queries, shape (batch, queries, width).
            with_weights: Whether to return where each query attended.

        Returns:
            Each query's result, shape (batch, queries, width), and its attention over the map's tokens in row-major
            order, averaged over the heads, shape (batch, queries, patches), or ``None``.
        """
        patches = tokens.flatten(start_dim=2).transpose(1, 2)
        patches = self.token_norm(self.embed(self.standardise(patches)) + self.place)
        queries = self.query_norm(queries)
        attended, weights = self.attention(queries, patches, patches, need_weights=with_weights)
        hidden = self.attended_norm(queries + attended)
        return self.output_norm(hidden + self.mix(hidden)), weights

    def update_statistics(self, tokens: torch.Tensor) -> None:
        """Take a batch of token maps into the mean and deviation each token feature is standardised with."""
        self.standardise.update(tokens.flatten(start_dim=2).transpose(1, 2).flatten(end_dim=1))


class TargetCuedModel(CNNModel):
    """A recurrent model that reads a token map for the thing it is told to find.

    One observation group holds the instruction: which kind of thing to find, as a one-hot vector. It is one of the
    model's 1D groups, and a :class:`TargetCuedReadout` takes it to choose what to look for in the model's one token
    map. A recurrent layer reads the normalised 1D observations and the readout's output at every step, and the MLP
    head gets those features and the layer's output side by side: what the policy can do from the present image alone
    does not have to pass through the memory, and the memory adds what earlier images showed.

    Args:
        obs: Observation dictionary.
        obs_groups: Dictionary mapping observation sets to lists of observation groups.
        obs_set: Observation set this model uses, such as "actor".
        output_dim: Dimension of the output.
        hidden_dims: Hidden dimensions of the MLP head.
        activation: Activation function of the MLP.
        obs_normalization: Whether to normalize the 1D observations.
        network_cfg: Configuration of the network after the memory. ``None`` uses the default MLP.
        distribution_cfg: Configuration of the output distribution.
        rnn_type: Type of the recurrent layer, "gru" or "lstm".
        rnn_hidden_dim: Size of the recurrent layer's state.
        rnn_num_layers: Number of recurrent layers.
        readout_cfg: Arguments of :class:`TargetCuedReadout` after the sizes the observations give.
        instruction_group: The observation group that holds the instruction.
    """

    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        network_cfg: dict | None = None,
        distribution_cfg: dict | None = None,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 128,
        rnn_num_layers: int = 1,
        readout_cfg: dict | None = None,
        instruction_group: str = "instruction",
    ) -> None:
        groups = obs_groups[obs_set]
        maps = [group for group in groups if obs[group].dim() == 4]
        if len(maps) != 1 or instruction_group not in groups or obs[instruction_group].dim() != 2:
            raise ValueError("The model reads one token map and an instruction that is one of its 1D groups.")
        tokens = obs[maps[0]]
        readout = TargetCuedReadout(
            tokens.shape[1], tokens.shape[2] * tokens.shape[3], obs[instruction_group].shape[-1], **(readout_cfg or {})
        )
        self.instruction_group = instruction_group
        # The parent sizes the MLP head from _get_latent_dim, so the memory's size has to be known first.
        self.rnn_hidden_dim = rnn_hidden_dim
        # The parent takes the readout as an encoder made elsewhere, which RSL-RL allows for encoders that models
        # share.
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            network_cfg,
            distribution_cfg,
            cnns={maps[0]: readout},
        )
        self.rnn = RNN(self.obs_dim + self.cnn_latent_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)

    @property
    def readout(self) -> TargetCuedReadout:
        """The readout of the token map."""
        return self.cnns[self.obs_groups_2d[0]]

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Encode the observations and append what the memory holds.

        During a rollout ``obs`` is one step of every environment and the memory's state is kept in the model. During
        an update ``obs`` holds padded trajectories of shape ``(time, trajectories, ...)``, ``masks`` marks their real
        steps and ``hidden_state`` is the state each trajectory began with; the result then has the shape
        ``(time, environments, features)``, as the update's actions and returns do.
        """
        if masks is None:
            features = self.encode(obs)
            return torch.cat([features, self.rnn(features).squeeze(0)], dim=-1)
        # Encode only the real steps: padding would cost the readout a token map for every step a trajectory is short
        # of the longest.
        groups = (*self.obs_groups, *self.obs_groups_2d)
        encoded = self.encode({group: obs[group][masks] for group in groups})
        features = encoded.new_zeros(*masks.shape, encoded.shape[-1])
        features[masks] = encoded
        memory = self.rnn(features, masks, hidden_state)
        return torch.cat([unpad_trajectories(features, masks), memory], dim=-1)

    def encode(self, obs: TensorDict | dict[str, torch.Tensor]) -> torch.Tensor:
        """Features of one step of each environment: the normalised 1D observations, then what the readout finds in
        the token map for the instruction."""
        seen = self.readout(obs[self.obs_groups_2d[0]], obs[self.instruction_group])
        return torch.cat([MLPModel.get_latent(self, obs), seen], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update the statistics of the 1D observations and of the tokens."""
        super().update_normalization(obs)
        self.readout.update_statistics(obs[self.obs_groups_2d[0]])

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Clear the memory of the environments that are done, or set it."""
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        """Return the memory's state."""
        return self.rnn.hidden_state

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Detach the memory's state from the computation graph."""
        self.rnn.detach_hidden_state(dones)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("TorchScript export of the target-cued model is not written.")

    def as_onnx(self) -> nn.Module:
        raise NotImplementedError("ONNX export of the target-cued model is not written.")

    def _get_latent_dim(self) -> int:
        """Return the size of what the MLP head receives: the features and the memory's output."""
        return super()._get_latent_dim() + self.rnn_hidden_dim
