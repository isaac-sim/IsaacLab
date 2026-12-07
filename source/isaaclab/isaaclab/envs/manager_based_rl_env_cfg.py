# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from types import FunctionType
from typing import TYPE_CHECKING

import torch

from ..utils import configclass
from .common import VecEnvStepReturn
from .manager_based_env_cfg import ManagerBasedEnvCfg

if TYPE_CHECKING:
    from .manager_based_rl_env import ManagerBasedRLEnv


@configclass
class ManagerBasedRLEnvCfg(ManagerBasedEnvCfg):
    """Configuration for a reinforcement learning environment with the manager-based workflow."""

    # ui settings
    class_type: type | str = "{DIR}.manager_based_rl_env:ManagerBasedRLEnv"
    """The environment class constructed from this configuration."""

    ui_window_class_type: type | str | None = "isaaclab.envs.ui.manager_based_rl_env_window:ManagerBasedRLEnvWindow"

    # general settings
    step_fn: Callable[[ManagerBasedRLEnv, torch.Tensor], VecEnvStepReturn] | str | None = None
    """Function bound as the environment's ``step`` method during initialization.

    The function receives the environment and a batch of actions and returns observations,
    rewards, terminated flags, truncated flags, and extras. It owns the complete step,
    including physics, counters, resets, observations, and any recorder calls.
    Defaults to None, which uses the environment class's ``step`` implementation.
    Use a module-level function or its ``module:qualname`` reference so configuration
    dumps can reconstruct it. Bind runtime dependencies in the calling workflow,
    rather than storing closures or partial functions in configuration.
    Changing this setting after initialization does not rebind the method.
    """

    autoreset: bool = True
    """Whether step resets completed episodes, including visualizer reset requests.

    Set False when the caller owns episode boundaries: step returns the completed
    transition without resetting, so the caller can capture and export it before
    calling reset. Visualizer reset requests must then be consumed by that caller.
    ``compute_final_obs`` is unnecessary in this mode because observations already
    describe the completed transition.
    """

    is_finite_horizon: bool = False
    """Whether the learning task is treated as a finite or infinite horizon problem for the agent.
    Defaults to False, which means the task is treated as an infinite horizon problem.

    This flag handles the subtleties of finite and infinite horizon tasks:

    * **Finite horizon**: no penalty or bootstrapping value is required by the the agent for
      running out of time. However, the environment still needs to terminate the episode after the
      time limit is reached.
    * **Infinite horizon**: the agent needs to bootstrap the value of the state at the end of the episode.
      This is done by sending a time-limit (or truncated) done signal to the agent, which triggers this
      bootstrapping calculation.

    If True, then the environment is treated as a finite horizon problem and no time-out (or truncated) done signal
    is sent to the agent. If False, then the environment is treated as an infinite horizon problem and a time-out
    (or truncated) done signal is sent to the agent.

    Note:
        The base :class:`ManagerBasedRLEnv` class does not use this flag directly. It is used by the environment
        wrappers to determine what type of done signal to send to the corresponding learning agent.
    """

    compute_final_obs: bool = False
    """Whether to capture the terminal observation before a Same-Step autoreset and expose it.

    Under Same-Step autoreset (see :attr:`~isaaclab.envs.ManagerBasedRLEnv.metadata`), an environment
    that terminates is reset within the same :meth:`~isaaclab.envs.ManagerBasedRLEnv.step` call, so the
    returned observation belongs to the *new* episode. When this flag is True, the observation is
    computed once more *before* the reset and stored under ``extras["final_obs"]``, so wrappers can
    report it as the true terminal observation for value bootstrapping.

    Defaults to False, which preserves the previous behavior: no terminal observation is captured,
    ``extras["final_obs"]`` is not populated, and the extra observation computation is skipped.

    Note:
        Currently consumed by the :class:`~isaaclab_rl.sb3.Sb3VecEnvWrapper` wrapper.
    """

    episode_length_s: float = MISSING
    """Duration of an episode (in seconds).

    Based on the decimation rate and physics time step, the episode length is calculated as:

    .. code-block:: python

        episode_length_steps = ceil(episode_length_s / (decimation_rate * physics_time_step))

    For example, if the decimation rate is 10, the physics time step is 0.01, and the episode length is 10 seconds,
    then the episode length in steps is 100.
    """

    # environment settings
    rewards: object = MISSING
    """Reward settings.

    Please refer to the :class:`isaaclab.managers.RewardManager` class for more details.
    """

    terminations: object = MISSING
    """Termination settings.

    Please refer to the :class:`isaaclab.managers.TerminationManager` class for more details.
    """

    curriculum: object | None = None
    """Curriculum settings. Defaults to None, in which case no curriculum is applied.

    Please refer to the :class:`isaaclab.managers.CurriculumManager` class for more details.
    """

    commands: object | None = None
    """Command settings. Defaults to None, in which case no commands are generated.

    Please refer to the :class:`isaaclab.managers.CommandManager` class for more details.
    """

    def validate_config(self):
        """Require custom steps to have a reconstructible configuration reference."""
        if self.step_fn is not None and not isinstance(self.step_fn, str):
            if not isinstance(self.step_fn, FunctionType) or "<" in self.step_fn.__qualname__:
                raise ValueError("step_fn must be a module-level function or a module:qualname string")

    def play_mode(self):
        """Adjust the configuration for interactive playback and policy inference.

        Play scripts call this method after the configuration is fully initialized (i.e. after
        :meth:`__post_init__`) unless the user requests the training configuration as-is.
        The base implementation applies defaults that are useful for most tasks:

        * caps the number of environments at 50 to keep the scene lightweight, and
        * disables observation corruption for all observation groups.

        Override this method in a task configuration to customize playback behavior. Call
        ``super().play_mode()`` to keep the shared defaults.
        """
        # make a smaller scene for play
        self.scene.num_envs = min(self.scene.num_envs, 50)
        # disable observation corruption for all observation groups
        for group_name in getattr(self.observations, "__dataclass_fields__", {}):
            group = getattr(self.observations, group_name)
            if hasattr(group, "enable_corruption"):
                group.enable_corruption = False
