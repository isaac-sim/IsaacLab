# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for an external agent as an environment teleoperation source."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from .agent_client import DEFAULT_PORT
from .source_cfg import TeleopSourceCfg

if TYPE_CHECKING:
    from .agent_source import AgentSource


@configclass
class AgentSourceCfg(TeleopSourceCfg):
    """An external agent controlling one environment row over a local socket.

    The agent is a separate process, such as a program that runs model-written
    code. It reads observations and sends actions with
    :class:`~isaaclab_teleop.agent_client.AgentClient`; the task keeps its
    controllers, resets, and recorders. Anyone who can reach the address can
    drive the controlled action terms, so keep the default loopback address
    unless the network is trusted.
    """

    class_type: type[AgentSource] | str = "{DIR}.agent_source:AgentSource"

    action_dim: int = MISSING
    """Width of the agent's action vector.

    Without an ``action_adapter`` this must equal the action term's raw input width.
    """

    action_description: str = ""
    """Layout, frame, and units of the action vector, reported to the agent verbatim."""

    host: str = "127.0.0.1"
    """Address to listen on."""

    port: int = DEFAULT_PORT
    """Port to listen on; ``0`` selects a free port, which the source logs."""

    wait_for_agent: bool = False
    """Whether the environment waits at a step boundary until the agent has a command.

    Waiting gives the agent unlimited time to decide and makes its rollouts
    repeatable, but it pauses every environment row and every other input
    source. Leave it unset to run in real time alongside an operator or a
    policy: steps without an agent command then go to the policy.
    """

    wait_timeout_s: float | None = None
    """Longest wait for the agent's next command [s] before playback fails.

    ``None`` waits until interrupted. Only used with :attr:`wait_for_agent`.
    """

    stop_on_disconnect: bool = False
    """Whether playback ends when the connected agent disconnects.

    Set it when the agent's process starts the simulator, so that the simulator
    never outlives it. Otherwise the source keeps listening for the next agent.
    """

    observation_groups: list[str] | None = None
    """Observation groups the agent may read; ``None`` exposes every group of the task."""

    def validate_config(self) -> None:
        """Reject values that cannot describe a listening address or an action vector."""
        if type(self.action_dim) is not int or self.action_dim < 1:
            raise ValueError("AgentSourceCfg.action_dim must be a positive integer.")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("AgentSourceCfg.port must be an integer in [0, 65535].")
        if self.wait_timeout_s is not None and self.wait_timeout_s <= 0:
            raise ValueError("AgentSourceCfg.wait_timeout_s must be positive or None.")
