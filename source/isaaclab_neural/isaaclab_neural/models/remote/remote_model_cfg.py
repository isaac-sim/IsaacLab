# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of a world model served by another process."""

from __future__ import annotations

from typing import Literal

from isaaclab_world_model_server.protocol import DEFAULT_ENDPOINT, DEFAULT_TIMEOUT_S

from isaaclab.utils import configclass

from ...world_model import ModelCfg


@configclass
class RemoteModelCfg(ModelCfg):
    """A world model served by a world-model service (:mod:`isaaclab_world_model_server`) in its own process.

    The service loads the model and fixes the chunk length, frame rate, image size and inputs; the client reads them
    from the service.
    """

    class_type: type | str = "{DIR}.remote_model:RemoteWorldModel"

    endpoint: str | list[str] = DEFAULT_ENDPOINT
    """Service endpoint: ``unix:///path`` on this machine or ``tcp://host:port``.

    A list names several services, for example one per GPU. The environments are then split into contiguous shares
    of near-equal size, one per service in list order, and the services generate their shares at the same time."""

    timeout: float = DEFAULT_TIMEOUT_S
    """Wait per service request [s]. A chunk of many environments can take minutes."""

    transport: Literal["auto", "cuda_ipc", "socket"] = "auto"
    """How chunks reach the simulation: ``"cuda_ipc"`` keeps them on the GPU, for a service on this machine whose GPU
    this process can access directly; ``"socket"`` sends them through host memory; ``"auto"`` picks CUDA IPC when it
    is available."""
