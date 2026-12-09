# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cosmos3 behind the :class:`~isaaclab_neural.world_model.WorldModel` interface, served by a separate process.

The Cosmos3 service (``isaaclab-cosmos-world-model-server``) loads the Cosmos Framework in its own environment, so
Isaac Lab does not install it. Its one input is ``controls``, which this client computes from joint targets with the
task's :class:`~.cosmos3_cfg.JointMappingCfg`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.utils.configclass import instantiate

from ...world_model import WorldModelAttribute
from ..remote import RemoteWorldModel

if TYPE_CHECKING:
    from .cosmos3_cfg import Cosmos3Cfg


class Cosmos3Model(RemoteWorldModel):
    """Client of the Cosmos3 world-model service."""

    cfg: Cosmos3Cfg

    def __init__(self, cfg: Cosmos3Cfg, num_envs: int, device: str):
        super().__init__(cfg, num_envs, device)
        self.mapping = None

    def model_inputs(self, service_inputs: dict) -> tuple[str, ...]:
        """The joint targets and the joint state before the chunk, which the joint mapping turns into ``controls``.

        Raises:
            ValueError: If the service does not take ``controls`` alone.
        """
        if set(service_inputs) != {"controls"}:
            raise ValueError(f"The service at {self.cfg.endpoint} is not a Cosmos3 service: it needs {service_inputs}.")
        return (WorldModelAttribute.JOINT_TARGETS, WorldModelAttribute.START_JOINT_STATE)

    def encode(self, inputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Convert the joint targets to normalized ``unified_v1`` controls with the task's joint mapping.

        The mapping runs on the host, so the targets are read once per chunk.
        """
        if self.mapping is None:
            self.mapping = instantiate(self.cfg.joint_mapping)
        targets = inputs[WorldModelAttribute.JOINT_TARGETS].cpu().numpy()
        start = inputs[WorldModelAttribute.START_JOINT_STATE].cpu().numpy()
        controls = np.stack([self.mapping.encode(targets[i], start[i]) for i in range(self.num_envs)])
        return {"controls": controls.astype(np.float32)}

    def input_specs(self, service_inputs: dict) -> dict:
        """Joint layouts depend on the task's mapping and are checked when the manager binds."""
        return {}

    def step_controls(self, controls: np.ndarray) -> torch.Tensor:
        """Predict the next chunk from normalized ``unified_v1`` controls shaped ``(N, T, 59)``.

        Replay of recorded controls uses this directly; the backend goes through :meth:`update`.
        """
        return self.step_inputs({"controls": np.asarray(controls, dtype=np.float32)})
