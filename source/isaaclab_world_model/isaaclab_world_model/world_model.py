# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Model lifecycle independent of simulation packages and remote services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from .spec import TensorSpec

if TYPE_CHECKING:
    import torch


class WorldModelAttribute(StrEnum):
    """Inputs the neural backend can write to a world model before each :meth:`WorldModel.update`."""

    JOINT_TARGETS = "joint_targets"
    """Joint position targets of the chunk [m or rad], shape ``(N, chunk_length, num_joints)``."""

    START_JOINT_STATE = "start_joint_state"
    """Joint positions before the chunk [m or rad], shape ``(N, num_joints)``."""


@dataclass(frozen=True)
class WorldModelSpec:
    """Static properties a model declares to the manager."""

    chunk_length: int
    """Frames predicted by one :meth:`WorldModel.update`, and joint targets it consumes."""

    fps: int
    """Frame rate of the predicted frames [Hz]."""

    image_size: tuple[int, int] | None = None
    """Legacy camera height and width [pixels]. Typed state-only models need no image size."""

    max_envs: int | None = None
    """Largest number of environments one model instance serves, or ``None`` for no limit."""

    views: tuple[str, ...] = ("camera",)
    """Names of the camera views the model predicts. Each world-model camera shows one of them, selected with
    :attr:`~isaaclab_neural.renderers.NeuralRendererCfg.view`."""

    inputs: tuple[str, ...] = (WorldModelAttribute.JOINT_TARGETS, WorldModelAttribute.START_JOINT_STATE)
    """Inputs the model needs, from :class:`WorldModelAttribute`. The manager writes each with
    :meth:`WorldModel.write` before every update, and rejects a model that needs an input the backend does not
    provide."""

    outputs: tuple[str, ...] = ("rgb",)
    """Camera outputs the model predicts for each view, named as camera data types
    (:class:`~isaaclab.renderers.RenderBufferKind`), such as ``"rgb"`` or ``"depth"``."""

    input_specs: dict[str, TensorSpec] = field(default_factory=dict)
    """Typed inputs, keyed like :attr:`inputs`. Empty for legacy adapters with scene-dependent joint counts."""

    output_specs: dict[str, TensorSpec] = field(default_factory=dict)
    """Typed outputs named ``entity/attribute``; camera entities are views, state entities can be robots or objects.
    Shapes exclude the environment dimension and include the chunk dimension when the output is temporal."""

    reset_specs: dict[str, TensorSpec] = field(default_factory=dict)
    """Initial conditions accepted by reset, named ``entity/attribute``. Empty selects the legacy image reset."""

    reset_at_chunk_boundary: bool = True
    """Whether resets must wait until an inference chunk completes."""

    joint_state_source: str = "command"
    """The articulation compatibility path exposes commanded joint positions; predicted state needs a state binding."""


class WorldModel(ABC):
    """Interface of a learned model with declared inputs and outputs.

    The neural articulation manager supplies joint commands and consumes camera chunks. Simulation-data adapters
    can bind other declared inputs and state outputs. Each implementation maps its inputs to its own action space.

    An implementation is built as ``class_type(cfg, num_envs, device)`` and keeps what it needs of those.
    Construction is cheap and weights load on the first call. Joint targets and frames are torch tensors on the
    simulation device, so a model that runs on the GPU keeps them there.
    """

    @abstractmethod
    def spec(self) -> WorldModelSpec:
        """Return the model's static properties."""

    @abstractmethod
    def reset(
        self, env_ids: list[int], images: dict[str, dict[str, torch.Tensor]], prompts: list[str], seeds: list[int]
    ) -> None:
        """Restart the selected environments from their start images.

        The manager calls it right before :meth:`update`, for the environments that reset since the last chunk. The
        start images are the environment's frames until that chunk's frames arrive.

        Args:
            env_ids: Environments to restart.
            images: For each of the model's views and outputs, the start frame of each selected environment, shape
                ``(K, H, W, C)``, on the simulation device; RGB is ``uint8`` with ``C = 3``.
            prompts: Task description of each selected environment.
            seeds: Sampling seed of each selected environment.
        """

    @abstractmethod
    def write(self, name: str, value: torch.Tensor) -> None:
        """Set one of the model's :attr:`~WorldModelSpec.inputs` for the next :meth:`update`.

        Args:
            name: A :class:`WorldModelAttribute` the model lists in its spec.
            value: The input of every environment, on the simulation device. It is the manager's buffer, valid until
                the update returns.
        """

    @abstractmethod
    def update(self) -> None:
        """Predict the next chunk for all environments from the inputs written since the last update."""

    @abstractmethod
    def read(self, view: str, output: str) -> torch.Tensor:
        """Return one output of one view from the last :meth:`update`.

        Args:
            view: One of the model's :attr:`~WorldModelSpec.views`.
            output: One of the model's :attr:`~WorldModelSpec.outputs`.

        Returns:
            Frames of shape ``(N, chunk_length, H, W, C)`` with the layout of the start frames, on the simulation
            device, valid until the next update.
        """

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""
