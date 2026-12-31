# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Selection-aware scene entities for heterogeneous physics views."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import field
from typing import TYPE_CHECKING

import torch

from isaaclab.cloner import path as cloner_path
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import BaseArticulation, BaseRigidObject, BaseRigidObjectCollection
    from isaaclab.scene import InteractiveScene


@configclass
class SceneEntitySelectionCfg(SceneEntityCfg):
    """Scene entity resolved across a heterogeneous subset of environments.

    In addition to resolving joints, bodies, tendons, and collection objects like
    :class:`~isaaclab.managers.SceneEntityCfg`, this configuration maps global environment IDs to
    the instance rows of the entity's physics view. Environments that do not contain the entity map
    to ``-1``.
    """

    env_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long), init=False, repr=False)
    """Global environment ID of each physics-view instance row, shape ``(num_instances,)``."""

    instance_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long), init=False, repr=False)
    """Physics-view instance row of each environment, or ``-1`` if absent, shape ``(num_envs,)``."""

    aligned_ids: dict[str, slice | torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    """Indices for reading each paired asset in this entity's environment order."""

    def resolve(self, scene: InteractiveScene):
        """Resolve names and prepare the indices for this physics view."""
        super().resolve(scene)
        entity = scene[self.name]
        template = scene.cloner_cfg.clone_template
        ids = view_env_ids(entity, template)
        if len(set(ids)) != len(ids) or any(i < 0 or i >= scene.num_envs for i in ids):
            raise ValueError(f"Expected one instance per environment for '{self.name}'.")
        self.env_ids = torch.tensor(ids, dtype=torch.long, device=entity.device)
        self.instance_ids = torch.full((scene.num_envs,), -1, dtype=torch.long, device=entity.device)
        self.instance_ids[self.env_ids] = torch.arange(len(ids), device=entity.device)

        # A matching view can be read directly. Only a different order needs a gather.
        self.aligned_ids = {}
        for task in scene.cloner_cfg.clone_combinations:
            if self.name not in task.assets:
                continue
            for name in task.assets:
                if name == self.name:
                    continue
                other = view_env_ids(scene[name], template)
                if ids == other:
                    self.aligned_ids[name] = slice(None)
                    continue
                positions = {env_id: i for i, env_id in enumerate(other)}
                if len(other) != len(ids) or positions.keys() != set(ids):
                    raise ValueError(f"Assets in {task.assets} must share the same environments.")
                self.aligned_ids[name] = torch.tensor([positions[i] for i in ids], device=entity.device)

    def select(
        self, env_ids: Sequence[int] | slice | torch.Tensor, *, strict: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local and global IDs in request order. Strict selection rejects missing instances."""
        if isinstance(env_ids, torch.Tensor):
            env_ids = env_ids.to(self.instance_ids.device)
        indices = self.instance_ids[env_ids, ...]
        present = indices >= 0
        if strict and not bool(present.all()):
            raise ValueError(f"Some requested environments contain no '{self.name}'.")
        indices = indices[present]
        return indices, self.env_ids[indices]

    def scatter_to_envs(self, values: torch.Tensor, *, fill_value: float | int | bool = 0) -> torch.Tensor:
        """Scatter physics-view values into global environment order.

        Args:
            values: Values whose first dimension follows this entity's physics-view instance order.
            fill_value: Value assigned to environments that do not contain the entity. Defaults to 0.

        Returns:
            Values in global environment order on the same device as ``values``.

        Raises:
            ValueError: If the values do not have an instance dimension or its length does not match
                the entity's physics view.
        """
        if values.ndim == 0:
            raise ValueError("Expected values to have an instance dimension.")
        if values.shape[0] != self.env_ids.numel():
            raise ValueError(f"Expected {self.env_ids.numel()} values for '{self.name}', got {values.shape[0]}.")

        result = values.new_full((self.instance_ids.numel(), *values.shape[1:]), fill_value)
        return result.index_copy_(0, self.env_ids.to(values.device), values)


def view_env_ids(
    entity: BaseArticulation | BaseRigidObject | BaseRigidObjectCollection, env_template: str
) -> list[int]:
    """Read the global environment IDs in physics-view order."""
    view = entity.root_view
    if hasattr(view, "world_ids"):
        return view.world_ids.numpy().tolist()
    env_ids = []
    for prim_path in view.prim_paths[: entity.num_instances]:
        matched = cloner_path.match(prim_path, env_template)
        if matched is None:
            raise ValueError(f"Prim path '{prim_path}' is not under the environment template '{env_template}'.")
        env_ids.append(int(matched.instance))
    return env_ids
