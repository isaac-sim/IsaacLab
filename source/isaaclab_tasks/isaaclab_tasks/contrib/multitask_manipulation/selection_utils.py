# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map each manipulation task's physics views to its environments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

from isaaclab.cloner import path as cloner_path
from isaaclab.physics import PhysicsEvent
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext


class AssetSelection:
    """Environment IDs in physics order and the inverse lookup for resets."""

    def __init__(self, env_ids: tuple[int, ...], all_ids: torch.Tensor):
        if len(set(env_ids)) != len(env_ids) or any(i < 0 or i >= len(all_ids) for i in env_ids):
            raise ValueError("Expected one instance per environment for a multitask asset.")
        self.env_ids = torch.tensor(env_ids, device=all_ids.device, dtype=torch.long)
        self.instance_ids = torch.full_like(all_ids, -1)
        self.instance_ids[self.env_ids] = all_ids[: len(env_ids)]
        self.env_mask = self.instance_ids >= 0
        # Reorder this asset to match a named partner, e.g. the robot and its lift object.
        self.in_order_of: dict[str, slice | torch.Tensor] = {}

    def select(self, env_ids: Sequence[int] | slice | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local and global IDs of requested environments containing this asset."""
        indices = self.instance_ids[env_ids, ...]
        indices = indices[indices >= 0]
        return indices, self.env_ids[indices]


class MultitaskScene(InteractiveScene):
    """Keep each task's selection local to the scene and share it across manager terms."""

    def __init__(self, cfg: InteractiveSceneCfg, sim: SimulationContext):
        super().__init__(cfg, sim)
        # Physics views bind at order 10, before managers resolve terms at order 20.
        sim.backend_manager.register_callback(self._bind_selections, PhysicsEvent.PHYSICS_READY, order=15, owner=self)

    def _bind_selections(self, event) -> None:
        """Match the assets in each clone combination once, before any commands or rewards run."""
        self.selection: dict[str, AssetSelection] = {}
        self._reset_groups = {}
        for task in self.cloner_cfg.clone_combinations:
            layouts = {}
            for name in task.assets:
                asset = self[name]
                view = asset.root_view
                if hasattr(view, "world_ids"):
                    ids = tuple(view.world_ids.numpy().tolist())
                else:
                    paths = view.prim_paths[: asset.num_instances]
                    ids = tuple(int(cloner_path.match(path, self._env_fmt).instance) for path in paths)
                if ids not in layouts:
                    layouts[ids] = AssetSelection(ids, self._ALL_INDICES)
                self.selection[name] = layouts[ids]
                self._reset_groups.setdefault(layouts[ids], []).append(asset)

            if len({frozenset(ids) for ids in layouts}) > 1:
                raise ValueError(f"Assets in {task.assets} must share the same environments.")
            for selection in layouts.values():
                for name in task.assets:
                    other = self.selection[name]
                    selection.in_order_of[name] = (
                        slice(None) if selection is other else selection.instance_ids[other.env_ids]
                    )

    def reset(
        self, env_ids: Sequence[int] | slice | torch.Tensor | None = None, env_mask: wp.array | None = None
    ) -> None:
        """Translate global reset requests to the instances of each task."""
        if env_mask is not None:
            mask = wp.to_torch(env_mask)
            for selection, assets in self._reset_groups.items():
                local_mask = wp.from_torch(mask[selection.env_ids])
                for asset in assets:
                    asset.reset(env_mask=local_mask)
        elif env_ids is None or isinstance(env_ids, slice) and env_ids == slice(None):
            super().reset()
        else:
            for selection, assets in self._reset_groups.items():
                indices, _ = selection.select(env_ids)
                if indices.numel():
                    for asset in assets:
                        asset.reset(env_ids=indices)
