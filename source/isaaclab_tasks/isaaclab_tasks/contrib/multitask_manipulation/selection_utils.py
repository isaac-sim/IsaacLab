# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map each manipulation task's physics views to its environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.cloner import path as cloner_path

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


class AssetSelection:
    """One physics view's environment order and the indices for reading each asset in that order."""

    def __init__(self, env_ids: tuple[int, ...], all_ids: torch.Tensor):
        if len(set(env_ids)) != len(env_ids) or any(i < 0 or i >= len(all_ids) for i in env_ids):
            raise ValueError("Expected one instance per environment for a multitask asset.")
        self.env_ids = torch.tensor(env_ids, device=all_ids.device, dtype=torch.long)
        self._env_to_instance = torch.full_like(all_ids, -1)
        self._env_to_instance[self.env_ids] = all_ids[: len(env_ids)]
        self.env_mask = self._env_to_instance >= 0
        self.instance_ids: dict[str, slice | torch.Tensor] = {}

    def select(self, env_ids: Sequence[int] | slice | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local and global IDs of requested environments containing this asset."""
        indices = self._env_to_instance[env_ids, ...]
        indices = indices[indices >= 0]
        return indices, self.env_ids[indices]


def build_asset_selections(scene: InteractiveScene) -> dict[str, AssetSelection]:
    """Align each task's assets once. Matching views need no permutation."""
    selections = {}
    for task in scene.cloner_cfg.clone_combinations:
        layouts = {}
        for name in task.assets:
            asset = scene[name]
            view = asset.root_view
            if hasattr(view, "world_ids"):
                ids = tuple(view.world_ids.numpy().tolist())
            else:
                paths = view.prim_paths[: asset.num_instances]
                ids = tuple(int(cloner_path.match(path, scene.cloner_cfg.clone_template).instance) for path in paths)
            if ids not in layouts:
                layouts[ids] = AssetSelection(ids, scene._ALL_INDICES)
            selections[name] = layouts[ids]

        if len({frozenset(ids) for ids in layouts}) > 1:
            raise ValueError(f"Assets in {task.assets} must share the same environments.")
        for view in layouts.values():
            for name in task.assets:
                asset = selections[name]
                view.instance_ids[name] = slice(None) if asset is view else asset._env_to_instance[view.env_ids]
    return selections
