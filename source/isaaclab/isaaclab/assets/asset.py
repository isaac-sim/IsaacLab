# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .. import sim as sim_utils
from ..cloner.cloner_cfg import expand_env_regex_ns
from ..sim import schemas
from ..utils import replace, validate
from .articulation.articulation_cfg import ArticulationCfg

if TYPE_CHECKING:
    from pxr import Usd

    from ..sim import SimulationContext
    from .asset_base_cfg import AssetBaseCfg


class Asset:
    """An asset that is authored without creating a runtime simulation view."""

    cfg: AssetBaseCfg
    """A copy of the configuration used to author the asset."""

    def __init__(self, cfg: AssetBaseCfg, sim: SimulationContext):
        """Author an asset from its configuration on the simulation's stage.

        Args:
            cfg: Configuration for the asset.
            sim: The simulation the asset belongs to.

        Raises:
            RuntimeError: If the configured spawner does not return a valid prim.
        """
        validate(cfg)
        self.cfg = replace(cfg, prim_path=expand_env_regex_ns(cfg.prim_path))
        self._sim = sim
        self.stage: Usd.Stage = sim.stage
        self._prim: Usd.Prim | None = None

        if self.cfg.spawn is not None:
            with sim_utils.use_stage(self.stage):
                spawn_path = self.cfg.spawn.spawn_path or self.cfg.prim_path
                self._prim = self.cfg.spawn.func(
                    spawn_path,
                    self.cfg.spawn,
                    translation=self.cfg.init_state.pos,
                    orientation=self.cfg.init_state.rot,
                )
                if not self._prim:
                    raise RuntimeError(f"Could not spawn prim at path {spawn_path}.")
                if isinstance(self.cfg, ArticulationCfg):
                    # Author on every matching source articulation before the scene clones it.
                    schemas.define_actuator_properties(spawn_path, self.cfg.actuators, stage=self.stage)

    @property
    def prim(self) -> Usd.Prim | None:
        """The prim returned by the spawner, or ``None`` when no spawner is configured."""
        return self._prim

    def set_visibility(self, visible: bool, env_ids: Sequence[int] | None = None):
        """Set the visibility of the asset prims.

        Args:
            visible: Whether to make the prims visible.
            env_ids: Environment indices. Defaults to all instances.
        """
        if not hasattr(self, "_prims"):
            self._prims = sim_utils.find_matching_prims(self.cfg.prim_path, self.stage)
        if env_ids is None:
            env_ids = range(len(self._prims))
        elif isinstance(env_ids, torch.Tensor):
            env_ids = env_ids.detach().cpu().tolist()
        for env_id in env_ids:
            sim_utils.set_prim_visibility(self._prims[env_id], visible)
