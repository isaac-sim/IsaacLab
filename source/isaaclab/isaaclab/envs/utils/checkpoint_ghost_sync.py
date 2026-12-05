# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keeps ghost slices of one environment on the reference slice's terrain, spawn state and commands."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from ..direct_rl_env import DirectRLEnv
    from ..direct_rl_env_cfg import DirectRLEnvCfg
    from ..manager_based_rl_env import ManagerBasedRLEnv
    from ..manager_based_rl_env_cfg import ManagerBasedRLEnvCfg

logger = logging.getLogger(__name__)

_TERRAIN_FIELDS = ("terrain_levels", "terrain_types", "env_origins")
"""Terrain placement tensors of every environment that the ghosts copy from the reference."""


class CheckpointGhostSync:
    """Synchronizes the slices of a single environment so that several policies can be compared.

    The environment is simulated with ``num_slices * slice_size`` worlds. Slice 0 is the reference; environment
    ``i`` of every other slice mirrors environment ``i`` of the reference. Whenever a reference environment resets,
    its ghost counterparts reset with it and receive the reference's spawn state. Velocity or pose commands are
    copied from the reference after every command update. Ghost environments that terminate on their own wait
    for the reference to reset.

    Manager-based and direct environments are supported. A direct environment has no command manager, so a goal
    that its task resamples during an episode is not mirrored and a ghost may chase a different target. Call
    :meth:`configure_env_cfg` on the env config before creating the environment, because per-environment
    randomization other than the reset events cannot be mirrored.
    """

    def __init__(self, env: ManagerBasedRLEnv | DirectRLEnv, slice_size: int, num_slices: int):
        """Attach to an environment and place every slice on the reference slice's terrain.

        Args:
            env: Environment simulated with at least ``slice_size * num_slices`` worlds. Worlds beyond the slices
                are not mirrored: they reset on their own and are expected to receive zero actions.
            slice_size: Number of environments per slice.
            num_slices: Number of slices, including the reference.

        Raises:
            TypeError: If the environment has no scene.
            ValueError: If the environment has fewer worlds than the slices need.
        """
        if not hasattr(env, "scene"):
            raise TypeError("Checkpoint Ghosts need an environment with a scene.")
        if slice_size < 1 or num_slices < 2 or env.num_envs < slice_size * num_slices:
            raise ValueError(
                f"Environment has {env.num_envs} envs, expected at least {num_slices} slices of {slice_size} envs."
            )
        self._reject_multi_asset_scene(env)
        self._env = env
        self._slice_size = slice_size
        self._num_slices = num_slices
        self._device = env.device
        self._reference_ids = torch.arange(slice_size, device=self._device)
        self._ghost_offsets = torch.arange(1, num_slices, device=self._device) * slice_size
        self._saved_terrain = self._save_terrain()
        self._sync_terrain()
        self._reset_idx_original = env._reset_idx
        self._commands = getattr(env, "command_manager", None)  # direct environments have none
        env._reset_idx = self._reset_idx
        if self._commands is not None:
            self._compute_commands_original = self._commands.compute
            self._commands.compute = self._compute_commands

    @staticmethod
    def _reject_multi_asset_scene(env: ManagerBasedRLEnv | DirectRLEnv) -> None:
        """Raise if an asset spawns different prototypes per environment, since a ghost would act on another object."""
        from isaaclab.sim.spawners.wrappers.wrappers_cfg import MultiAssetSpawnerCfg, MultiUsdFileCfg

        scene = env.scene
        assets = {**getattr(scene, "articulations", {}), **getattr(scene, "rigid_objects", {})}
        for name, asset in assets.items():
            spawn = getattr(getattr(asset, "cfg", None), "spawn", None)
            if isinstance(spawn, (MultiAssetSpawnerCfg, MultiUsdFileCfg)):
                raise ValueError(
                    f"Scene asset '{name}' spawns a different prototype per environment, so a ghost would not act on"
                    " the same object as its reference. Checkpoint Ghosts do not support this task yet."
                )

    @staticmethod
    def configure_env_cfg(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg) -> list[str]:
        """Remove per-environment randomization that cannot be mirrored between slices.

        Startup and interval events, curriculum terms, and observation corruption are disabled. Reset events are kept:
        every slice resets from the same random state as the reference, and the reference's reset state is copied to the
        ghosts.

        Args:
            env_cfg: Environment config to modify in place.

        Returns:
            Names of the disabled terms.
        """
        removed = []
        # A task may leave these fields None when it has no events, curriculum, or observation groups.
        events, curriculum = getattr(env_cfg, "events", None), getattr(env_cfg, "curriculum", None)
        observations = getattr(env_cfg, "observations", None)
        for noise in ("action_noise_model", "observation_noise_model"):  # direct environments corrupt per environment
            if getattr(env_cfg, noise, None) is not None:
                setattr(env_cfg, noise, None)
                removed.append(noise)
        for name, term in vars(events).items() if events is not None else ():
            if term is None:
                continue
            if term.mode in ("startup", "interval"):
                setattr(events, name, None)
                removed.append(f"events.{name}")
        for name, term in vars(curriculum).items() if curriculum is not None else ():
            if term is not None:
                setattr(curriculum, name, None)
                removed.append(f"curriculum.{name}")
        for group_name, group in vars(observations).items() if observations is not None else ():
            if group is not None and group.enable_corruption:
                group.enable_corruption = False
                removed.append(f"observations.{group_name}.enable_corruption")
        if removed:
            logger.warning("Checkpoint Ghosts disabled per-environment randomization: %s", ", ".join(removed))
        return removed

    def env_origin_offsets(self) -> np.ndarray:
        """Return per-environment offsets [m], shape ``[num_envs, 3]``, that move each ghost onto the reference."""
        origins = self._env.scene.env_origins
        offsets = torch.zeros_like(origins)
        for ghost_start in self._ghost_offsets.tolist():
            offsets[ghost_start : ghost_start + self._slice_size] = (
                origins[: self._slice_size] - origins[ghost_start : ghost_start + self._slice_size]
            )
        return offsets.cpu().numpy().astype(np.float32)

    def reference_env_ids(self) -> np.ndarray:
        """Return the reference environment of each environment, shape ``[num_envs]``; references map to themselves."""
        ids = np.arange(self._env.num_envs)
        for ghost_start in self._ghost_offsets.tolist():
            ids[ghost_start : ghost_start + self._slice_size] = np.arange(self._slice_size)
        return ids

    def close(self) -> None:
        """Restore the environment's original reset, command update, and terrain placement."""
        self._env._reset_idx = self._reset_idx_original
        if self._commands is not None:
            self._commands.compute = self._compute_commands_original
        terrain = self._terrain()
        for name, values in self._saved_terrain.items():
            getattr(terrain, name).copy_(values)

    def _terrain(self) -> Any | None:
        """Return the scene's terrain importer when it has terrain tiles, else None."""
        terrain = self._env.scene.terrain
        return terrain if terrain is not None and getattr(terrain, "terrain_origins", None) is not None else None

    def _save_terrain(self) -> dict[str, torch.Tensor]:
        """Copy the terrain placement of every environment, which :meth:`_sync_terrain` overwrites for the ghosts."""
        terrain = self._terrain()
        return {} if terrain is None else {name: getattr(terrain, name).clone() for name in _TERRAIN_FIELDS}

    def _sync_terrain(self) -> None:
        """Place every ghost environment on the terrain tile of its reference environment."""
        terrain = self._terrain()
        if terrain is None:
            return
        for name in _TERRAIN_FIELDS:
            values = getattr(terrain, name)
            for ghost_start in self._ghost_offsets.tolist():
                values[ghost_start : ghost_start + self._slice_size] = values[: self._slice_size]

    def _reset_idx(self, env_ids: Any) -> None:
        """Reset reference environments together with their ghosts, then copy the reference's spawn state."""
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self._env.num_envs, device=self._device)[env_ids]
        env_ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        parked = env_ids[env_ids >= self._slice_size * self._num_slices]
        if parked.numel():
            # worlds beyond the slices reset on their own, so their termination and episode statistics stay clean
            self._reset_idx_original(parked)
        reference = env_ids[env_ids < self._slice_size]
        if reference.numel() == 0:
            # ghost-only terminations wait for the reference to reset
            return
        ghost_slices = [reference + offset for offset in self._ghost_offsets.tolist()]
        ghosts = torch.cat(ghost_slices)
        # Every slice resets from the same random state as the reference, so reset events that draw per-environment
        # values (physics parameters, a task's own sampled state such as a target choice) give each ghost the values
        # of its reference environment.
        start = _rng_state(self._device)
        self._reset_idx_original(reference)
        reference_log = dict(self._env.extras.get("log", {}))  # the ghost resets below would overwrite it
        end = _rng_state(self._device)
        for ids in ghost_slices:
            _set_rng_state(self._device, start)
            self._reset_idx_original(ids)
        _set_rng_state(self._device, end)
        if "log" in self._env.extras:
            self._env.extras["log"] = reference_log
        scene = self._env.scene
        state = scene.get_state(is_relative=True)
        source = reference.repeat(self._num_slices - 1)
        scene.reset_to(_gather(state, source), env_ids=ghosts, is_relative=True)
        self._copy_joint_targets(ghosts, source)
        if self._commands is not None:
            self._copy_command_state(reference)

    def _copy_joint_targets(self, ghosts: torch.Tensor, source: torch.Tensor) -> None:
        """Give each ghost the reference's joint targets.

        Restoring the scene state sets a ghost's targets from its joint positions, while the reference keeps the
        targets its own reset left. Joints the actions do not drive, such as the fingers of a reaching arm, would then
        be held differently in the two, and the policy sees that in its observations.
        """
        for asset in getattr(self._env.scene, "articulations", {}).values():
            for name in ("joint_pos_target", "joint_vel_target", "joint_effort_target"):
                buffer = getattr(asset.data, name, None)
                if buffer is not None:
                    targets = getattr(buffer, "torch", buffer)
                    targets[ghosts] = targets[source]

    def _compute_commands(self, *args: Any, **kwargs: Any) -> None:
        """Update commands, then copy the reference's commands to the ghosts."""
        self._compute_commands_original(*args, **kwargs)
        self._copy_command_state(self._reference_ids)

    def _copy_command_state(self, reference: torch.Tensor) -> None:
        """Copy every per-environment tensor of each command term from the reference to its ghosts."""
        ghosts = (reference[None, :] + self._ghost_offsets[:, None]).reshape(-1)
        source = reference.repeat(self._num_slices - 1)
        manager = self._commands
        origins = self._env.scene.env_origins
        for name in manager.active_terms:
            term = manager.get_term(name)
            for key, value in vars(term).items():
                if key in _OWN_POSE_KEYS:
                    continue  # relative to each robot's own pose, so a ghost computes it from its own state
                if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == self._env.num_envs:
                    value[ghosts] = value[source]
                    if key.endswith("_w") and value.ndim == 2 and value.shape[1] in (3, 7):
                        # A world-frame position names a place in the reference's world, so move it to the ghost's.
                        value[ghosts, :3] += origins[ghosts] - origins[source]
            derives_from_own_pose = any(hasattr(term, key) for key in _OWN_POSE_KEYS) or getattr(
                getattr(term, "cfg", None), "heading_command", False
            )  # a velocity command that steers toward a heading turns each robot by its own heading error
            if derives_from_own_pose and hasattr(term, "_update_command"):
                term._update_command()  # recompute the relative targets from each robot's own pose


_OWN_POSE_KEYS = ("pos_command_b", "heading_command_b")
"""Command tensors that express the target relative to the robot, such as those of ``UniformPose2dCommand``."""


def _rng_state(device: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return the CPU and, for a CUDA device, the CUDA random state."""
    cuda = torch.device(device).type == "cuda"
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if cuda else None


def _set_rng_state(device: Any, state: tuple[torch.Tensor, torch.Tensor | None]) -> None:
    """Restore a random state returned by :func:`_rng_state`."""
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _gather(state: dict[str, Any], ids: torch.Tensor) -> dict[str, Any]:
    """Index every tensor of a nested scene-state dictionary by environment id."""
    return {key: _gather(value, ids) if isinstance(value, dict) else value[ids] for key, value in state.items()}
