# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A base class for simulator backends whose simulation keeps its own state, on any device and in any precision.

A subclass declares its scene entities and fields with the simulator's own arrays, steps, and resets the worlds of a
mask. The base class gives the MDP ``float32`` views of the fields on the environment's device (the simulator's arrays
themselves where they already are, mirrors otherwise), passes the MDP's writes back before each step, adapts the reset
mask and keys to the simulator, advances its :class:`~isaaclab_experimental.simulators.Stream` s, and states what CUDA
graphs may hold.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs.mdp2_simulator import Capabilities, SimulatorCfg, default_capture


@dataclass
class FieldSpec:
    """A field of an entity: the simulator's array and what the MDP sees of it."""

    storage: torch.Tensor  # The simulator's array, (num_worlds, *dims), on its device, of any float dtype
    schema: mdp2.FieldSchema  # Dimensions and writability as the MDP sees them, in float32


class _SceneData:
    def __init__(self, schema: mdp2.SceneSchema, views: dict[str, dict[str, ProxyArray]], owner: BatchedSimulator):
        self.schema, self._views, self._owner = schema, views, owner

    def data(self, entity: str, field: str) -> ProxyArray:
        return self._views[entity][field]

    def entity(self, name: str) -> BatchedSimulator:
        return self._owner

    def commit(self, mask: wp.array, fields: Collection[mdp2.FieldSelector]) -> None:
        """Pass the MDP's writes to mirrored writable fields: the elements it wrote since the last pull, which are in
        the committed worlds and fields. Fields that are the simulator's arrays need nothing."""
        self._owner._push()


class BatchedSimulator:
    """Base of a simulator backend with state of its own: see the module documentation.

    Subclasses implement :meth:`declare`, :meth:`step`, and :meth:`reset_worlds`, and set the class attributes that
    describe the simulator. ``cfg.sim_device``, if the config has it, places the simulation on another device than the
    MDP, such as a CPU simulation with a GPU policy; its fields are then mirrored and nothing is captured.
    """

    sim_step_capturable: ClassVar[bool] = True  # step() may run inside a CUDA graph on the simulator's device
    sim_reset_capturable: ClassVar[bool] = True  # reset_worlds() may run inside a CUDA graph
    fuses_substeps: ClassVar[bool] = False  # step() runs every physics step of a control step in one call
    deterministic: ClassVar[bool] = True
    # How reset_worlds() takes the worlds to reset: a bool tensor on the simulator's device ("mask"), or numpy arrays
    # on the host ("host"), which needs a device-to-host copy and so cannot be captured
    reset_input: ClassVar[Literal["mask", "host"]] = "mask"

    def __init__(self, cfg: SimulatorCfg, decimation: int):
        self.cfg, self.decimation = cfg, decimation  # Physics steps per control step
        self.num_envs, self.device, self.physics_dt = cfg.num_envs, cfg.device, cfg.physics_dt
        self.sim_device = getattr(cfg, "sim_device", None) or cfg.device
        self.streams: list = []  # Streams that the base class resets and advances, see Stream
        entities = self.declare()
        self.entities = entities  # As declared: the simulator's arrays and the MDP's view of them
        schemas: dict[str, mdp2.EntitySchema] = {}
        views: dict[str, dict[str, ProxyArray]] = {}
        self._pull: list[tuple[torch.Tensor, torch.Tensor]] = []  # (view, storage): storage -> view after the work
        # Writable mirrors (view, storage, snapshot of the view at the last pull): the elements that the MDP wrote
        # since, and only those, reach the storage, so float64 state that the MDP does not write keeps its precision
        self._push_pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for entity, (names, fields) in entities.items():
            schemas[entity] = mdp2.EntitySchema(names=names, fields={name: f.schema for name, f in fields.items()})
            views[entity] = {}
            for name, spec in fields.items():
                storage = spec.storage
                expected = (self.num_envs, *(len(names[dim]) for dim in spec.schema.dims))
                if tuple(storage.shape) != expected:
                    raise ValueError(f"{entity}.{name}: storage of shape {tuple(storage.shape)}, schema {expected}.")
                if spec.schema.dtype is not wp.float32:
                    raise ValueError(f"{entity}.{name}: the MDP sees fields in float32; store any dtype instead.")
                if self._same(storage):
                    views[entity][name] = ProxyArray(wp.from_torch(storage))
                    continue
                mirror = torch.zeros(storage.shape, dtype=torch.float32, device=self.device)
                mirror.copy_(storage)
                views[entity][name] = ProxyArray(wp.from_torch(mirror))
                self._pull.append((mirror, storage))
                if spec.schema.writable:
                    self._push_pairs.append((mirror, storage, mirror.clone()))
        schema = mdp2.SceneSchema(
            num_worlds=self.num_envs,
            step_dt=self.physics_dt * decimation,
            entities=schemas,
            capturable_commit=self._on_env_device(),
        )
        self.scene_data = _SceneData(schema, views, self)

    # The simulator's part.

    def declare(self) -> dict[str, tuple[dict[str, tuple[str, ...]], dict[str, FieldSpec]]]:
        """Allocate the simulation and return its entities: names per dimension, and fields by name."""
        raise NotImplementedError

    def step(self, substeps: int) -> None:
        """Advance ``substeps`` physics steps, reading the writable fields' storage."""
        raise NotImplementedError

    def reset_worlds(self, mask: Any, keys: Any) -> None:
        """Reset the worlds of ``mask`` to the start of an episode, seeding their randomness from ``keys``."""
        raise NotImplementedError

    # The contract.

    def _same(self, storage: torch.Tensor) -> bool:
        return (
            storage.device == torch.device(self.device) and storage.dtype == torch.float32 and storage.is_contiguous()
        )

    def _on_env_device(self) -> bool:
        return torch.device(self.sim_device) == torch.device(self.device)

    @property
    def capabilities(self) -> Capabilities:
        graphs = self._on_env_device() and torch.device(self.device).type == "cuda"
        return Capabilities(
            step_capturable=graphs and self.sim_step_capturable,
            reset_capturable=graphs and self.sim_reset_capturable and self.reset_input == "mask",
            commit_capturable=graphs,
            render_capturable=True,
            deterministic=self.deterministic,
        )

    def _push(self) -> None:
        for view, storage, snapshot in self._push_pairs:
            written = view != snapshot
            storage.copy_(torch.where(written.to(storage.device), view.to(storage.device, storage.dtype), storage))
            snapshot.copy_(view)

    def _pull_all(self) -> None:
        for view, storage in self._pull:
            view.copy_(storage)
        for view, _, snapshot in self._push_pairs:
            snapshot.copy_(view)

    def observe_entities(self, names: set[str]) -> None:
        """Every field is kept current: nothing to skip."""

    def simulate(self, apply_actions: Callable[[], None]) -> None:
        """Advance a control step: :attr:`decimation` calls of :meth:`step` with one physics step each, or, with
        :attr:`fuses_substeps`, one call with all of them, each after the actions apply."""
        if self.fuses_substeps:
            self._advance(apply_actions, self.decimation)
            return
        for _ in range(self.decimation):
            self._advance(apply_actions, 1)

    def _advance(self, apply_actions: Callable[[], None], substeps: int) -> None:
        apply_actions()
        self._push()
        self.step(substeps)
        for stream in self.streams:
            stream.advance(substeps)
        self._pull_all()

    def reset(self, mask: wp.array, keys: wp.array | None) -> None:
        mask_t = wp.to_torch(mask)
        keys_t = None if keys is None else wp.to_torch(keys)
        sim_mask = mask_t.to(self.sim_device)
        sim_keys = None if keys_t is None else keys_t.to(self.sim_device)
        for stream in self.streams:
            stream.reset(sim_mask, sim_keys)
        if self.reset_input == "host":
            self.reset_worlds(mask_t.cpu().numpy(), None if keys_t is None else keys_t.cpu().numpy())
        else:
            self.reset_worlds(sim_mask, sim_keys)
        self._pull_all()

    def capture(self, fn: Callable[[], None]) -> wp.Graph:
        return default_capture(self.device, fn)

    def sync(self) -> None:
        """The MDP's writes reach the simulation before each step and at commits."""

    def end_step(self, replayed: bool) -> None:
        """No host work after a step."""

    def idle(self) -> None:
        """No views to keep responsive."""

    def render(self) -> None:
        """No cameras."""

    def close(self) -> None:
        self.streams.clear()
