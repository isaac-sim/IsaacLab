# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Analytic simulator backend: unit point masses driven by effort targets, a reference backend for tests."""

from __future__ import annotations

from collections.abc import Callable, Collection

import warp as wp

from isaaclab.utils import configclass
from isaaclab.utils.warp import ProxyArray

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs.mdp2_simulator import Capabilities, SimulatorCfg, default_capture


@wp.kernel
def _euler(
    dt: float,
    effort: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=float),
    vel: wp.array2d(dtype=float),
    acc: wp.array2d(dtype=float),
    tip: wp.array2d(dtype=float),
):
    world, joint = wp.tid()
    acc[world, joint] = effort[world, joint]
    vel[world, joint] = vel[world, joint] + dt * effort[world, joint]
    pos[world, joint] = pos[world, joint] + dt * vel[world, joint]
    tip[world, joint] = pos[world, joint]


@wp.kernel
def _zero_masked(mask: wp.array(dtype=wp.bool), values: wp.array2d(dtype=float)):
    world, joint = wp.tid()
    if mask[world]:
        values[world, joint] = 0.0


class _SceneData:
    """Scene data whose fields are the simulation state itself: commits have nothing to pass on."""

    def __init__(self, schema: mdp2.SceneSchema, arrays: dict[str, dict[str, ProxyArray]], owner: AnalyticBackend):
        self.schema, self._arrays, self._owner = schema, arrays, owner

    def data(self, entity: str, field: str) -> ProxyArray:
        return self._arrays[entity][field]

    def entity(self, name: str) -> AnalyticBackend:
        return self._owner

    def commit(self, mask: wp.array, fields: Collection[mdp2.FieldSelector]) -> None:
        """Nothing to commit: the fields are the simulation state."""


class AnalyticBackend:
    """Entities whose joints are unit point masses: each physics step, ``v += dt * effort`` then ``x += dt * v``.

    Fields per entity, of shape ``(num_envs, joints)``: ``joint_pos``, ``joint_vel`` and ``joint_effort_target``
    (writable), ``joint_acc`` (read-only), and ``tip`` (read-only, derived from ``joint_pos``). A reset zeroes every
    field of the reset worlds.
    """

    def __init__(self, cfg: AnalyticSimulatorCfg, decimation: int):
        self.num_envs, self.device, self.physics_dt = cfg.num_envs, cfg.device, cfg.physics_dt
        self.decimation = decimation
        fields = dict.fromkeys(
            ("joint_pos", "joint_vel", "joint_effort_target"), mdp2.FieldSchema(("joints",), writable=True)
        )
        fields["joint_acc"] = mdp2.FieldSchema(("joints",))
        fields["tip"] = mdp2.FieldSchema(("joints",), derived_from=("joint_pos",))
        schema = mdp2.SceneSchema(
            num_worlds=cfg.num_envs,
            step_dt=cfg.physics_dt * decimation,
            entities={
                entity: mdp2.EntitySchema(names={"joints": tuple(cfg.joint_names)}, fields=fields)
                for entity in cfg.entities
            },
        )
        shape = (cfg.num_envs, len(cfg.joint_names))
        self._arrays = {
            entity: {name: ProxyArray(wp.zeros(shape, dtype=wp.float32, device=cfg.device)) for name in fields}
            for entity in cfg.entities
        }
        self.scene_data = _SceneData(schema, self._arrays, self)
        self.capabilities = Capabilities()

    def observe_entities(self, names: set[str]) -> None:
        """Every entity steps: the backend has no work to skip."""

    def simulate(self, apply_actions: Callable[[], None]) -> None:
        for _ in range(self.decimation):
            apply_actions()
            for arrays in self._arrays.values():
                wp.launch(
                    _euler,
                    dim=arrays["joint_pos"].shape,
                    device=self.device,
                    inputs=[
                        self.physics_dt,
                        arrays["joint_effort_target"].warp,
                        arrays["joint_pos"].warp,
                        arrays["joint_vel"].warp,
                        arrays["joint_acc"].warp,
                        arrays["tip"].warp,
                    ],
                )

    def reset(self, mask: wp.array, keys: wp.array | None) -> None:
        for arrays in self._arrays.values():
            for values in arrays.values():
                wp.launch(_zero_masked, dim=values.shape, device=self.device, inputs=[mask, values.warp])

    def capture(self, fn: Callable[[], None]) -> wp.Graph:
        return default_capture(self.device, fn)

    def sync(self) -> None:
        """Nothing to pass on: the MDP writes the simulation state directly."""

    def end_step(self, replayed: bool) -> None:
        """No host work after a step."""

    def idle(self) -> None:
        """No views to keep responsive."""

    def render(self) -> None:
        """No cameras."""

    def close(self) -> None:
        self._arrays.clear()


@configclass
class AnalyticSimulatorCfg(SimulatorCfg):
    """Configuration of :class:`AnalyticBackend`."""

    class_type: type = AnalyticBackend
    joint_names: tuple[str, ...] = ("x",)
    entities: tuple[str, ...] = ("robot",)
