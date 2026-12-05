# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bind typed world-model tensors to prim attributes in a simulation-owned OVStage.

The application owns progression: write inputs, commit, call ``step``, then update consumers.
Chunks are stored as array attributes because the deployed OVStage need not retain historical values.
This adapter is optional; importing the neural backend does not import OVStage.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import ovstage
import torch

from .world_model import TensorSpec, WorldModel

if TYPE_CHECKING:
    from isaaclab_ov.stage import OvstageBackend


@dataclass(frozen=True)
class AttributeBinding:
    """One prim per environment, in environment order, and the attribute holding its tensor.

    The layout includes units, frame and command/state semantics, which must match the model declaration.
    Output attributes must have a single writer; use different attributes for commands and predicted state.
    """

    prim_paths: tuple[str, ...]
    attribute: str
    layout: TensorSpec


class OvstageModelData:
    """Run a model against declared simulation attributes, including non-camera state.

    ``step`` is synchronous and never overlaps ``reset``. ``publish`` also accepts externally computed results:
    pass the generation snapshot taken before inference to discard results for environments reset meanwhile.
    Episode generations and sample times are published alongside each output as ``:episode`` and ``:time_ns``.
    A reset invalidates selected outputs immediately via ``:valid``; other environments remain valid.
    """

    def __init__(
        self,
        scene: OvstageBackend,
        model: WorldModel,
        inputs: dict[str, AttributeBinding],
        outputs: dict[str, AttributeBinding],
        device: str,
    ):
        self.scene, self.model, self.device = scene, model, torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.spec = model.spec()
        if not outputs:
            raise ValueError("Simulation-data models require output bindings.")
        if not self.spec.input_specs and set(inputs) != set(self.spec.inputs):
            raise ValueError("Simulation bindings must cover exactly the model's inputs.")
        if not self.spec.output_specs and set(outputs) != {
            f"{view}/{output}" for view in self.spec.views for output in self.spec.outputs
        }:
            raise ValueError("Simulation bindings must cover exactly the model's outputs.")
        # Legacy models defer joint dimensions to their scene. Explicit bindings resolve those layouts;
        # typed declarations remain authoritative and are checked below, including semantic metadata.
        self.spec = replace(
            self.spec,
            input_specs=self.spec.input_specs or {name: binding.layout for name, binding in inputs.items()},
            output_specs=self.spec.output_specs or {name: binding.layout for name, binding in outputs.items()},
        )
        for bindings, specs in ((inputs, self.spec.input_specs), (outputs, self.spec.output_specs)):
            if bindings.keys() != specs.keys():
                raise ValueError("Simulation bindings must cover exactly the model's typed inputs and outputs.")
            for name, binding in bindings.items():
                if binding.layout != specs[name]:
                    raise ValueError(f"Simulation binding {name!r} differs in shape, dtype, units, frame or semantics.")
        counts = {len(binding.prim_paths) for binding in (*inputs.values(), *outputs.values())}
        if len(counts) != 1 or 0 in counts:
            raise ValueError("Each binding must name one prim per environment.")
        self.count = counts.pop()
        written = [
            (path, binding.attribute + suffix)
            for binding in outputs.values()
            for path in binding.prim_paths
            for suffix in ("", ":episode", ":time_ns", ":valid")
        ]
        if len(written) != len(set(written)):
            raise ValueError("Output bindings must not write the same prim attribute twice.")
        self.inputs, self.outputs = inputs, outputs
        self.resources = ExitStack()
        try:
            self.queries = {
                binding: self.resources.enter_context(scene.query(binding.prim_paths))
                for binding in (*inputs.values(), *outputs.values())
            }
        except Exception:
            self.resources.close()
            raise
        scene.resources.callback(self.resources.close)
        self.episode = torch.zeros(self.count, dtype=torch.int64, device=device)
        self.valid = torch.zeros(self.count, dtype=torch.bool, device=device)
        self.values = {
            name: torch.zeros((self.count, *layout.shape), dtype=getattr(torch, layout.dtype), device=device)
            for name, layout in self.spec.output_specs.items()
        }
        self.times = torch.zeros((self.count, self.spec.chunk_length), dtype=torch.int64, device=device)
        self._dirty = False

    def write_inputs(self, values: dict[str, torch.Tensor]) -> int:
        """Write and seal a complete input snapshot, returning the ordinal to pass to :meth:`step`."""
        if values.keys() != self.inputs.keys():
            raise ValueError("Input values differ from the bound contract.")
        for name, binding in self.inputs.items():
            binding.layout.check(values[name], self.count, name)
            if values[name].device != self.device:
                raise ValueError("Model inputs must reside on the simulation device.")
        for name, binding in self.inputs.items():
            self._write(binding, "", values[name])
        return self.scene.commit()

    def reset_outputs(self, env_mask: torch.Tensor, initial: dict[str, torch.Tensor], time_ns: int) -> None:
        """Stage reset observations using a device mask; :meth:`flush` publishes them before consumers run.

        Initial chunks repeat the start frame and its actual timestamp, rather than inventing history.
        This method neither reads the device nor waits for stage operations. It does not reset the model:
        the manager retains the model's existing host reset boundary for prompts and seeds.
        """
        TensorSpec((), "bool").check(env_mask, self.count, "env_mask")
        if initial.keys() != self.outputs.keys():
            raise ValueError("Reset observations differ from the bound contract.")
        for name, layout in self.spec.output_specs.items():
            layout.check(initial[name], self.count, name)
        if any(value.device != self.device for value in (*initial.values(), env_mask)):
            raise ValueError("Reset observations and mask must reside on the simulation device.")
        self.episode += env_mask
        self.valid |= env_mask
        self.times.masked_fill_(env_mask[:, None], time_ns)
        for name, value in initial.items():
            if value is not self.values[name]:
                torch.where(
                    env_mask.view(-1, *([1] * (value.ndim - 1))), value, self.values[name], out=self.values[name]
                )
        self._dirty = True

    def flush(self) -> None:
        """Publish pending reset observations at the simulation's forward boundary."""
        if self._dirty:
            self._write_outputs()
            self.scene.commit()
            self._dirty = False

    def read_inputs(self, ordinal: int) -> dict[str, torch.Tensor]:
        """Read a bounded snapshot; fail if a required prim has no value. Reads do not advance simulation time."""
        result = {}
        placement = None
        if self.device.type == "cuda":
            placement = ovstage.Placement(device_type=ovstage.DLDeviceType.kDLCUDA, device_id=self.device.index)
        for name, binding in self.inputs.items():
            value = torch.empty(
                (self.count, *binding.layout.shape), dtype=getattr(torch, binding.layout.dtype), device=self.device
            )
            read = self.scene.stage.read_attributes(
                self.queries[binding],
                [self.scene.paths.intern_token(binding.attribute)],
                ovstage.OrdinalRange.latest(ordinal),
                placement=placement,
            )
            groups, seen = [], set()
            try:
                for group in read.groups():
                    groups.append(group)
                    column = group.columns[0]
                    for row in range(group.prim_count):
                        index = group.prim_index(row)
                        tensor = torch.from_dlpack(column.dlpack(column.data_row_index(row)))
                        if tensor.numel() != value[index].numel() or tensor.dtype != value.dtype:
                            raise ValueError(f"Stage input {name!r} has the wrong shape or dtype.")
                        value[index].copy_(tensor.reshape(binding.layout.shape))
                        seen.add(index)
                if len(seen) != self.count:
                    raise ValueError(f"Stage input {name!r} is missing environments.")
            finally:
                # Group-owned placement storage cannot outlive release. This is a required OVStage boundary wait.
                if groups and placement is not None:
                    torch.cuda.current_stream(self.device).synchronize()
                for group in groups:
                    self.scene.stage.release_group(group)
                read.release().wait()
            result[name] = value
        return result

    def step(self, input_ordinal: int, sample_times_ns: torch.Tensor) -> int:
        """Read inputs, infer one chunk and commit outputs. The caller supplies physical sample times."""
        TensorSpec((self.spec.chunk_length,), "int64").check(sample_times_ns, self.count, "sample_times_ns")
        if sample_times_ns.device != self.device:
            raise ValueError("Sample times must reside on the simulation device.")
        generation = self.episode.clone()
        for name, value in self.read_inputs(input_ordinal).items():
            self.model.write(name, value)
        nested = self.model.step()
        values = {f"{entity}/{name}": value for entity, outputs in nested.items() for name, value in outputs.items()}
        return self.publish(values, generation, sample_times_ns)

    def publish(self, values: dict[str, torch.Tensor], generation: torch.Tensor, sample_times_ns: torch.Tensor) -> int:
        """Publish a complete typed result; stale environments retain their previous values and validity."""
        if values.keys() != self.spec.output_specs.keys():
            raise ValueError("Model outputs differ from the bound contract.")
        TensorSpec((self.spec.chunk_length,), "int64").check(sample_times_ns, self.count, "sample_times_ns")
        TensorSpec((), "int64").check(generation, self.count, "episode")
        for name, layout in self.spec.output_specs.items():
            layout.check(values[name], self.count, name)
        if any(value.device != self.device for value in (*values.values(), generation, sample_times_ns)):
            raise ValueError("Model results, generations and times must reside on the simulation device.")
        current = (generation == self.episode) & (~self.valid | (sample_times_ns[:, -1] > self.times[:, -1]))
        current &= (sample_times_ns[:, 1:] > sample_times_ns[:, :-1]).all(dim=1)
        for name, value in values.items():
            mask = current.view(-1, *([1] * (value.ndim - 1)))
            torch.where(mask, value, self.values[name], out=self.values[name])
        torch.where(current[:, None], sample_times_ns, self.times, out=self.times)
        self.valid |= current
        self._write_outputs()
        self._dirty = False
        return self.scene.commit()

    def reset(self, env_ids: list[int], initial: dict, prompts: list[str], seeds: list[int]) -> None:
        """Reset selected model environments between synchronous chunks and invalidate their old outputs.

        IDs are supplied at the model's existing host reset boundary; device masks are never converted to IDs here.
        Invalidating before the call also prevents failed resets from leaving old observations marked valid.
        """
        if len(set(env_ids)) != len(env_ids) or any(type(i) is not int or not 0 <= i < self.count for i in env_ids):
            raise ValueError("Reset IDs must be distinct environments of this model.")
        if len(prompts) != len(env_ids) or len(seeds) != len(env_ids):
            raise ValueError("Reset requires one prompt and seed per selected environment.")
        self.episode[env_ids] += 1
        self.valid[env_ids] = False
        self._write_outputs()
        self.scene.commit()
        self.model.reset(env_ids, initial, prompts, seeds)

    def _write_outputs(self) -> None:
        for name, binding in self.outputs.items():
            for suffix, values in (
                ("", self.values[name]),
                (":episode", self.episode[:, None]),
                (":time_ns", self.times),
                (":valid", self.valid[:, None]),
            ):
                self._write(binding, suffix, values)

    def _write(self, binding: AttributeBinding, suffix: str, values: torch.Tensor) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        rows = list(values.reshape(self.count, -1).unbind())
        self.scene.stage.write_attribute(
            self.queries[binding],
            self.scene.paths.intern_token(binding.attribute + suffix),
            self.scene.ordinal,
            rows,
            is_array=True,
            cuda_stream=stream,
        ).wait()

    def close(self) -> None:
        """Release stage queries. The caller owns the model's lifetime."""
        self.resources.close()
