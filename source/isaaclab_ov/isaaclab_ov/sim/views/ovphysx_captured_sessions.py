# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Captured ovphysx session reads and writes behind :meth:`OvPhysxView.read_into` and
:meth:`OvPhysxView.set_attribute` on a CUDA scene.

The first read of a (view, tensor type, destination) holds ovphysx queries over the binding's prims, maps the session's
rows onto the binding's layout, and captures the session read and its copy kernels into one CUDA graph; a write captures
its copy kernels and commit the same way. Later calls replay the graph. Other tensor types, and CPU scenes, use the
binding.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ovstage
import warp as wp
from ovphysx.types import SimObjectType, TensorType

from pxr import Usd, UsdGeom

_POSE = ("position", "orientation")
_VELOCITY = ("linearVelocity", "angularVelocity")
_ACCELERATION = ("linearAcceleration", "angularAcceleration")

SESSION_ATTRIBUTES: dict[TensorType, tuple[SimObjectType, tuple[str, ...]]] = {
    TensorType.ARTICULATION_ROOT_POSE: (SimObjectType.ARTICULATION, ("rootPosition", "rootOrientation")),
    TensorType.ARTICULATION_ROOT_VELOCITY: (SimObjectType.ARTICULATION, ("rootLinearVelocity", "rootAngularVelocity")),
    TensorType.ARTICULATION_JACOBIAN: (SimObjectType.ARTICULATION, ("jacobian",)),
    TensorType.ARTICULATION_MASS_MATRIX: (SimObjectType.ARTICULATION, ("massMatrix",)),
    TensorType.ARTICULATION_LINK_POSE: (SimObjectType.ARTICULATION_LINK, _POSE),
    TensorType.ARTICULATION_LINK_VELOCITY: (SimObjectType.ARTICULATION_LINK, _VELOCITY),
    TensorType.ARTICULATION_LINK_ACCELERATION: (SimObjectType.ARTICULATION_LINK, _ACCELERATION),
    TensorType.ARTICULATION_LINK_INCOMING_JOINT_FORCE: (SimObjectType.ARTICULATION_LINK, ("linkIncomingJointForce",)),
    TensorType.ARTICULATION_LINK_WRENCH: (SimObjectType.ARTICULATION_LINK, ("wrench",)),
    TensorType.ARTICULATION_DOF_POSITION: (SimObjectType.ARTICULATION_JOINT, ("jointPosition",)),
    TensorType.ARTICULATION_DOF_VELOCITY: (SimObjectType.ARTICULATION_JOINT, ("jointVelocity",)),
    TensorType.ARTICULATION_DOF_POSITION_TARGET: (SimObjectType.ARTICULATION_JOINT, ("jointPositionTarget",)),
    TensorType.ARTICULATION_DOF_VELOCITY_TARGET: (SimObjectType.ARTICULATION_JOINT, ("jointVelocityTarget",)),
    TensorType.ARTICULATION_DOF_ACTUATION_FORCE: (SimObjectType.ARTICULATION_JOINT, ("jointActuationForce",)),
    TensorType.RIGID_BODY_POSE: (SimObjectType.RIGID_BODY, _POSE),
    TensorType.RIGID_BODY_VELOCITY: (SimObjectType.RIGID_BODY, _VELOCITY),
    TensorType.RIGID_BODY_ACCELERATION: (SimObjectType.RIGID_BODY, _ACCELERATION),
    TensorType.RIGID_BODY_WRENCH: (SimObjectType.RIGID_BODY, ("wrench",)),
    TensorType.DEFORMABLE_SIM_NODAL_POSITION: (SimObjectType.DEFORMABLE_VOLUME, ("points",)),
    TensorType.DEFORMABLE_SIM_NODAL_VELOCITY: (SimObjectType.DEFORMABLE_VOLUME, ("velocities",)),
    TensorType.SURFACE_DEFORMABLE_SIM_POSITION: (SimObjectType.DEFORMABLE_SURFACE, ("points",)),
    TensorType.SURFACE_DEFORMABLE_SIM_VELOCITY: (SimObjectType.DEFORMABLE_SURFACE, ("velocities",)),
}
"""Session object type and attributes of each tensor type; the attributes' lanes, concatenated, form one binding row
(ovphysx ``read_write/readable.md``)."""

READS = frozenset(
    (
        TensorType.ARTICULATION_ROOT_POSE,
        TensorType.ARTICULATION_ROOT_VELOCITY,
        TensorType.ARTICULATION_JACOBIAN,
        TensorType.ARTICULATION_MASS_MATRIX,
        TensorType.ARTICULATION_LINK_POSE,
        TensorType.ARTICULATION_LINK_VELOCITY,
        TensorType.ARTICULATION_LINK_ACCELERATION,
        TensorType.ARTICULATION_LINK_INCOMING_JOINT_FORCE,
        TensorType.ARTICULATION_DOF_POSITION,
        TensorType.ARTICULATION_DOF_VELOCITY,
        TensorType.RIGID_BODY_POSE,
        TensorType.RIGID_BODY_VELOCITY,
        TensorType.RIGID_BODY_ACCELERATION,
        TensorType.DEFORMABLE_SIM_NODAL_POSITION,
        TensorType.DEFORMABLE_SIM_NODAL_VELOCITY,
        TensorType.SURFACE_DEFORMABLE_SIM_POSITION,
        TensorType.SURFACE_DEFORMABLE_SIM_VELOCITY,
    )
)
"""Tensor types read through captured session reads."""

WRITES = frozenset(
    (
        TensorType.ARTICULATION_DOF_POSITION_TARGET,
        TensorType.ARTICULATION_DOF_VELOCITY_TARGET,
        TensorType.ARTICULATION_DOF_ACTUATION_FORCE,
        TensorType.ARTICULATION_LINK_WRENCH,
        TensorType.RIGID_BODY_POSE,
        TensorType.RIGID_BODY_VELOCITY,
        TensorType.RIGID_BODY_WRENCH,
    )
)
"""Tensor types written through captured session writes: device columns whose commit ovphysx captures
(ovphysx ``read_write/writable.md``)."""

_RIGID_BODY_WRITES = frozenset(
    (TensorType.RIGID_BODY_POSE, TensorType.RIGID_BODY_VELOCITY, TensorType.RIGID_BODY_WRENCH)
)

WRENCH_WRITES = frozenset((TensorType.ARTICULATION_LINK_WRENCH, TensorType.RIGID_BODY_WRENCH))
"""Wrench writes, which capture again after a centre-of-mass write (:data:`COM_WRITES`)."""

COM_WRITES = frozenset((TensorType.ARTICULATION_BODY_COM_POSE, TensorType.RIGID_BODY_COM_POSE))
"""Centre-of-mass writes (binding writes), after which ovphysx requires the wrench writes to capture again
(ovphysx ``read_write/device.md``)."""

_DEFORMABLES = (SimObjectType.DEFORMABLE_VOLUME, SimObjectType.DEFORMABLE_SURFACE)

_ANGULAR_JOINT_TYPES = (2, 3, 4)
"""``dofJointType`` values whose axis the session reports in degrees: revolute, unwrapped revolute, spherical."""

_DEGREE_ATTRIBUTES = frozenset(("jointPosition", "jointVelocity", "jointPositionTarget", "jointVelocityTarget"))
"""Joint attributes the session holds in degrees (per second) on an angular axis."""


class OvPhysxCapturedSessions:
    """Captured ovphysx session reads and writes of one CUDA ``PhysX`` instance, owned by its :class:`OvPhysxBackend`
    and handed to each :class:`OvPhysxView` of that instance.

    Each (view, tensor type, buffer) read and each (view, tensor type, buffer, mask) write captures one graph on its
    first call. Every graph replays on one stream: the caller's current Warp stream at the first replay.
    """

    def __init__(self, physx: Any, stage: Any, device: str, usd_stage: Usd.Stage) -> None:
        """Create the session reads and writes of ``physx``.

        Args:
            physx: The ovphysx ``PhysX`` instance.
            stage: The ovstage stage ``physx`` simulates, which resolves prim paths.
            device: The CUDA device ``physx`` simulates on.
            usd_stage: The USD stage ``physx`` loaded, which holds the deformable sim-mesh frames.
        """
        self._physx = physx
        self._stage = stage
        self._device = wp.get_device(device)
        # Graphs capture on a stream of our own and replay on the caller's.
        self._capture_stream = wp.Stream(self._device)
        # Keyed by (id(view), tensor type, buffer ptr), and for writes the mask's (ptr, shape, strides) or None.
        self._reads: dict[tuple[int, TensorType, int], _Capture] = {}
        self._writes: dict[tuple[int, TensorType, int, tuple | None], _Capture] = {}
        self._holds_links: dict[int, bool] = {}
        self._stream: wp.Stream | None = None
        self._kinematics_query: Any = None
        self._usd_stage = usd_stage

    """
    Operations.
    """

    def takes_write(
        self, view: Any, tensor_type: TensorType, binding: Any, values: Any, *, indices: Any, mask: Any = None
    ) -> bool:
        """Check whether a write replays a captured session write instead of writing the binding.

        Args:
            view: The view that writes.
            tensor_type: The written tensor type.
            binding: The view's binding of ``tensor_type``.
            values: The source values.
            indices: The written row indices, or ``None`` for every row.
            mask: The written row mask, or ``None`` for every row.

        Returns:
            Whether the write replays a captured session write.
        """
        # A masked wrench commit clears the wrench of every row it leaves out, earlier writes' included.
        if mask is not None and tensor_type in WRENCH_WRITES:
            return False
        # Root and joint state are not in WRITES: their commit writes back every articulation of the scene, and the next
        # kinematic refresh zeroes the unselected ones' link accelerations and joint forces. A host upload is a
        # temporary the graph cannot keep reading.
        if tensor_type not in WRITES or indices is not None or not isinstance(values, wp.array):
            return False
        if tensor_type not in _RIGID_BODY_WRITES:
            return True
        # The session holds articulation links, and roots as their root link, read-only; the binding writes a root link
        # as its articulation's root.
        holds_links = self._holds_links.get(id(view))
        if holds_links is None:
            holds_links = self._view_holds_links(view, binding)
        return not holds_links

    def before_binding_write(self, tensor_type: TensorType) -> None:
        """Wait for the queued replays before a binding write.

        A centre-of-mass write also releases every view's wrench writes, which ovphysx requires to capture again.

        Args:
            tensor_type: The tensor type the binding writes.
        """
        if tensor_type in COM_WRITES:
            self.release(None, WRENCH_WRITES)
        else:
            self.wait()

    def read_into(self, view: Any, tensor_type: TensorType, binding: Any, dst: wp.array) -> None:
        """Replay the captured read of ``tensor_type`` into ``dst``.

        Inside the caller's capture, the read's graph is recorded into the caller's graph; the first read into ``dst``
        must run outside any capture. A Jacobian or mass matrix uses the link poses as last refreshed: unlike its
        binding read, it does not refresh the kinematics.

        Args:
            view: The view that reads.
            tensor_type: The read tensor type, one of :data:`READS`.
            binding: The view's binding of ``tensor_type``, whose layout ``dst`` takes.
            dst: Flat destination in the binding's layout, kept across calls.

        Raises:
            ValueError: If the session's rows cannot be laid out over the binding's.
            RuntimeError: If the first read into ``dst`` runs inside a capture, or the read runs on another stream than
                the replays.
        """
        if dst.size == 0:
            return
        self._replay(
            self._reads, (id(view), tensor_type, dst.ptr), lambda: self._capture_read(tensor_type, binding, dst)
        )

    def write_from(
        self, view: Any, tensor_type: TensorType, binding: Any, src: wp.array, mask: wp.array | None = None
    ) -> None:
        """Replay the captured write of ``tensor_type`` from ``src``.

        Each replay reads ``src`` and ``mask`` in place; the next step waits for the write. Inside the caller's capture,
        the write's graph is recorded into the caller's graph, as for :meth:`read_into`.

        Args:
            view: The view that writes.
            tensor_type: The written tensor type, one of :data:`WRITES`.
            binding: The view's binding of ``tensor_type``, whose layout ``src`` takes.
            src: Flat source in the binding's layout, kept across calls.
            mask: One ``bool`` per binding instance selecting the committed instances, kept across calls; ``None``
                commits every instance.

        Raises:
            ValueError: If ``mask`` is not a contiguous ``bool`` array of one entry per binding instance on the
                simulation device, or the session's rows cannot be laid out over the binding's.
            RuntimeError: If the first write from ``src`` and ``mask`` runs inside a capture, or the write runs on
                another stream than the replays.
        """
        if src.size == 0:
            return
        selection = None if mask is None else (mask.ptr, mask.shape, mask.strides)
        key = (id(view), tensor_type, src.ptr, selection)
        self._replay(self._writes, key, lambda: self._capture_write(tensor_type, binding, src, mask))

    def update_kinematics(self) -> None:
        """Refresh every articulation's link state from its joint state on the caller's stream, over one held query.

        Not captured: PhysX launches the refresh only when a state write has set a host flag, so a captured refresh
        would miss the binding writes made outside its graph.
        """
        if self._kinematics_query is None:
            self._kinematics_query = self._physx.query(SimObjectType.ARTICULATION).wait()
        self._physx.update_articulations_kinematic(query=self._kinematics_query, cuda_stream=self._caller_cuda_stream())

    def wait(self) -> None:
        """Block until the replays finish: ovphysx cannot step during one.

        A caller that replays a graph recording ours on another stream synchronizes that stream itself.
        """
        wp.synchronize_stream(self._stream or wp.get_stream(self._device))

    def release(self, view: Any | None, tensor_types: frozenset[TensorType] | None = None) -> None:
        """Release captures, so that they capture again on their next call.

        Args:
            view: The view whose captures are released, or ``None`` for every view's.
            tensor_types: The tensor types whose captures are released, or ``None`` for all.
        """
        self.wait()
        captures = [
            table.pop(key)
            for table in (self._reads, self._writes)
            for key in list(table)
            if (view is None or key[0] == id(view)) and (tensor_types is None or key[1] in tensor_types)
        ]
        if view is not None and tensor_types is None:
            # The view closes; a later view may take its id.
            self._holds_links.pop(id(view), None)
        _release_all(captured.close for captured in captures)

    def invalidate(self) -> None:
        """Wait for every replay, then release every capture, so each read and write captures again."""
        self.wait()
        captures = [*self._reads.values(), *self._writes.values()]
        # A stage edit may change the articulations the kinematics query holds.
        query, self._kinematics_query = self._kinematics_query, None
        self._reads.clear()
        self._writes.clear()
        self._holds_links.clear()
        try:
            _release_all(captured.close for captured in captures)
        finally:
            if query is not None:
                query.close().wait()

    """
    Replay.
    """

    def _replay(self, captures: dict[tuple, _Capture], key: tuple, capture: Callable[[], _Capture]) -> None:
        """Replay the graph of ``key`` on the caller's stream, capturing it on the first call; inside the caller's
        capture, record it into the caller's graph."""
        stream = wp.get_stream(self._device)
        if not stream.is_capturing and self._stream is not None and stream.cuda_stream != self._stream.cuda_stream:
            raise RuntimeError(
                "OvPhysX session reads and writes replay on one stream, the stream of the first replay; this call runs "
                "on another. Make them on that stream."
            )
        captured = captures.get(key)
        if captured is None:
            if self._device.is_capturing:
                raise RuntimeError(
                    f"{key[1].name}: the first call for this buffer must run outside a CUDA graph capture."
                )
            captured = captures[key] = capture()
        if stream.is_capturing:
            self._insert_child_graph(captured.graph, stream)
            return
        if self._stream is None:
            self._stream = stream
        wp.capture_launch(captured.graph, stream=stream)

    @staticmethod
    def _insert_child_graph(graph: wp.Graph, stream: wp.Stream) -> None:
        """Record ``graph`` as a child node of the graph being captured on ``stream``.

        ovphysx captures one read per query, so the caller's capture cannot record this read again; it takes our graph
        as a child node. Warp has no public API for this (NVIDIA/warp#2543): a capture cannot launch a graph, and
        :func:`warp.capture_if` rejects the event waits of an ovphysx read in its conditional body.
        """
        try:
            from warp._src.context import runtime

            insert = runtime.core.wp_cuda_graph_insert_child_graph
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                f"Warp {wp.__version__} cannot record a session read or write into the caller's graph."
            ) from error
        if not insert(stream.device.context, stream.cuda_stream, graph.graph):
            raise RuntimeError(runtime.get_error_string())

    def _caller_cuda_stream(self) -> int:
        """The caller's stream as ovphysx takes it: ``0`` for Warp's null stream (the legacy default stream)."""
        return int(wp.get_stream(self._device).cuda_stream or 0)

    """
    Capture.
    """

    def _capture_read(self, tensor_type: TensorType, binding: Any, dst: wp.array) -> _Capture:
        """Hold the queries of a read into ``dst`` and capture their session reads and copy kernels in one graph."""
        captured = _Capture()
        try:
            rows = self._hold_and_map(tensor_type, binding, captured, write=False)
            width = self._binding_width(tensor_type, captured, rows, dst.size)
            flat = dst.flatten()
            with self._recording(captured):
                if captured.padded:
                    # The binding rows no session row fills read zero, as the binding pads them.
                    flat.zero_()
                for held in captured.queries:
                    names = [name for name, _ in held.attributes]
                    held.read = self._physx.read(held.query, names, cuda_stream=self._capture_stream.cuda_stream).wait()
                    columns = _result_columns(held.read.dictionary, _result_groups(held.read))
                    # The row starts were uploaded from the warm read; the graph's read must lay its rows out alike.
                    if any(not np.array_equal(starts, held.starts[name]) for name, (_, starts) in columns.items()):
                        raise ValueError(
                            f"{tensor_type.name}: the captured read lays out its rows unlike the warm read."
                        )
                    self._copy_columns_to(held, {name: column for name, (column, _) in columns.items()}, width, flat)
            return captured
        except BaseException:
            captured.close()
            raise

    def _capture_write(self, tensor_type: TensorType, binding: Any, src: wp.array, mask: wp.array | None) -> _Capture:
        """Hold the queries and write sessions of a write from ``src`` and capture their fills and commits in one graph.

        Each replay turns ``mask`` into the one ``bool`` per session row each commit reads.
        """
        instances = binding.shape[0]
        if mask is not None and (
            mask.dtype != wp.bool or mask.shape != (instances,) or not mask.is_contiguous or mask.device != self._device
        ):
            raise ValueError(
                f"{tensor_type.name}: the mask must be a contiguous array of one bool per binding instance "
                f"({instances}) on {self._device}."
            )
        captured = _Capture()
        try:
            rows = self._hold_and_map(tensor_type, binding, captured, write=True)
            width = self._binding_width(tensor_type, captured, rows, src.size)
            if mask is not None:
                for held in captured.queries:
                    held.mask = wp.zeros(held.binding_rows.shape[0], dtype=wp.bool, device=self._device)
            flat = src.flatten()
            with self._recording(captured):
                for held in captured.queries:
                    if held.mask is not None:
                        wp.launch(
                            _select_session_rows,
                            dim=held.binding_rows.shape[0],
                            inputs=[mask, held.binding_rows, rows // instances],
                            outputs=[held.mask],
                        )
                    self._fill_columns_from(held, width, flat)
                    for group in held.groups:
                        held.write.commit(group, cuda_stream=self._capture_stream.cuda_stream, mask=held.mask).wait()
            return captured
        except BaseException:
            captured.close()
            raise

    def _hold_and_map(self, tensor_type: TensorType, binding: Any, captured: _Capture, write: bool) -> int:
        """Hold the queries of a read or write and map each session row onto its binding row; returns the binding's
        rows."""
        object_type, names = SESSION_ATTRIBUTES[tensor_type]
        with ovstage.PathDictionary(self._stage) as paths:
            if object_type == SimObjectType.ARTICULATION_JOINT:
                rows = self._map_dof_rows(binding, names, paths, captured, write=write)
            elif object_type in _DEFORMABLES:
                rows = self._map_node_rows(object_type, binding, names, paths, captured)
            else:
                rows = self._map_prim_rows(object_type, binding, names, paths, captured, write=write)
        return rows

    @staticmethod
    def _binding_width(tensor_type: TensorType, captured: _Capture, rows: int, size: int) -> int:
        """Lanes per binding row; the rows must cover the caller's buffer exactly."""
        width = sum(lanes for _, lanes in captured.queries[0].attributes)
        if rows * width != size:
            raise ValueError(
                f"{tensor_type.name}: expected {rows * width} elements ({rows} rows x {width}), got {size}."
            )
        return width

    @contextlib.contextmanager
    def _recording(self, captured: _Capture) -> Iterator[None]:
        """Record what the block launches on the capture stream into ``captured.graph``."""
        # ovphysx forbids a deferred release inside the capture.
        self._physx.wait_all()
        with (
            wp.ScopedCapture(device=self._device, stream=self._capture_stream) as capture,
            wp.ScopedStream(self._capture_stream, sync_enter=False),
        ):
            yield
        captured.graph = capture.graph

    def _copy_columns_to(self, held: _HeldQuery, columns: dict[str, wp.array], width: int, dst: wp.array) -> None:
        """Copy each column of the held query to its binding rows in ``dst``: deformable points through their body's
        frame, other columns lane by lane, scaled per row."""
        count, offset = held.binding_rows.shape[0], 0
        for name, lanes in held.attributes:
            if held.frames is not None:
                inputs = [columns[name], held.row_starts[name], held.binding_rows, held.bodies, held.frames]
                dim = count
                kernel = _transform_to_binding_rows
            else:
                inputs = [columns[name], held.row_starts[name], held.binding_rows, held.scales, offset, width]
                dim = (count, lanes)
                kernel = _copy_to_binding_rows
            wp.launch(kernel, dim=dim, inputs=inputs, outputs=[dst], device=self._device, stream=self._capture_stream)
            offset += lanes

    def _fill_columns_from(self, held: _HeldQuery, width: int, src: wp.array) -> None:
        """Copy each binding row of ``src`` into its session row of the held write session's columns."""
        count, offset = held.binding_rows.shape[0], 0
        for name, lanes in held.attributes:
            inputs = [src, held.binding_rows, held.scales, offset, width, held.row_starts[name]]
            wp.launch(
                _copy_from_binding_rows,
                dim=(count, lanes),
                inputs=inputs,
                outputs=[held.columns[name]],
                device=self._device,
                stream=self._capture_stream,
            )
            offset += lanes

    """
    Row mapping.
    """

    def _map_prim_rows(
        self,
        object_type: SimObjectType,
        binding: Any,
        names: tuple,
        paths: Any,
        captured: _Capture,
        write: bool = False,
    ) -> int:
        """Hold the queries of a read or write with one binding row per prim, or per link of each articulation for
        links; returns the binding's rows."""
        if object_type == SimObjectType.ARTICULATION_LINK:
            # Each articulation's links in link order, padded to the binding's longest articulation.
            table = self._articulation_descriptors(binding, ("linkPath", "linkCount"), paths)
            links, counts = binding.shape[1], table["linkCount"][:, 0]
            if (counts > links).any():
                raise ValueError(f"The articulations hold {counts} links; the binding holds {links}.")
            binding_row_of = {
                paths.path_to_string(ovstage.PrimPath(int(table["linkPath"][index, link]))): index * links + link
                for index, count in enumerate(counts)
                for link in range(int(count))
            }
            total = len(counts) * links
        else:
            binding_row_of = {prim: row for row, prim in enumerate(binding.prim_paths)}
            total = len(binding_row_of)
        captured.padded = captured.padded or len(binding_row_of) < total
        rows = list(binding_row_of)
        part_types = [object_type]
        if object_type == SimObjectType.RIGID_BODY and not write:
            # A rigid-body binding may hold articulation links, which the session reads as links.
            part_types.append(SimObjectType.ARTICULATION_LINK)
        held_prims = set()
        for part_type in part_types:
            remaining = [prim for prim in rows if prim not in held_prims]
            if not remaining:
                break
            opened = self._hold_query(part_type, remaining, names, paths, captured, write)
            if opened is not None:
                held, session_rows, _ = opened
                self._upload_binding_rows(held, self._lookup_binding_rows(binding_row_of, session_rows))
                held_prims.update(session_rows)
        mapped = len(held_prims)
        if mapped != len(rows) and object_type == SimObjectType.RIGID_BODY and not write:
            missing = [prim for prim in rows if prim not in held_prims]
            mapped += self._map_root_links(missing, binding_row_of, names, paths, captured)
        if mapped != len(rows):
            raise ValueError(f"The session holds {mapped} of the binding's {len(rows)} rows.")
        return total

    def _map_root_links(
        self, prims: list[str], binding_row_of: dict[str, int], names: tuple, paths: Any, captured: _Capture
    ) -> int:
        """Hold the link query of the articulation roots among ``prims``, each read as its root link as the binding
        reads it; returns the rows it maps."""
        handles = [paths.intern_path(prim) for prim in prims]
        with self._physx.read_sync(SimObjectType.ARTICULATION, ["linkPath"], prim_paths=handles) as result:
            groups = _result_groups(result)
            if not groups:
                return 0
            roots = _result_row_paths(result.dictionary, groups)
            first_links = groups[0].tensors[0].numpy().reshape(len(roots), -1)[:, 0]
            root_of = {
                paths.path_to_string(ovstage.PrimPath(int(link))): root for root, link in zip(roots, first_links)
            }
        opened = self._hold_query(SimObjectType.ARTICULATION_LINK, list(root_of), names, paths, captured)
        if opened is None:
            return 0
        held, session_rows, _ = opened
        self._upload_binding_rows(held, [binding_row_of[root_of[link]] for link in session_rows])
        return len(session_rows)

    def _map_dof_rows(self, binding: Any, names: tuple, paths: Any, captured: _Capture, write: bool = False) -> int:
        """Hold the query of a joint read or write, one session row per joint axis; returns the binding's rows."""
        table = self._articulation_descriptors(
            binding, ("dofJointPath", "dofAxisIndex", "dofCount", "dofJointType"), paths
        )
        dofs, total = binding.shape[1], math.prod(binding.shape[:2])
        # An angular axis of an attribute in degrees reads into radians and writes from them.
        angle = (math.degrees(1.0) if write else math.radians(1.0)) if names[0] in _DEGREE_ATTRIBUTES else 1.0
        targets: dict[tuple[str, int], tuple[int, float]] = {}
        for index, used in enumerate(table["dofCount"][:, 0]):
            if used > dofs:
                raise ValueError(f"{binding.prim_paths[index]} has {used} DOFs; the binding holds {dofs}.")
            for dof in range(int(used)):
                joint = paths.path_to_string(ovstage.PrimPath(int(table["dofJointPath"][index, dof])))
                angular = int(table["dofJointType"][index, dof]) in _ANGULAR_JOINT_TYPES
                key = (joint, int(table["dofAxisIndex"][index, dof]))
                targets[key] = (index * dofs + dof, angle if angular else 1.0)
        captured.padded = captured.padded or len(targets) < total
        joints = list(dict.fromkeys(joint for joint, _ in targets))
        opened = self._hold_query(SimObjectType.ARTICULATION_JOINT, joints, names, paths, captured, write)
        if opened is None:
            raise ValueError(f"The session reads none of the binding's {len(targets)} joint axes.")
        held, session_rows, _ = opened
        # A joint's k-th session row is its axis ordinal k.
        keys, ordinal = [], {}
        for joint in session_rows:
            keys.append((joint, ordinal.get(joint, 0)))
            ordinal[joint] = keys[-1][1] + 1
        if len(keys) != len(targets):
            raise ValueError(f"The session read has {len(keys)} joint rows; the binding holds {len(targets)}.")
        binding_rows = self._lookup_binding_rows({key: row for key, (row, _) in targets.items()}, keys)
        self._upload_binding_rows(held, binding_rows, scales=[targets[key][1] for key in keys])
        return total

    def _map_node_rows(
        self,
        object_type: SimObjectType,
        binding: Any,
        names: tuple,
        paths: Any,
        captured: _Capture,
    ) -> int:
        """Hold the query of a deformable read, one session row per node; returns the binding's node rows.

        ovphysx reports ``points`` in the sim-mesh frame and ``velocities`` in world; the points pass through each sim
        mesh's world transform on the stage ovphysx loaded (:meth:`_sim_mesh_frames`).
        """
        prims = self._deformable_prims(object_type, names[0], list(binding.prim_paths))
        opened = self._hold_query(object_type, prims, names, paths, captured)
        session_rows, counts = (opened[1], opened[2]) if opened is not None else ([], [])
        nodes = binding.shape[1]
        if sorted(session_rows) != sorted(prims) or max(counts) > nodes:
            raise ValueError(
                f"The session reads {list(zip(session_rows, counts))[:3]}; the binding holds {nodes} nodes."
            )
        # Node i of body b lands on binding row b * nodes + i; the nodes of shorter bodies leave padded rows.
        captured.padded = captured.padded or any(count < nodes for count in counts)
        body_of = {prim: body for body, prim in enumerate(prims)}
        bodies = np.repeat([body_of[prim] for prim in session_rows], counts)
        binding_rows = bodies * nodes + np.concatenate([np.arange(count) for count in counts])
        if names[0] == "points":
            self._upload_binding_rows(opened[0], binding_rows, bodies=bodies, frames=self._sim_mesh_frames(prims))
        else:
            self._upload_binding_rows(opened[0], binding_rows)
        return math.prod(binding.shape[:2])

    def _hold_query(
        self,
        object_type: SimObjectType,
        prims: list[str],
        names: tuple,
        paths: Any,
        captured: _Capture,
        write: bool = False,
    ) -> tuple[_HeldQuery, list[str], list[int]] | None:
        """Hold a query over ``prims`` for a capture.

        A read reads it once uncaptured, which plans the query and allocates the device columns the captured read
        reuses (ovphysx ``read_write/device.md``). A write opens the write session its graph commits and keeps it open.

        Returns:
            The held query, its session row paths, and its rows per prim; ``None`` when the session holds none of
            ``prims`` as ``object_type``.
        """
        held = _HeldQuery(self._physx.query(object_type, prim_paths=[paths.intern_path(p) for p in prims]).wait())
        captured.queries.append(held)
        if write:
            opened = held.write = self._physx.write(held.query, list(names)).wait()
        else:
            opened = self._physx.read(held.query, list(names), cuda_stream=self._caller_cuda_stream()).wait()
        dictionary = held.query.dictionary if write else opened.dictionary
        try:
            groups = _result_groups(opened)
            if not groups:
                captured.queries.remove(held)
                return None
            if any(group.tensors[0].device != self._device for group in groups):
                raise ValueError(f"{object_type.name} columns are not on {self._device}; they cannot be captured.")
            lanes = {}
            for group in groups:
                tensor = next((t for t in group.tensors if t.size), group.tensors[0])
                lanes[dictionary.token_to_string(group.attribute)] = math.prod(tensor.shape[1:])
            held.attributes = [(name, lanes[name]) for name in names]
            columns = _result_columns(dictionary, groups)
            for name, (_, starts) in columns.items():
                held.starts[name] = starts
                held.row_starts[name] = wp.array(starts, dtype=wp.int32, device=self._device)
            if write:
                held.groups = groups
                held.columns = {name: column for name, (column, _) in columns.items()}
            counts = [int(tensor.shape[0]) for tensor in groups[0].tensors]
            return held, _result_row_paths(dictionary, groups), counts
        finally:
            # The warm read closes here, and so does a query (and write session) that holds none of the prims.
            try:
                if not write:
                    opened.close().wait()
            finally:
                if held not in captured.queries:
                    if write:
                        held.write.close().wait()
                    held.query.close().wait()

    def _view_holds_links(self, view: Any, binding: Any) -> bool:
        """Ask ovphysx whether ``binding``'s prims include articulation links or roots, which the session does not hold
        as rigid bodies, and remember the answer for ``view``."""
        with ovstage.PathDictionary(self._stage) as paths:
            prims = [paths.intern_path(prim) for prim in binding.prim_paths]
            with self._physx.query(SimObjectType.RIGID_BODY, prim_paths=prims).wait() as query:
                holds_links = self._holds_links[id(view)] = query.metadata.total_prim_count < len(prims)
        return holds_links

    @staticmethod
    def _lookup_binding_rows(binding_row_of: dict[Any, int], keys: list[Any]) -> list[int]:
        """Binding row of each session row, by its key; a key no binding row holds is an error."""
        missing = [key for key in keys if key not in binding_row_of]
        if missing:
            raise ValueError(
                f"The session read has rows {missing[:3]} that no binding row holds ({len(missing)} missing)."
            )
        return [binding_row_of[key] for key in keys]

    def _upload_binding_rows(
        self, held: _HeldQuery, binding_rows: Any, scales: Any = None, bodies: Any = None, frames: Any = None
    ) -> None:
        """Upload the binding row of each of the held query's session rows to the simulation device."""
        device = self._device
        held.binding_rows = wp.array(np.asarray(binding_rows, dtype=np.int32), dtype=wp.int32, device=device)
        held.scales = wp.array(np.asarray(scales if scales is not None else [], dtype=np.float32), device=device)
        if frames is not None:
            held.bodies = wp.array(np.asarray(bodies, dtype=np.int32), dtype=wp.int32, device=device)
            held.frames = wp.array(frames, dtype=wp.mat44, device=device)

    def _articulation_descriptors(self, binding: Any, names: tuple, paths: Any) -> dict[str, np.ndarray]:
        """Each of the articulation metadata columns ``names``, one row per binding articulation, in binding order."""
        roots = list(binding.prim_paths)
        handles = [paths.intern_path(p) for p in roots]
        with self._physx.read_sync(SimObjectType.ARTICULATION, list(names), prim_paths=handles) as result:
            groups = _result_groups(result)
            row_of = {path: row for row, path in enumerate(_result_row_paths(result.dictionary, groups))}
            order = [row_of[root] for root in roots]
            # Host columns are views of the read's memory: index (copy) them before the read closes.
            return {
                result.dictionary.token_to_string(group.attribute): group.tensors[0]
                .numpy()
                .reshape(len(row_of), -1)[order]
                for group in groups
            }

    def _deformable_prims(self, object_type: SimObjectType, attribute: str, prims: list[str]) -> list[str]:
        """The deformable prim the session reads for each binding prim: the prim itself, or the one below it.

        A mesh-spawned body binds its outer prim, while the session reads the deformable mesh prim under it.
        """
        with self._physx.read_sync(object_type, [attribute]) as result:
            session = [
                path for group in _result_groups(result) for path in _result_row_paths(result.dictionary, [group])
            ]
        # Every session prim under each of its ancestors, so each binding prim finds its own in one lookup.
        below: dict[str, list[str]] = {}
        for path in session:
            ancestor = path.rpartition("/")[0]
            while ancestor:
                below.setdefault(ancestor, []).append(path)
                ancestor = ancestor.rpartition("/")[0]
        known = set(session)
        found = []
        for prim in prims:
            matches = [prim] if prim in known else below.get(prim, [])
            if len(matches) != 1:
                raise ValueError(f"{prim} has {len(matches)} {object_type.name} prims; one is required.")
            found.append(matches[0])
        return found

    def _sim_mesh_frames(self, paths: list[str]) -> np.ndarray:
        """World transform of each prim on the stage ovphysx loaded, as column-vector float32 4x4 matrices [m].

        Raises:
            ValueError: If a prim is not on the loaded stage.
        """
        cache = UsdGeom.XformCache()
        frames = np.empty((len(paths), 4, 4), dtype=np.float32)
        for row, path in enumerate(paths):
            prim = self._usd_stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"{path} is not on the stage ovphysx loaded.")
            # USD matrices act on row vectors.
            frames[row] = np.array(cache.GetLocalToWorldTransform(prim)).T
        return frames


##
# Host helpers (setup and release).
##


def _result_groups(result: Any) -> list[Any]:
    """Every group of an ovphysx read or write session that carries data; an empty selection holds none."""
    groups = list(result.groups or [])
    if not groups:
        while (group := result.fetch_next().wait()) is not None:
            groups.append(group)
    return [group for group in groups if group.tensors]


def _result_row_paths(dictionary: Any, groups: list[Any]) -> list[str]:
    """Prim path of each session row of a read or write, through its query's ``dictionary``."""
    first = groups[0]
    handles = dictionary.get_paths(first.prim_list)
    return [dictionary.path_to_string(handles[first.prim_offset + i]) for i in range(first.prim_count)]


def _result_columns(dictionary: Any, groups: list[Any]) -> dict[str, tuple[wp.array, np.ndarray]]:
    """Each attribute's column as one flat ``float32`` array, and the element each session row starts at in it.

    A fixed group has one tensor; an array group has one per prim, which ovphysx may lay out apart (e.g. two deformable
    assets' bodies interleaved by environment). The column spans them all, and each row starts in its own tensor.
    """
    columns = {}
    item = wp.types.type_size_in_bytes(wp.float32)
    for group in groups:
        name = dictionary.token_to_string(group.attribute)
        if name in columns:
            # e.g. a jacobian or massMatrix over articulations of different structure, one group each.
            raise ValueError(f"The session holds {name!r} in several groups; one layout is required.")
        # An empty prim carries no memory and no rows.
        tensors = [tensor for tensor in group.tensors if tensor.size] or group.tensors[:1]
        base = min(tensor.ptr for tensor in tensors)
        span = (max(tensor.ptr + tensor.size * item for tensor in tensors) - base) // item
        if span > np.iinfo(np.int32).max:
            raise ValueError(
                f"The session's {name!r} tensors span {span} elements; int32 row starts cannot reach them."
            )
        starts = [
            (tensor.ptr - base) // item + np.arange(tensor.shape[0]) * math.prod(tensor.shape[1:]) for tensor in tensors
        ]
        column = wp.array(ptr=base, dtype=wp.float32, shape=(span,), device=tensors[0].device)
        columns[name] = (column, np.concatenate(starts).astype(np.int32))
    return columns


def _release_all(releases: Iterable[Callable[[], Any]]) -> None:
    """Run every release, keeping on after a failure, then raise the first failure."""
    failures = []
    for release in releases:
        try:
            release()
        except Exception as failure:
            failures.append(failure)
    if failures:
        raise failures[0]


##
# Kernels.
##


@wp.kernel
def _copy_to_binding_rows(
    src: wp.array(dtype=wp.float32),
    starts: wp.array(dtype=wp.int32),
    binding_rows: wp.array(dtype=wp.int32),
    scales: wp.array(dtype=wp.float32),
    offset: wp.int32,
    width: wp.int32,
    dst: wp.array(dtype=wp.float32),
):
    """Copy session row ``i``, which starts at ``src[starts[i]]``, to binding row ``binding_rows[i]``:
    ``dst[binding_rows[i], offset + k] = src[starts[i] + k]``.

    ``scales`` is empty except on joint reads: degrees to radians on angular axes, ``1`` on linear ones.
    """
    i, k = wp.tid()
    value = src[starts[i] + k]
    if scales.shape[0] > 0:
        value = value * scales[i]
    dst[binding_rows[i] * width + offset + k] = value


@wp.kernel
def _transform_to_binding_rows(
    src: wp.array(dtype=wp.float32),
    starts: wp.array(dtype=wp.int32),
    binding_rows: wp.array(dtype=wp.int32),
    bodies: wp.array(dtype=wp.int32),
    frames: wp.array(dtype=wp.mat44),
    dst: wp.array(dtype=wp.float32),
):
    """Transform one deformable node per thread, starting at ``src[starts[i]]``, from its sim-mesh frame to world, onto
    its binding row."""
    i = wp.tid()
    s = starts[i]
    p = wp.transform_point(frames[bodies[i]], wp.vec3(src[s], src[s + 1], src[s + 2]))
    d = binding_rows[i] * 3
    dst[d] = p[0]
    dst[d + 1] = p[1]
    dst[d + 2] = p[2]


@wp.kernel
def _copy_from_binding_rows(
    src: wp.array(dtype=wp.float32),
    binding_rows: wp.array(dtype=wp.int32),
    scales: wp.array(dtype=wp.float32),
    offset: wp.int32,
    width: wp.int32,
    starts: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.float32),
):
    """Copy binding row ``binding_rows[i]`` to session row ``i``, which starts at ``dst[starts[i]]``:
    ``dst[starts[i] + k] = src[binding_rows[i], offset + k]``.

    ``scales`` is empty except on joint writes: radians to degrees on angular axes, ``1`` on linear ones.
    """
    i, k = wp.tid()
    value = src[binding_rows[i] * width + offset + k]
    if scales.shape[0] > 0:
        value = value * scales[i]
    dst[starts[i] + k] = value


@wp.kernel
def _select_session_rows(
    instances: wp.array(dtype=wp.bool),
    binding_rows: wp.array(dtype=wp.int32),
    rows_per_instance: wp.int32,
    mask: wp.array(dtype=wp.bool),
):
    """Select session row ``i`` when its binding row's instance is selected: the row mask of a masked commit."""
    i = wp.tid()
    mask[i] = instances[binding_rows[i] // rows_per_instance]


##
# Held state of the captured reads and writes.
##


@dataclass(eq=False)
class _HeldQuery:
    """One query a capture holds, and the binding row each of its session rows lands on."""

    query: Any
    attributes: list[tuple[str, int]] = field(default_factory=list)
    """Session attribute and lanes of each column, in binding lane order."""
    binding_rows: wp.array | None = None
    """Binding row of each session row."""
    scales: wp.array | None = None
    """Factor per session row (degrees to radians on an angular joint axis); empty when none applies."""
    bodies: wp.array | None = None
    """Body of each session row, indexing ``frames``."""
    frames: wp.array | None = None
    """World transform (column-vector 4x4) of each body, for sim-mesh-local deformable points; ``None`` otherwise."""
    read: Any = None
    """The read the graph replays; ovphysx binds it to the graph, so both stay open together."""
    write: Any = None
    """The write session the graph commits; ovphysx binds it to the graph, so both stay open together."""
    groups: list[Any] = field(default_factory=list)
    """The write session's groups, one per attribute, which the graph fills and commits."""
    columns: dict[str, wp.array] = field(default_factory=dict)
    """Each write group's column as one flat array, by attribute."""
    starts: dict[str, np.ndarray] = field(default_factory=dict)
    """The element each session row starts at in its attribute's column, by attribute, as the held query lays it out."""
    row_starts: dict[str, wp.array] = field(default_factory=dict)
    """``starts`` on the simulation device, which the copy kernels index."""
    mask: wp.array | None = None
    """One ``bool`` per session row, which a masked write's graph derives from the caller's mask; ``None`` for a whole
    write."""


@dataclass
class _Capture:
    """The graph that refreshes one destination, or commits one source, and the queries it replays."""

    queries: list[_HeldQuery] = field(default_factory=list)
    graph: Any = None
    padded: bool = False
    """Whether the binding holds rows no session row fills (shorter articulations); a read zeroes them first."""

    def close(self) -> None:
        """Release the graph, then every read and write session, then every query, as ovphysx requires; raise the first
        failure."""
        self.graph = None
        releases = [held.read.close for held in self.queries if held.read is not None]
        releases += [held.write.close for held in self.queries if held.write is not None]
        releases += [held.query.close for held in self.queries]
        _release_all((lambda release=release: release().wait()) for release in releases)
