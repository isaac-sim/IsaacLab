# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Captured ovphysx session reads and writes of the GPU simulation state, behind :meth:`OvPhysxView.read_into` and
:meth:`OvPhysxView.set_attribute`.

On a CUDA scene, :class:`OvPhysxCapturedSessions` serves the tensor types in :data:`READS` and :data:`WRITES`:
simulation state and controls that ovphysx keeps on the GPU. The first read of a (view, tensor type, destination) holds
an ovphysx query over the binding's prims, maps the session's rows onto the binding's layout, and captures "session
read + copy kernels" into one CUDA graph; a write captures "copy kernels + commit" the same way, from its source. Both
read the caller's buffers in place, so callers pass buffers kept across calls. Every later call replays the graph, or,
inside the caller's capture, records it into the caller's graph. Every other type,
and every read or write of a CPU scene, stays on the binding: ovphysx cannot capture its host-resident properties or
contacts, and an uncaptured session read or write costs more per call than the binding's.

The module is internal to :mod:`isaaclab_ov`: :class:`OvPhysxBackend` owns one instance per CUDA ``PhysX`` instance,
:class:`OvPhysxView` routes its reads and writes to it, and :class:`OvPhysxManager` waits for its replays before a
step and closes it before the stage detaches.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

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
"""The session attributes behind each tensor type a captured session reads or writes: the session object type, and
the attributes whose lanes, concatenated, form one binding row. The object type sets how session rows map onto binding
rows: one per prim (one per link of each articulation for links), one per joint axis, or one per node of a deformable
body.

Kept by Lab, which chooses the types served here: ovphysx's ``tensor_binding_migration.md`` maps part of them, and
``read_write/readable.md`` lists every attribute."""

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
"""Tensor types read through captured session reads. The asset tests compare each with its binding read."""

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
"""Tensor types written through captured session writes.

Every attribute here is a device column on a DirectGPU scene, so its commit can be captured. A ``wrench`` (force,
torque, world application point) applies for one step, as the binding's does. Host-resident properties (mass, inertia,
centre of mass, joint drive and limit properties) and deformable points and velocities, which ovphysx applies on the
host, stay on the binding. So do articulation root and joint state: a DirectGPU commit of them writes every
articulation of the scene back, unselected ones with their current values, and the next kinematic refresh then zeroes
their link accelerations and incoming joint forces until the next step. So do wrench writes by mask: a masked wrench
commit clears the wrench of every row it leaves out, so of two masked writes before a step only the second would apply
(ovphysx 0.8.1 ``read_write/writable.md``). So does a rigid-body write to a view that holds articulation links: the
session holds a link's pose and velocity read-only, while the binding writes a root link's as its articulation's root
state. The asset tests compare each type with its binding write."""

_RIGID_BODY_WRITES = frozenset(
    t for t, (kind, _) in SESSION_ATTRIBUTES.items() if kind == SimObjectType.RIGID_BODY and t in WRITES
)
"""Session writes of rigid bodies, which the session cannot take for a view that holds articulation links."""

WRENCH_WRITES = frozenset((TensorType.ARTICULATION_LINK_WRENCH, TensorType.RIGID_BODY_WRENCH))
"""Wrench writes: every view's graphs capture again after a centre-of-mass write (:data:`COM_WRITES`)."""

COM_WRITES = frozenset((TensorType.ARTICULATION_BODY_COM_POSE, TensorType.RIGID_BODY_COM_POSE))
"""Centre-of-mass writes (binding writes): ovphysx requires a wrench graph to capture again after one changes the centre
of mass of a body it writes, with no replay running meanwhile (ovphysx ``read_write/device.md``)."""

_DEFORMABLES = (SimObjectType.DEFORMABLE_VOLUME, SimObjectType.DEFORMABLE_SURFACE)

_ANGULAR_JOINT_TYPES = (2, 3, 4)
"""``dofJointType`` values whose axis the session reports in degrees: revolute, unwrapped revolute, spherical."""

_DEGREE_ATTRIBUTES = frozenset(("jointPosition", "jointVelocity", "jointPositionTarget", "jointVelocityTarget"))
"""Joint attributes the session holds in degrees (per second) on an angular axis; an actuation force has no angle."""


class OvPhysxCapturedSessions:
    """Captured ovphysx session reads and writes of one CUDA ``PhysX`` instance, owned by its :class:`OvPhysxBackend`.

    Each (view, tensor type, destination) holds one captured read: the queries it reads and the graph that refreshes the
    destination from them. Each (view, tensor type, source, selection) holds one captured write, whole or through the
    caller's mask buffer: the queries and open write sessions it commits and the graph that copies the source into
    them. Both replay on one stream, the caller's current Warp stream at the first replay.
    """

    _by_physx: ClassVar[dict[int, OvPhysxCapturedSessions]] = {}

    def __init__(self, physx: Any, stage: Any, device: str, usd_stage: Usd.Stage) -> None:
        self._physx = physx
        self._stage = stage
        self._device = wp.get_device(device)
        # Captures: recorded on a stream owned here, replayed on the caller's stream (:attr:`caller_stream`).
        self._capture_stream = wp.Stream(self._device)
        self._reads: dict[tuple[int, TensorType, int], _Capture] = {}  # by (id(view), tensor type, dst.ptr)
        # by (id(view), tensor type, src.ptr, the mask's (ptr, shape, strides) or None)
        self._writes: dict[tuple[int, TensorType, int, tuple | None], _Capture] = {}
        self._holds_links: dict[int, bool] = {}  # by id(view): whether its prims include articulation links
        self._stream: wp.Stream | None = None  # the one stream every replay runs on: the first replay's
        self._kinematics_query: Any = None  # the held ARTICULATION query update_kinematics refreshes over
        self._usd_stage = usd_stage  # the USD stage ovphysx loaded, for its sim meshes' frames
        OvPhysxCapturedSessions._by_physx[id(physx)] = self

    """
    Operations.
    """

    @classmethod
    def for_physx(cls, physx: Any) -> OvPhysxCapturedSessions | None:
        """Return the session reads and writes of ``physx``, or ``None`` on a CPU scene, which uses its bindings."""
        return cls._by_physx.get(id(physx))

    @property
    def caller_stream(self) -> wp.Stream:
        """The caller's current stream on the simulation device: replays run on it.

        Its ``cuda_stream`` is ``None`` for Warp's null stream, the legacy default stream ovphysx takes as ``0``.
        """
        return wp.get_stream(self._device)

    @staticmethod
    def takes_read(tensor_type: TensorType) -> bool:
        """Whether a read of ``tensor_type`` replays a captured session read: a type in :data:`READS`."""
        return tensor_type in READS

    def takes_write(
        self, view: Any, tensor_type: TensorType, binding: Any, values: Any, *, indices: Any, mask: Any = None
    ) -> bool:
        """Whether a write replays a captured session write: a type in :data:`WRITES`, whole or by mask, from a Warp
        array the graph can keep reading. A write by ``indices`` or from host data, a wrench write by mask, and a
        rigid-body write to a view that holds articulation links take the binding; the mask must be a ``bool`` array on
        the simulation device (:meth:`write_from`)."""
        # An ovphysx 0.8.1 masked wrench commit clears the wrench of the rows it leaves out, earlier writes' included.
        if mask is not None and tensor_type in WRENCH_WRITES:
            return False
        # A host upload is a temporary the graph cannot keep reading.
        if tensor_type not in WRITES or indices is not None or not isinstance(values, wp.array):
            return False
        if tensor_type not in _RIGID_BODY_WRITES:
            return True
        # The session holds a link's pose and velocity read-only.
        holds_links = self._holds_links.get(id(view))
        if holds_links is None:
            holds_links = self._view_holds_links(view, binding)
        return not holds_links

    def before_binding_write(self, tensor_type: TensorType) -> None:
        """Release every view's wrench writes before a centre-of-mass binding write; other types need nothing.

        A wrench graph must capture again once the centre of mass of a body it writes changes, which no replay may
        overlap (ovphysx ``read_write/device.md``); another view may write the same body's wrench, so the release waits
        for the replays and covers every view.
        """
        if tensor_type in COM_WRITES:
            self.release(None, WRENCH_WRITES)

    def read_into(self, view: Any, tensor_type: TensorType, binding: Any, dst: wp.array) -> None:
        """Replay the captured read of ``tensor_type``, a type in :data:`READS`, into the flat binding-layout ``dst``.

        Inside the caller's capture on its current stream, the read records its graph into the caller's graph instead,
        so each replay of that graph refreshes ``dst``. The read must have run once outside any capture, as in a warmup
        step, and the caller's graph must be captured again after :meth:`release` or :meth:`invalidate`.

        A Jacobian or mass matrix replays from the link poses as last refreshed: unlike its binding read, it does not
        refresh the kinematics, which :meth:`OvPhysxManager.update_kinematics` does, as for link-pose reads.

        Raises:
            ValueError: If the session's rows cannot be laid out over the binding's.
            RuntimeError: If the caller's capture cannot record the read.
        """
        # 1. Destinations with nothing to read, e.g. the joints of an articulation without DOFs.
        if dst.size == 0:
            return
        # 2. Capture the read on the first call for this view, type and destination, outside any capture.
        stream = self._replay_stream()
        key = (id(view), tensor_type, dst.ptr)
        captured = self._reads.get(key)
        if captured is None:
            if self._device.is_capturing:
                raise RuntimeError(
                    f"{tensor_type.name}: the read must capture, which a capture cannot record: read once outside any "
                    "capture into this buffer first."
                )
            captured = self._reads[key] = self._capture_read(tensor_type, binding, dst)
        # 3. Replay it on the replay stream, or record it into the caller's capture.
        self._launch(captured.graph, stream)

    def write_from(
        self, view: Any, tensor_type: TensorType, binding: Any, src: wp.array, mask: wp.array | None = None
    ) -> None:
        """Replay the captured write of ``tensor_type``, a type in :data:`WRITES`, from the flat binding-layout ``src``.

        ``src`` holds every binding row, as for the binding write; ``mask`` (one ``bool`` per binding instance) commits
        only the selected instances' rows. The write reads ``src`` and ``mask`` in place, so callers pass buffers kept
        across calls, as the assets do with their state and command buffers and their all-true mask, and the assets'
        callers with their reset masks. Each (view, type, source buffer, mask buffer) captures once. The write runs on
        the caller's current stream after the work queued there, and the next step waits for it. Inside the caller's
        capture it records its graph into the caller's graph, as :meth:`read_into` does, once the same write has run
        outside any capture.

        Raises:
            ValueError: If ``mask`` is not a contiguous array of one ``bool`` per binding instance on the simulation
                device, or the session's rows cannot be laid out over the binding's.
            RuntimeError: If the write must capture inside the caller's capture, or the caller's capture cannot record
                it.
        """
        # 1. Sources with nothing to write, e.g. the joints of an articulation without DOFs.
        if src.size == 0:
            return
        # 2. Capture the write on the first call for this view, type, source and mask buffer, outside any capture.
        stream = self._replay_stream()
        selection = None  # a whole write; a masked one keys on its buffer, so an empty or reshaped mask never hits it
        if mask is not None:
            selection = (mask.ptr, mask.shape, mask.strides)
        key = (id(view), tensor_type, src.ptr, selection)
        captured = self._writes.get(key)
        if captured is None:
            if self._device.is_capturing:
                raise RuntimeError(
                    f"{tensor_type.name}: the write must capture, which a capture cannot record: write once outside "
                    "any capture from this source and mask first."
                )
            captured = self._writes[key] = self._capture_write(tensor_type, binding, src, mask)
        # 3. Replay on the replay stream, or record into the caller's capture.
        self._launch(captured.graph, stream)

    def update_kinematics(self) -> None:
        """Refresh every articulation's link state from its joint state on the caller's stream, for
        :meth:`~isaaclab_ov.physics.OvPhysxManager.update_kinematics`.

        Eager, over one held ARTICULATION query: the refresh only queues device work, where a refresh without a query
        creates and releases one and waits for the refresh. It is not captured: PhysX launches the forward-kinematics
        kernel only when a host flag that state writes set is set at the call, so a captured refresh would miss state
        written outside its graph, as binding writes are.
        """
        if self._kinematics_query is None:
            self._kinematics_query = self._physx.query(SimObjectType.ARTICULATION).wait()
        self._physx.update_articulations_kinematic(query=self._kinematics_query, cuda_stream=self._caller_cuda_stream())

    def wait(self) -> None:
        """Block until our replays, and the graphs a caller replays on the same stream, have finished: ovphysx
        forbids stepping during one.

        A step takes no stream or event to order after, so the host drains the replay stream, as ovphysx's
        ``rl_step_capture`` sample does before its steps. A caller that replays a graph recording ours on another stream
        synchronizes it before stepping or a release.
        """
        wp.synchronize_stream(self._stream or self.caller_stream)

    def release(self, view: Any | None, tensor_types: frozenset[TensorType] | None = None) -> None:
        """Release the graphs, reads, writes and queries ``view`` captured (every view's when ``None``), or only those
        of ``tensor_types``."""
        self.wait()
        captures = [
            table.pop(key)
            for table in (self._reads, self._writes)
            for key in list(table)
            if (view is None or key[0] == id(view)) and (tensor_types is None or key[1] in tensor_types)
        ]
        if view is not None and tensor_types is None:
            self._holds_links.pop(id(view), None)  # the view closes; another view may take its id
        self._close(captures)

    def invalidate(self) -> None:
        """Wait for every replay, then release every capture, so each read and write captures again.

        A wait refused inside a capture keeps every capture.
        """
        self.wait()
        captures = [*self._reads.values(), *self._writes.values()]
        query, self._kinematics_query = self._kinematics_query, None  # the edit may change its articulations
        self._reads.clear()
        self._writes.clear()
        self._holds_links.clear()
        try:
            self._close(captures)
        finally:
            if query is not None:
                query.close().wait()

    def close(self) -> None:
        """Release every capture before the stage detaches; the registry drops this instance even if a release fails."""
        try:
            self.invalidate()
        finally:
            OvPhysxCapturedSessions._by_physx.pop(id(self._physx), None)

    """
    Replay.
    """

    def _replay_stream(self) -> wp.Stream:
        """The caller's current stream, which outside a capture must be the stream the replays run on.

        Checked before a read or write captures, so a call on another stream builds nothing.

        Raises:
            RuntimeError: If the stream is not capturing and is not the stream of the first replay.
        """
        stream = self.caller_stream
        if not stream.is_capturing and self._stream is not None and stream.cuda_stream != self._stream.cuda_stream:
            raise RuntimeError(
                "OvPhysX session reads and writes replay on one stream, the stream of the first replay; this call runs "
                "on another. Make them on that stream."
            )
        return stream

    def _launch(self, graph: wp.Graph, stream: wp.Stream) -> None:
        """Replay a captured read or write on ``stream``, or record it into the caller's capture there.

        Every replay runs on one stream, the first replay's (:meth:`_replay_stream`): wait() drains it before the next
        step (ovphysx cannot step during a replay).
        """
        if stream.is_capturing:
            self._insert_child_graph(graph, stream)
            return
        if self._stream is None:
            self._stream = stream
        wp.capture_launch(graph, stream=stream)

    @staticmethod
    def _insert_child_graph(graph: wp.Graph, stream: wp.Stream) -> None:
        """Record ``graph`` as a child node of the CUDA graph being captured on ``stream``.

        A capture cannot launch a graph, and :func:`warp.capture_if` takes one only as a conditional body, which
        rejects the event waits of an ovphysx read: Warp's private child-graph insertion is the only way in.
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
        return int(self.caller_stream.cuda_stream or 0)

    """
    Capture.
    """

    def _capture_read(self, tensor_type: TensorType, binding: Any, dst: wp.array) -> _Capture:
        """Map the session's rows onto ``dst``, then capture each held query's read and copy kernels in one graph."""
        captured = _Capture()
        try:
            # 1. Hold the queries and map each session row onto its binding row; the rows must cover dst.
            rows = self._hold_and_map(tensor_type, binding, captured, write=False)
            width = self._binding_width(tensor_type, captured, rows, dst.size)
            # 2. Capture every held query's read and its copy kernels into one graph.
            flat = dst.flatten()
            with self._recording(captured):
                if captured.padded:  # the binding rows the session does not hold read zero, as the binding pads them
                    flat.zero_()
                for held in captured.queries:
                    names_read = [name for name, _ in held.attributes]
                    held.read = self._physx.read(
                        held.query, names_read, cuda_stream=self._capture_stream.cuda_stream
                    ).wait()
                    columns = _result_columns(held.read.dictionary, _result_groups(held.read))
                    self._copy_columns_to(held, columns, width, flat)
            return captured
        except BaseException:
            captured.close()
            raise

    def _capture_write(self, tensor_type: TensorType, binding: Any, src: wp.array, mask: wp.array | None) -> _Capture:
        """Map the session's rows onto ``src``, then capture each held write session's fill and commit in one graph.

        The graph reads ``src`` and ``mask`` in place on each replay, turning ``mask`` into the one ``bool`` per session
        row each commit reads.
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
            # 1. Hold the queries and their write sessions, map each session row onto its binding row, and allocate the
            #    row mask each commit of a masked write reads.
            rows = self._hold_and_map(tensor_type, binding, captured, write=True)
            width = self._binding_width(tensor_type, captured, rows, src.size)
            if mask is not None:
                for held in captured.queries:
                    held.mask = wp.zeros(held.binding_rows.shape[0], dtype=wp.bool, device=self._device)
            # 2. Capture every held session's row mask, fill and commit into one graph.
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
        """Hold the queries of a read or write of ``tensor_type`` and map each session row onto its binding row.

        Returns the binding's rows.
        """
        object_type, names = SESSION_ATTRIBUTES[tensor_type]
        # The setup's warm read runs on the caller's stream, ordered with its work and the replays.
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
        """Lanes per binding row; the rows and lanes must cover the caller's buffer exactly."""
        width = sum(lanes for _, lanes in captured.queries[0].attributes)
        if rows * width != size:
            raise ValueError(f"{tensor_type.name}: {rows} rows of {width} lanes miss {size}.")
        return width

    @contextlib.contextmanager
    def _recording(self, captured: _Capture) -> Iterator[None]:
        """Record what the block launches on the capture stream into ``captured.graph``."""
        self._physx.wait_all()  # no deferred release may run inside the capture
        with (
            wp.ScopedCapture(device=self._device, stream=self._capture_stream) as capture,
            wp.ScopedStream(self._capture_stream, sync_enter=False),  # zero_() and launches run on the current stream
        ):
            yield
        captured.graph = capture.graph

    def _copy_columns_to(self, held: _HeldQuery, columns: dict[str, wp.array], width: int, dst: wp.array) -> None:
        """Copy each of the held query's columns to its binding rows in ``dst``, on the capture stream."""
        count, offset = held.binding_rows.shape[0], 0
        for name, lanes in held.attributes:
            # Points pass through their body's frame; other columns are copied lane by lane, scaled per row.
            if held.frames is not None:
                inputs = [columns[name], held.binding_rows, held.bodies, held.frames]
                dim = count
                kernel = _transform_to_binding_rows
            else:
                inputs = [columns[name], held.binding_rows, held.scales, lanes, offset, width]
                dim = (count, lanes)
                kernel = _copy_to_binding_rows
            wp.launch(kernel, dim=dim, inputs=inputs, outputs=[dst], device=self._device, stream=self._capture_stream)
            offset += lanes

    def _fill_columns_from(self, held: _HeldQuery, width: int, src: wp.array) -> None:
        """Copy each binding row of ``src`` into its session row of the held write session's columns."""
        count, offset = held.binding_rows.shape[0], 0
        for name, lanes in held.attributes:
            inputs = [src, held.binding_rows, held.scales, lanes, offset, width]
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
        """Held queries of a read or write with one binding row per prim, or per link of each articulation for links.

        A rigid-body binding's articulation links read as links, through a second query; a write covers rigid bodies
        only. Returns the binding's rows.
        """
        # 1. The binding row of each prim: its own, or each articulation's links in link order, padded to the longest.
        if object_type == SimObjectType.ARTICULATION_LINK:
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
        # 2. Read each object type the rows span and map each session row onto its binding row.
        part_types = [object_type]
        if object_type == SimObjectType.RIGID_BODY and not write:
            # A rigid-body binding may hold articulation links, which the session reads as links.
            part_types.append(SimObjectType.ARTICULATION_LINK)
        mapped = 0
        for part_type in part_types:
            opened = self._hold_query(part_type, rows, names, paths, captured, write)
            if opened is not None:  # a selection keeps only the prims of its object type
                held, session_rows, _ = opened
                self._upload_binding_rows(held, self._lookup_binding_rows(binding_row_of, session_rows))
                mapped += len(session_rows)
        # 3. Every row the session holds is mapped.
        if mapped != len(rows):
            raise ValueError(f"The session holds {mapped} of the binding's {len(rows)} rows.")
        return total

    def _map_dof_rows(self, binding: Any, names: tuple, paths: Any, captured: _Capture, write: bool = False) -> int:
        """The held query of a joint read or write: one session row per joint axis. Returns the binding rows."""
        # 1. The binding row and unit scale of each (joint, axis ordinal) the binding holds: an angular axis of an
        #    attribute in degrees reads into radians and writes from them.
        table = self._articulation_descriptors(
            binding, ("dofJointPath", "dofAxisIndex", "dofCount", "dofJointType"), paths
        )
        dofs, total = binding.shape[1], math.prod(binding.shape[:2])
        angle = (math.degrees(1.0) if write else math.radians(1.0)) if names[0] in _DEGREE_ATTRIBUTES else 1.0
        targets = {}  # (joint path, axis ordinal) -> (binding row, scale)
        for index, used in enumerate(table["dofCount"][:, 0]):
            if used > dofs:
                raise ValueError(f"{binding.prim_paths[index]} has {used} DOFs; the binding holds {dofs}.")
            for dof in range(int(used)):
                joint = paths.path_to_string(ovstage.PrimPath(int(table["dofJointPath"][index, dof])))
                angular = int(table["dofJointType"][index, dof]) in _ANGULAR_JOINT_TYPES
                key = (joint, int(table["dofAxisIndex"][index, dof]))
                targets[key] = (index * dofs + dof, angle if angular else 1.0)
        captured.padded = captured.padded or len(targets) < total
        # 2. Hold the joints; a joint's k-th session row is its axis ordinal k.
        joints = list(dict.fromkeys(joint for joint, _ in targets))
        opened = self._hold_query(SimObjectType.ARTICULATION_JOINT, joints, names, paths, captured, write)
        if opened is None:
            raise ValueError(f"The session reads none of the binding's {len(targets)} joint axes.")
        held, session_rows, _ = opened
        keys, ordinal = [], {}
        for joint in session_rows:
            keys.append((joint, ordinal.get(joint, 0)))
            ordinal[joint] = keys[-1][1] + 1
        if len(keys) != len(targets):
            raise ValueError(f"The session read has {len(keys)} joint rows; the binding holds {len(targets)}.")
        # 3. Map each row onto its binding row, angular axes from degrees to radians.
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
        """The held query of a deformable read: one session row per node, padded to the binding's widest body.

        ovphysx reports ``points`` in the sim-mesh frame and ``velocities`` in world; the points pass through each sim
        mesh's world transform on the stage ovphysx loaded (:meth:`_sim_mesh_frames`). Returns the binding's node rows.
        """
        # 1. Read the deformable prim of each binding body.
        prims = self._deformable_prims(object_type, names[0], list(binding.prim_paths))
        opened = self._hold_query(object_type, prims, names, paths, captured)
        session_rows, counts = (opened[1], opened[2]) if opened is not None else ([], [])
        nodes = binding.shape[1]
        if sorted(session_rows) != sorted(prims) or max(counts) > nodes:
            raise ValueError(
                f"The session reads {list(zip(session_rows, counts))[:3]}; the binding holds {nodes} nodes."
            )
        # 2. Node i of body b lands on binding row b * nodes + i; the nodes of shorter bodies leave padded rows.
        captured.padded = captured.padded or any(count < nodes for count in counts)
        body_of = {prim: body for body, prim in enumerate(prims)}
        bodies = np.repeat([body_of[prim] for prim in session_rows], counts)
        binding_rows = bodies * nodes + np.concatenate([np.arange(count) for count in counts])
        # 3. Points also take their body's sim-mesh frame to world.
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
        """Hold a query over ``prims``: the held query, its session rows, and rows per prim.

        A read reads it once uncaptured, which plans the query and allocates its device columns for the captured read to
        reuse (ovphysx ``read_write/device.md``, "Capturing a read in a CUDA graph"). A write opens the write session
        its graph commits and keeps it open, with its groups' columns. Each attribute's lanes come from the groups.
        Returns ``None`` when the session holds none of ``prims`` as ``object_type``.
        """
        # 1. Hold the query; the capture owns it from here.
        held = _HeldQuery(self._physx.query(object_type, prim_paths=[paths.intern_path(p) for p in prims]).wait())
        captured.queries.append(held)
        # 2. Read it once, or open its write session: the groups give each attribute's lanes and the session rows.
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
            if write:
                held.groups = groups
                held.columns = _result_columns(dictionary, groups)
            counts = [int(tensor.shape[0]) for tensor in groups[0].tensors]
            return held, _result_row_paths(dictionary, groups), counts
        finally:
            # 3. Release the warm read, and the query (and write session) when the session holds none of the prims.
            try:
                if not write:
                    opened.close().wait()
            finally:
                if held not in captured.queries:
                    if write:
                        held.write.close().wait()
                    held.query.close().wait()

    def _view_holds_links(self, view: Any, binding: Any) -> bool:
        """Whether ``binding``'s prims include articulation links, asked of ovphysx once per view."""
        if id(view) not in self._holds_links:
            with ovstage.PathDictionary(self._stage) as paths:
                prims = [paths.intern_path(prim) for prim in binding.prim_paths]
                with self._physx.query(SimObjectType.ARTICULATION_LINK, prim_paths=prims).wait() as query:
                    self._holds_links[id(view)] = query.metadata.total_prim_count > 0
        return self._holds_links[id(view)]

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
        # 1. Every prim the session reads as this deformable type.
        with self._physx.read_sync(object_type, [attribute]) as result:
            session = [
                path for group in _result_groups(result) for path in _result_row_paths(result.dictionary, [group])
            ]
        # 2. Match each binding prim to itself or to the one deformable prim below it.
        known = set(session)
        found = []
        for prim in prims:
            below = [prim] if prim in known else [path for path in session if path.startswith(prim + "/")]
            if len(below) != 1:
                raise ValueError(f"{prim} has {len(below)} {object_type.name} prims; one is required.")
            found.append(below[0])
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
            frames[row] = np.array(cache.GetLocalToWorldTransform(prim)).T  # USD matrices act on row vectors
        return frames

    """
    Release.
    """

    @staticmethod
    def _close(captures: list[_Capture]) -> None:
        """Close every capture, then raise the first failure."""
        _release_all(captured.close for captured in captures)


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


def _result_columns(dictionary: Any, groups: list[Any]) -> dict[str, wp.array]:
    """Each attribute's column as one flat ``float32`` array; an array group's per-prim tensors joined into one."""
    columns = {}
    for group in groups:
        # 1. The group's per-prim tensors must form one block; an empty prim carries no memory.
        tensors = [tensor for tensor in group.tensors if tensor.size] or group.tensors[:1]
        for before, after in zip(tensors, tensors[1:]):
            if after.ptr != before.ptr + before.size * wp.types.type_size_in_bytes(before.dtype):
                raise ValueError("The session read returns an array group whose tensors are not contiguous.")
        # 2. One flat column per attribute.
        name = dictionary.token_to_string(group.attribute)
        if name in columns:  # e.g. a jacobian or massMatrix over articulations of different structure: one group each
            raise ValueError(f"The session holds {name!r} in several groups; one layout is required.")
        size = sum(tensor.size for tensor in tensors)
        columns[name] = wp.array(ptr=tensors[0].ptr, dtype=wp.float32, shape=(size,), device=tensors[0].device)
    return columns


def _release_all(releases: Iterable[Callable[[], Any]]) -> None:
    """Run every release, keeping on after a failure, then raise the first failure."""
    failures = []
    for release in releases:
        try:
            release()
        except Exception as failure:  # keep releasing the rest
            failures.append(failure)
    if failures:
        raise failures[0]


##
# Kernels.
##


@wp.kernel
def _copy_to_binding_rows(
    src: wp.array(dtype=wp.float32),
    binding_rows: wp.array(dtype=wp.int32),
    scales: wp.array(dtype=wp.float32),
    lanes: wp.int32,
    offset: wp.int32,
    width: wp.int32,
    dst: wp.array(dtype=wp.float32),
):
    """Copy session row ``i`` to binding row ``binding_rows[i]``: ``dst[binding_rows[i], offset + k] = src[i, k]``.

    ``scales`` is empty except on joint reads: degrees to radians on angular axes, ``1`` on linear ones.
    """
    i, k = wp.tid()
    value = src[i * lanes + k]
    if scales.shape[0] > 0:
        value = value * scales[i]
    dst[binding_rows[i] * width + offset + k] = value


@wp.kernel
def _transform_to_binding_rows(
    src: wp.array(dtype=wp.float32),
    binding_rows: wp.array(dtype=wp.int32),
    bodies: wp.array(dtype=wp.int32),
    frames: wp.array(dtype=wp.mat44),
    dst: wp.array(dtype=wp.float32),
):
    """Transform one deformable node per thread from its sim-mesh frame to world, onto its binding row."""
    i = wp.tid()
    p = wp.transform_point(frames[bodies[i]], wp.vec3(src[i * 3], src[i * 3 + 1], src[i * 3 + 2]))
    d = binding_rows[i] * 3
    dst[d] = p[0]
    dst[d + 1] = p[1]
    dst[d + 2] = p[2]


@wp.kernel
def _copy_from_binding_rows(
    src: wp.array(dtype=wp.float32),
    binding_rows: wp.array(dtype=wp.int32),
    scales: wp.array(dtype=wp.float32),
    lanes: wp.int32,
    offset: wp.int32,
    width: wp.int32,
    dst: wp.array(dtype=wp.float32),
):
    """Copy binding row ``binding_rows[i]`` to session row ``i``: ``dst[i, k] = src[binding_rows[i], offset + k]``.

    ``scales`` is empty except on joint writes: radians to degrees on angular axes, ``1`` on linear ones.
    """
    i, k = wp.tid()
    value = src[binding_rows[i] * width + offset + k]
    if scales.shape[0] > 0:
        value = value * scales[i]
    dst[i * lanes + k] = value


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
    """One query a captured read holds, and the binding row each of its session rows lands on."""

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
    mask: wp.array | None = None
    """The mask a masked write's commit reads: one ``bool`` per session row, which the graph derives from the caller's
    mask on each replay; ``None`` for a whole write."""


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
        # 1. Drop the graph, then list the reads, write sessions and queries it bound, in release order.
        self.graph = None
        releases = [held.read.close for held in self.queries if held.read is not None]
        releases += [held.write.close for held in self.queries if held.write is not None]
        releases += [held.query.close for held in self.queries]
        # 2. Release each, keeping on after a failure.
        _release_all((lambda release=release: release().wait()) for release in releases)
