# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal pieces the Isaac Sim 7 viewer host needs from a world that Isaac Lab drives.

The host's panes read and write the world through a simulation handle and show time from a clock. Here neither runs a
scheduler: :class:`HostData` reads Isaac Lab's scene stage and writes at Isaac Lab's open ordinal, :class:`HostClock`
reports Isaac Lab's simulation time, and Isaac Lab drains the host's command queues itself once per frame through a
:class:`StageView`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_SEAL_RETRIES = 300
"""Attempts to read data that Isaac Lab has not sealed yet."""

_SEAL_WAIT = 0.01
"""Seconds between those attempts."""


class OrdinalWriter(Protocol):
    """Writes into the stage at the ordinal its owner has open."""

    def write(self, paths: Sequence[str], attribute: str, values: Any) -> None:
        """Write one value per path."""

    def clone(self, source: str, targets: Sequence[str]) -> None:
        """Clone a prim subtree to new paths."""

    def remove(self, paths: Sequence[str]) -> None:
        """Remove prim subtrees."""


def _query(paths: Any) -> Any:
    from isaacsim.common.interfaces import Query

    if isinstance(paths, Query):
        return paths
    return Query(paths if isinstance(paths, str) else list(paths))


def _as_list(paths: Any) -> list[str]:
    return [paths] if isinstance(paths, str) else list(paths)


class HostData:
    """The simulation handle the host's services use: reads of the scene stage, writes at the owner's ordinal.

    Args:
        context: The host's stage context, used for sealed reads (an ``isaacsim.context.usd.UsdContext``).
        writer: Writes at the owner's open ordinal.
    """

    def __init__(self, context: Any, writer: OrdinalWriter):
        self.context = context
        self.writer = writer
        self.time_ns = 0
        """Owner simulation time [ns], set by Isaac Lab each frame."""
        self.failure: str | None = None

    @property
    def current_time(self) -> int:
        return self.time_ns

    def read(self, paths: Any, attribute: str, time: int | None = None) -> Any:
        from isaacsim.common.exceptions import StatusCode, StatusError

        try:
            values = self._read_sealed(_query(paths), attribute)
            # The stage context returns a scalar attribute as one column per prim; the host expects one value per prim.
            shape = getattr(values, "shape", None)
            if shape is not None and len(shape) == 2 and shape[1] == 1 and hasattr(values, "numpy"):
                return values.numpy().reshape(shape[0])
            return values
        except StatusError as error:
            # The stage context reports an unauthored attribute as "Attribute not found"; the host's services expect
            # the orchestration's wording for an absent value.
            if error.code == StatusCode.NOT_FOUND and "Attribute not found" in str(error):
                raise StatusError(f"No value for attribute {attribute!r}", error.code, error.details) from error
            raise

    def _read_sealed(self, query: Any, attribute: str) -> Any:
        """Read from the stage, waiting out the short span in which Isaac Lab's latest sensor poses are unsealed.

        Isaac Lab writes its camera sensors' poses at the open ordinal and seals them when it next renders, while the
        host's services read concurrently and only see sealed data. A seal follows within a frame, so a read that hits
        the span is retried. A client that connects while Isaac Lab is still starting up waits for its first seal.
        """
        from isaacsim.common.exceptions import StatusError

        for _ in range(_SEAL_RETRIES):
            try:
                return self.context.read(query, attribute)
            except StatusError as error:
                if "unsealed change" not in str(error):
                    raise
            time.sleep(_SEAL_WAIT)
        return self.context.read(query, attribute)

    def read_with_timestamps(self, paths: Any, attribute: str, time: int | None = None) -> tuple:
        """Read values with the owner's latest time for each path; the stage keeps no per-path publication times."""
        values = self.read(paths, attribute)
        return values, [self.time_ns] * len(_as_list(paths))

    def write(self, paths: Any, attribute: str, values: Any, time: int | None = None) -> None:
        self.writer.write(_as_list(paths), attribute, values)

    def fail(self, message: str) -> None:
        self.failure = self.failure or message

    # The host starts, steps and stops a scheduler through these; Isaac Lab drives this world instead.

    def step(self, duration: int) -> None:
        pass

    def suspend_participant(self, identity: str) -> None:
        pass

    def resume_participant(self, identity: str) -> None:
        pass

    def attach_participant(self, identity: str, participant: Any = None, **_: Any) -> None:
        pass

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class HostClock:
    """Display clock for the host: reports Isaac Lab's simulation time and never schedules anything."""

    identity = "isaaclab-clock"
    epoch = 0
    failure = None

    def __init__(self, data: HostData):
        self._data = data

    @property
    def sim_time_ns(self) -> int:
        return self._data.time_ns

    @property
    def next_index(self) -> int:
        return 0

    def next_owner_time(self) -> int:
        return self._data.time_ns

    def prepare_resume(self, owner_time: int) -> None:
        pass

    def confirm_step(self, index: int, epoch: int) -> None:
        pass

    def join(self, timeout_s: float = 30.0) -> bool:
        return True


class StageView:
    """The view the host's queued commands run against when Isaac Lab drains them.

    Args:
        data: The world's data handle.
    """

    epoch = 0

    def __init__(self, data: HostData):
        self._data = data

    @property
    def current_time(self) -> int:
        return self._data.time_ns

    def read(self, paths: Any, attribute: str, time: int | None = None) -> Any:
        return self._data.read(paths, attribute)

    def write(self, paths: Any, attribute: str, values: Any, time: int | None = None) -> None:
        self._data.write(paths, attribute, values)

    def clone_prim(self, source: str, targets: Sequence[str]) -> None:
        self._data.writer.clone(source, list(targets))

    def remove_prim(self, paths: Any) -> None:
        self._data.writer.remove(_as_list(paths))

    def __getattr__(self, name: str) -> Any:
        # Other stage queries (is_a, metadata, variants) read the sealed state through the stage context.
        return getattr(self._data.context, name)


class CloneAuthoring:
    """Authoring session that describes cloned prims by their source prim.

    Isaac Lab clones environments in its scene stage only, so the host's authored stage holds just the source of each
    clone. Without this, a cloned prim's property fields have no declared types. Clones are described read-only: an
    authored edit would land on the source prim.

    Args:
        session: The host's ``isaacsim.viewports.authoring.AuthoringSession``.
        copies: Source subtrees and their clone destinations.
        owners: Resolves a prim to the Isaac Lab asset instance that owns it (with a ``root`` path), or ``None``.
    """

    def __init__(self, session: Any, copies: Sequence[tuple[str, Sequence[str]]], owners: Any = None):
        self._session = session
        self._sources = {target: source for source, targets in copies for target in targets}
        self._owners = owners

    def source_of(self, path: str) -> str | None:
        """Return the authored prim a cloned path was copied from, or ``None`` if it is not a clone."""
        prefix, suffix = path, ""
        while prefix and prefix != "/":
            source = self._sources.get(prefix)
            if source is not None:
                return source + suffix
            prefix, name = prefix.rsplit("/", 1)
            suffix = f"/{name}{suffix}"
        return None

    def attributes(self, path: str) -> dict[str, dict[str, Any]]:
        """Describe a prim's declared attributes, using the clone's source prim for cloned paths."""
        # Clones are looked up first: the authored stage may keep a deactivated copy at a clone's path.
        source = self.source_of(path)
        if source is None:
            return self._session.attributes(path)
        reason = f"Cloned from {source}; edit the source prim"
        return {
            name: {**row, "writable": False, "write_reason": reason}
            for name, row in self._session.attributes(source).items()
        }

    def selection_frame(self, paths: list[str], matrices: dict[str, Any] | None = None) -> dict[str, Any]:
        """Describe a selection's pivot and roots, looking cloned prims up by their source prim.

        Args:
            paths: Selected prim paths, the active prim last.
            matrices: Optional live world matrices keyed by selected path; they place a clone's pivot where it is.

        Returns:
            The authoring session's frame, with paths and roots naming the selected prims.
        """
        instances = [self._owners(path) for path in paths] if self._owners is not None else []
        if instances and all(instance is not None for instance in instances):
            return self._asset_frame(paths, [instance.root for instance in instances], matrices)
        sources = [self.source_of(path) or path for path in paths]
        if len(set(sources)) != len(sources):
            raise ValueError("Select copies of different prims, not the same prim in several environments")
        selected = dict(zip(sources, paths))
        mapped = None if matrices is None else {source: matrices[path] for source, path in selected.items()}
        frame = dict(self._session.selection_frame(sources, mapped))
        frame["paths"] = [selected.get(path, path) for path in frame["paths"]]
        frame["roots"] = [selected.get(path, path) for path in frame["roots"]]
        return frame

    @staticmethod
    def _asset_frame(paths: list[str], roots: list[str], matrices: dict[str, Any] | None) -> dict[str, Any]:
        """Frame a selection of Isaac Lab assets: they move as whole instances, pivoting at the active prim.

        The authored scene cannot describe these selections: an asset's visual meshes are often inside instances, and
        Isaac Lab poses the asset by its root rather than by the selected prim.
        """
        import numpy as np

        roots = list(dict.fromkeys(roots))
        pivot = np.eye(4)
        if matrices is not None:
            active = np.asarray(matrices[paths[-1]], dtype=float).reshape(4, 4)
            # Keep the rotation and position of the active prim; drop its scale.
            u, _, vt = np.linalg.svd(active[:3, :3])
            pivot[:3, :3] = u @ vt
            pivot[3, :3] = active[3, :3]
        return {
            "paths": list(paths),
            "roots": roots,
            "pivot_key": "|".join(roots),
            "matrix": pivot.reshape(-1).tolist(),
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def live_inspection_type() -> type:
    """Return a property inspection that reads live world poses from the scene stage.

    Isaac Sim's inspection composes poses with native helpers that need a native simulation view, and reads velocities
    through Isaac Sim physics views. Neither exists when Isaac Lab drives the world, so this one reads the stage's world
    matrices, which Isaac Lab keeps current, through the Python view it is drained with. Velocities keep their authored
    values.
    """
    import numpy as np

    from isaacsim.application.host import PropertyInspection

    class LiveInspection(PropertyInspection):
        def _capture_selection(self, view: Any, demand: Any) -> dict[str, Any]:
            from pxr import Gf

            objects = {}
            for path in demand.paths:
                item: dict[str, Any] = {"values": {}, "pose": None, "transform": None}
                try:
                    matrix = np.asarray(view.read([path], "omni:fabric:worldMatrix"), dtype=float).reshape(4, 4)
                except Exception:  # noqa: BLE001 - prims without a transform have no pose
                    objects[path] = item
                    continue
                transform = Gf.Transform(Gf.Matrix4d(*matrix.reshape(-1).tolist()))
                rotation = transform.GetRotation()
                quat = rotation.GetQuat()
                angles = rotation.Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
                item["pose"] = {
                    "position": matrix[3, :3].tolist(),
                    "orientation": [*quat.GetImaginary(), quat.GetReal()],
                }
                item["transform"] = {
                    "matrix": matrix.reshape(-1).tolist(),
                    "position": list(transform.GetTranslation()),
                    "rotation": list(reversed(angles)),
                    "scale": list(transform.GetScale()),
                }
                objects[path] = item
            return {"state": "ready", "time_ns": str(view.current_time), "objects": objects}

    return LiveInspection


class ViewportPicker:
    """Answers the host's viewport picks with Isaac Lab's OVRTX renderer.

    The host's own picker sends requests through Isaac Sim's scheduled renderer; here the viewport's camera answers
    them with its next render.

    Args:
        renderer: Isaac Lab's OVRTX renderer of the viewer cameras (``isaaclab_ov.renderers.OVRTXRenderer``).
        cameras: Camera prim path of each viewport's render product.
        data: The world's data handle, for the answering simulation time.
        on_request: Called after a pick is queued, so the caller renders soon even if nothing else changed.
    """

    capabilities = {
        "point": True,
        "region": True,
        "multiple_hits": True,
        "exact_capture": False,
        "native_events": False,
    }

    def __init__(self, renderer: Any, cameras: dict[str, str], data: HostData, on_request: Any = None):
        import itertools

        self._renderer = renderer
        self._cameras = cameras
        self._data = data
        self._on_request = on_request
        self._ids = itertools.count(1)

    def pick(self, host: Any, product: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return the prims under a normalized rectangle of ``product``'s next frame."""
        from isaacsim.application.host.impl import picking
        from isaacsim.application.host.impl.renderer_picking import maximum_hits, validate_generation

        if body.get("capture") is not None:
            raise NotImplementedError("Picks answer the next frame; earlier frames are not retained")
        validate_generation(host, body)
        rect = picking.normalized_rect(body)
        maximum = maximum_hits(body)
        request_id = next(self._ids)
        future = self._renderer.request_pick(self._cameras[product], rect)
        if self._on_request is not None:
            self._on_request()
        paths = future.result(timeout=5.0)
        return picking.pick_payload(request_id, paths, maximum_hits=maximum, sim_time_ns=self._data.time_ns)


_OUTLINE_LIMIT = 4096
"""Most prims one selection outlines, so selecting a whole scene does not stall the renderer."""


class SelectionOutline:
    """Outlines the host's selection in Isaac Lab's OVRTX renderer.

    The renderer outlines the prims it is given, while the client selects a prim and expects its whole subtree to be
    outlined (a robot or an environment is a container of meshes). A selected prim is therefore expanded to its
    descendants, read from the shared stage.

    Args:
        renderer: Isaac Lab's OVRTX renderer of the viewer cameras (``isaaclab_ov.renderers.OVRTXRenderer``).
        on_change: Called after the selection changes, so the caller renders the outline soon.
        context: The host's stage context, to read the selected prims' descendants; ``None`` outlines only the
            selected prims.
    """

    supports_selection_outline = True

    def __init__(self, renderer: Any, on_change: Any = None, context: Any = None):
        self._renderer = renderer
        self._on_change = on_change
        self._context = context

    def set_selection_outline(self, paths: list[str]) -> None:
        self._renderer.set_selection_outline(self._with_descendants(list(paths)))
        if self._on_change is not None:
            self._on_change()

    def _with_descendants(self, paths: list[str]) -> list[str]:
        """Return ``paths`` and the prims below them, level by level, up to :data:`_OUTLINE_LIMIT`."""
        if self._context is None or not paths:
            return paths
        outlined = dict.fromkeys(paths)
        level = paths
        try:
            while level and len(outlined) < _OUTLINE_LIMIT:
                children = self._context.read(_query(level), "usd-children")
                level = [child for group in children for child in group if child not in outlined]
                outlined.update(dict.fromkeys(level))
        except Exception:  # noqa: BLE001 - an outline of the selected prims alone is better than none
            logger.debug("[IsaacSimVisualizer] The selection's children could not be read.", exc_info=True)
            return paths
        return list(outlined)[:_OUTLINE_LIMIT]


class BorrowedContext:
    """Stage context whose stage outlives the host's world: ``close()`` leaves it open.

    Args:
        context: The owner's ``isaacsim.context.usd.UsdContext``.
    """

    def __init__(self, context: Any):
        self._context = context

    def close(self) -> None:
        """Keep the stage open for its owner."""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._context, name)


def attach_managed_frames(host: Any, sources: Sequence[str]) -> Any:
    """Deliver the images of Isaac Lab's sensor sources to the host's clients.

    The host adapts a callback source's pane (an image without a URL) to the form its client displays through a
    ``ManagedFrames``, which the host service does not create itself; the application that owns the producer does, as
    the Isaac Sim viewer library does. This creates one for ``sources`` (no source is rendered by the host: Isaac Lab
    produces every frame) and gives it to the host's viewport routes, so the panes a client lists, opens and updates
    are all described the same way.

    Args:
        host: The application host (an ``isaacsim.application.host.AppHost``).
        sources: Identifiers of the viewport sources whose frames Isaac Lab publishes.

    Returns:
        The started frame delivery. Call its ``update`` on the producer thread, and ``close`` before the host stops.
    """
    from isaacsim.application.host.impl.managed_frames import ManagedFrames
    from isaacsim.application.host.impl.viewport_routes import ViewportRoutes

    frames = ManagedFrames(host, sources=list(sources), render_sources=[], video=False)
    for route in host.router.routes():
        owner = getattr(route.handler, "__self__", None)
        if isinstance(owner, ViewportRoutes):
            owner.frames = frames
    frames.start()
    return frames
