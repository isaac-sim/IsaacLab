# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base class for physics managers with unified callback system."""

from __future__ import annotations

import functools
import logging
import warnings
import weakref
from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from enum import Enum
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any, ClassVar

from ..sim.utils.stage import get_current_stage

if TYPE_CHECKING:
    from ..cloner import ClonePlan, ReplicateContext
    from ..managers import ActionManager
    from ..scene import InteractiveScene
    from ..scene_data import SceneDataBackend
    from ..sim.simulation_context import SimulationContext
    from .collision_filter import CollisionFilter
    from .physics_manager_cfg import PhysicsCfg

logger = logging.getLogger(__name__)


class PhysicsEvent(Enum):
    """Physics simulation lifecycle events.

    These are general events that apply across all physics backends.
    Backend-specific events (e.g., PhysX step events, timeline events) are handled
    by the respective manager classes via their own event enums (e.g., IsaacEvents).

    Lifecycle order: MODEL_INIT -> PHYSICS_READY -> STOP
    """

    MODEL_INIT = "model_init"
    """Physics model is being constructed.
    Fired during scene building, before simulation can run. Use this to register
    physics representations (rigid bodies, joints, constraints) with the solver.
    Native handles need not be available yet; this event does not imply runtime readiness.
    """

    PHYSICS_READY = "physics_ready"
    """Physics is initialized and queryable.
    Fired after all physics data structures are created and the simulation is
    ready to step. Native handles and state buffers are available to callbacks, which
    initialize consumers in callback priority order.
    """

    STOP = "stop"
    """Simulation is stopping."""

    AFTER_STEP = "after_step"
    """A physics tick completed and its time and scene state are available on the host.

    The payload is the physics step count. Accumulating sensors sample here independently of data reads.
    These callbacks require a host boundary between physics ticks and cannot run inside an outer CUDA graph.
    """


class CallbackHandle:
    """Handle for a registered callback, allowing deregistration."""

    def __init__(self, callback_id: int, manager: PhysicsManager):
        self._id = callback_id
        self._manager = manager

    @property
    def id(self) -> int:
        return self._id

    def deregister(self) -> None:
        """Remove this callback from the manager."""
        self._manager.deregister_callback(self._id)


class OwnedCallback:
    """A callback registration that does not extend its owner's lifetime.

    The owner is held weakly, and so is a method of the owner, since holding the method would keep the owner alive.
    Any other callable is held until the owner is garbage collected, so it must not reference the owner. From then on,
    calling the callback does nothing, and the manager removes the registration in its next
    :meth:`~PhysicsManager.end_freed_owners`, or when :meth:`~PhysicsManager.deregister_owner` ends it earlier. Without
    an owner, the callback is held until it is deregistered.
    """

    __slots__ = ("owner_ref", "_callback")

    def __init__(self, callback: Callable, owner_ref: weakref.ref | None = None):
        """Hold ``callback`` for the owner ``owner_ref`` references, if any."""
        self.owner_ref = owner_ref
        owned_method = owner_ref is not None and isinstance(callback, MethodType) and callback.__self__ is owner_ref()
        self._callback = weakref.WeakMethod(callback) if owned_method else callback

    @property
    def owner(self) -> Any:
        """The owner, or None once it is freed or when the callback has none."""
        return None if self.owner_ref is None else self.owner_ref()

    @property
    def ended(self) -> bool:
        """Whether the owner has been freed."""
        return self.owner_ref is not None and self.owner_ref() is None

    @property
    def callback(self) -> Callable | None:
        """The registered callable, or None once the owner is freed."""
        if self.ended:
            return None
        return self._callback() if isinstance(self._callback, weakref.WeakMethod) else self._callback

    def __call__(self, *args) -> Any:
        callback = self.callback
        return None if callback is None else callback(*args)


def _active_manager(cls: type[PhysicsManager]) -> PhysicsManager | None:
    """Return the active simulation's manager if it is an instance of *cls*."""
    from ..sim.simulation_context import SimulationContext  # noqa: PLC0415

    manager = getattr(SimulationContext.instance(), "backend_manager", None)
    return manager if isinstance(manager, cls) else None


def _is_instance_method(cls: type, name: str) -> bool:
    """Whether *name* resolves to a plain function (not a class or static method) on *cls*."""
    for klass in type.__getattribute__(cls, "__mro__"):
        if name in klass.__dict__:
            return isinstance(klass.__dict__[name], FunctionType)
    return False


class _PhysicsManagerMeta(ABCMeta):
    """Forward deprecated class-level runtime access to the active simulation's manager.

    Runtime methods and state are per instance. Class-level calls such as ``NewtonManager.forward()`` keep
    working with a :class:`DeprecationWarning` by binding to ``SimulationContext.instance().backend_manager``.
    Instance access and explicit unbound calls with any manager (``Manager.method(manager, ...)``) are unaffected.
    """

    def __getattribute__(cls, name: str) -> Any:
        attr = super().__getattribute__(name)
        if name[0] == "_" or not isinstance(attr, FunctionType) or not _is_instance_method(cls, name):
            return attr

        @functools.wraps(attr)
        def forward(*args, **kwargs):
            if args and isinstance(args[0], PhysicsManager):
                return attr(*args, **kwargs)
            manager = _active_manager(cls)
            if manager is None:
                raise TypeError(f"{cls.__name__}.{name}() is an instance method; call it on sim.backend_manager.")
            warnings.warn(
                f"Class-level {cls.__name__}.{name}() is deprecated; call it on the simulation's manager instance"
                f" (sim.backend_manager.{name}()).",
                DeprecationWarning,
                stacklevel=2,
            )
            return attr(manager, *args, **kwargs)

        return forward

    def __getattr__(cls, name: str) -> Any:
        # Instance state read on the class, such as ``views``.
        manager = None if name[0] == "_" else _active_manager(cls)
        if manager is None or name not in vars(manager):
            raise AttributeError(f"type object {cls.__name__!r} has no attribute {name!r}")
        warnings.warn(
            f"Class-level {cls.__name__}.{name} is deprecated; read it from the simulation's manager instance"
            f" (sim.backend_manager.{name}).",
            DeprecationWarning,
            stacklevel=2,
        )
        return vars(manager)[name]


class PhysicsManager(metaclass=_PhysicsManagerMeta):
    """Abstract base class for physics simulation managers.

    Physics managers handle the lifecycle of a physics simulation backend,
    including initialization, stepping, and cleanup.

    This base class provides:
    - Unified callback management system
    - Common state variables (_sim, _cfg, _device)
    - Default accessor implementations

    Lifecycle: initialize() -> reset() -> step() (repeated) -> close()
    """

    backend_name: ClassVar[str]
    """Backend implementation key used by asset and sensor factories."""

    def __init__(self, cfg: PhysicsCfg):
        """Store the physics configuration this manager runs.

        Args:
            cfg: Physics configuration whose ``class_type`` selected this manager.
        """
        self._sim: SimulationContext | None = None
        self._cfg = cfg
        self._device: str = "cuda:0"
        self._callbacks: dict[int, tuple[Any, OwnedCallback, int, str | None, Any]] = {}
        # set when a registration's owner is freed; its registrations end at the next safe point
        self._owners_freed = False
        self._callback_id: int = 0
        self.views: dict[str, Any] = {}
        """Backend views by prim path expression, shared by the consumers of this manager."""

    @classmethod
    def _deprecated_active(cls, owner: str) -> PhysicsManager:
        """Return the active simulation's manager for a caller that omitted it, with a deprecation warning.

        Args:
            owner: Name of the API that now takes the manager, used in the warning.

        Returns:
            The active simulation's manager.

        Raises:
            RuntimeError: If no active simulation uses a manager of this class.
        """
        manager = _active_manager(cls)
        if manager is None:
            raise RuntimeError(f"{owner} requires backend_manager: no active {cls.__name__} simulation.")
        warnings.warn(
            f"Calling {owner} without backend_manager is deprecated; pass the simulation's manager"
            " (sim.backend_manager).",
            DeprecationWarning,
            stacklevel=3,
        )
        return manager
        manager = _active_manager(cls)
        if manager is None:
            raise RuntimeError(f"{owner} requires backend_manager: no active {cls.__name__} simulation.")
        warnings.warn(
            f"Calling {owner} without backend_manager is deprecated; pass the simulation's manager"
            " (sim.backend_manager).",
            DeprecationWarning,
            stacklevel=3,
        )
        return manager

    clone_context_type: ClassVar[type[ReplicateContext] | None] = None

    @classmethod
    def _prepare_stage_creation(cls) -> None:
        """Perform backend-specific setup required before the USD stage is created."""
        pass

    @classmethod
    def fix_articulation_root(cls, articulation_prim: Any, stage: Any = None) -> Any:
        """Ensure that an articulation root has one enabled world fixed joint.

        An articulation rooted at a fixed joint that attaches it to the world, a layout that UsdPhysics allows, is
        fixed by that joint. The base implementation leaves the root in place. Backends whose parser requires a
        different root topology may relocate it and return the resulting root prim.

        Args:
            articulation_prim: The articulation-root prim to fix.
            stage: The stage containing the prim. Defaults to the current stage.

        Returns:
            The articulation-root prim after backend normalization.

        Raises:
            NotImplementedError: If a new joint is needed and the root is not a rigid body.
        """
        # Keep these imports local. Hoisting the isaaclab.sim ones closes a real import cycle:
        # isaaclab.physics -> sim.schemas.schemas -> sim.utils.prims -> sim.utils.queries ->
        # sim.simulation_context -> isaaclab.physics (partially initialized). Keeping pxr local
        # also keeps USD out of the config-definition path, which env configs import through
        # managers.manager_base before the simulation app starts.
        from pxr import UsdPhysics  # noqa: PLC0415

        from ..sim.schemas.schemas import create_world_fixed_joint  # noqa: PLC0415
        from ..sim.utils import find_global_fixed_joint_prim  # noqa: PLC0415

        if stage is None:
            stage = get_current_stage()
        root_path = articulation_prim.GetPath().pathString
        joint = find_global_fixed_joint_prim(root_path, stage=stage)
        if joint is not None:
            joint.GetJointEnabledAttr().Set(True)
            return articulation_prim
        if not articulation_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise NotImplementedError(f"Cannot fix non-rigid articulation root '{root_path}'.")

        create_world_fixed_joint(articulation_prim, stage)
        return articulation_prim

    @classmethod
    def setup_deformable_body(cls, prim: Any, deformable_type: str, sim_mesh_prim: Any, vis_mesh_prim: Any) -> None:
        """Apply the backend's deformable anchor schemas to a prepared deformable body.

        Called by the deformable family writers after the backend-neutral mesh setup: the
        simulation mesh already exists (a ``UsdGeom.TetMesh`` for volume, a triangle
        ``UsdGeom.Mesh`` for surface) with collision enabled. The backend applies its sim and
        body anchor schemas and any backend-specific authoring (rest state, pose bindings,
        visual-mesh synchronization).

        The base raises: backends with deformable support override.

        Args:
            prim: The deformable-body prim to anchor.
            deformable_type: The deformable type, ``"volume"`` or ``"surface"``.
            sim_mesh_prim: The prepared simulation-mesh prim.
            vis_mesh_prim: The visual-mesh prim.

        Raises:
            NotImplementedError: If the backend does not implement deformable fragment setup.
        """
        raise NotImplementedError(
            f"Physics backend '{cls.__name__}' does not implement deformable fragment setup, so the"
            " 'volume_deformable_props' and 'surface_deformable_props' slots cannot be used with it."
        )

    @staticmethod
    def relocate_articulation_root(
        articulation_prim: Any,
        companion_schema: str,
        companion_namespace: str,
    ) -> Any:
        """Move root-bearing schemas and authored properties to the root link's parent.

        Args:
            articulation_prim: The root link whose articulation schemas must move.
            companion_schema: The backend's articulation-root schema.
            companion_namespace: The attribute namespace owned by that schema.

        Returns:
            The parent prim carrying the relocated root schemas and properties.
        """
        # Keep pxr local: this module is imported while environment configs load (via the manager
        # classes), and config loading must not pull USD/omni modules before the simulation app
        # starts.
        from pxr import Usd, UsdPhysics  # noqa: PLC0415

        new_root = articulation_prim.GetParent()
        if new_root.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise RuntimeError(
                f"Cannot relocate '{articulation_prim.GetPath()}' to existing articulation root '{new_root.GetPath()}'."
            )

        # Keep this import local for the same reason as the pxr imports above.
        from ..sim.schemas.backend_hooks import articulation_root_companion_namespace  # noqa: PLC0415

        registry = Usd.SchemaRegistry()
        root_schema = UsdPhysics.Tokens.PhysicsArticulationRootAPI
        schemas_to_move = []
        for schema_name in articulation_prim.GetPrimTypeInfo().GetAppliedAPISchemas():
            definition = registry.FindAppliedAPIPrimDefinition(schema_name)
            companion_namespace_override = articulation_root_companion_namespace(schema_name)
            if schema_name == companion_schema:
                properties = list(articulation_prim.GetAuthoredPropertiesInNamespace(companion_namespace))
            elif definition is not None and (
                schema_name == root_schema
                or root_schema in definition.GetAppliedAPISchemas()
                or companion_namespace_override is not None
            ):
                # Schema ownership is narrower than a shared namespace such as `newton`.
                properties = []
                for property_name in definition.GetPropertyNames():
                    prop = articulation_prim.GetProperty(property_name)
                    if prop and prop.IsAuthored():
                        properties.append(prop)
            elif companion_namespace_override is not None:
                properties = list(articulation_prim.GetAuthoredPropertiesInNamespace(companion_namespace_override))
            else:
                continue
            schemas_to_move.append((schema_name, properties))

        for schema_name, properties in schemas_to_move:
            if not new_root.AddAppliedSchema(schema_name):
                raise RuntimeError(f"Failed to apply '{schema_name}' to '{new_root.GetPath()}'.")
            for prop in properties:
                if not prop.FlattenTo(new_root):
                    raise RuntimeError(f"Failed to move '{prop.GetPath()}' to '{new_root.GetPath()}'.")
        for schema_name, properties in schemas_to_move:
            for prop in properties:
                articulation_prim.RemoveProperty(prop.GetName())
                # Removing a local spec cannot erase an opinion supplied by a reference.
                if prop.IsAuthored():
                    if isinstance(prop, Usd.Attribute):
                        prop.Block()
                        if prop.GetConnections():
                            prop.SetConnections([])
                    else:
                        prop.SetTargets([])
            if not articulation_prim.RemoveAppliedSchema(schema_name):
                raise RuntimeError(f"Failed to remove '{schema_name}' from '{articulation_prim.GetPath()}'.")
        if articulation_prim.HasAPI(UsdPhysics.ArticulationRootAPI) or not new_root.HasAPI(
            UsdPhysics.ArticulationRootAPI
        ):
            raise RuntimeError(
                f"Failed to relocate articulation root '{articulation_prim.GetPath()}' to '{new_root.GetPath()}'."
            )
        return new_root

    def _register_physics_consumer(self, consumer: Any) -> None:
        """Allow a backend to prepare an asset or physics sensor before public readiness.

        Consumers retain their normal readiness subscriptions. Backends that need early
        native binding acquisition can initialize them directly during runtime construction.
        The default leaves initialization to the normal callback priority order.
        """

    def register_callback(
        self,
        callback: Callable[[Any], None],
        event: PhysicsEvent,
        order: int = 0,
        name: str | None = None,
        *,
        owner: object | None = None,
    ) -> CallbackHandle:
        """Register a callback for a physics event.

        An ``owner`` holds the registration without being kept alive by it: the registration ends at the next safe
        point after the owner is freed, or through :meth:`deregister_owner`. Pass the owner's own method, or a callable
        that does not reference the owner: as with :class:`weakref.finalize`, a lambda or :func:`functools.partial`
        that captures the owner keeps it alive, and the registration never ends. Without an owner, the registration
        lasts until it is deregistered.

        Args:
            callback: The callback function. Receives event payload as argument.
            event: The event to listen for.
            order: Priority order (lower = earlier). Default 0.
            name: Optional name for debugging.
            owner: Object whose lifetime the registration follows; see :class:`OwnedCallback`.

        Returns:
            CallbackHandle that can be used to deregister the callback.

        Example:
            >>> def on_physics_ready(payload):
            ...     print("Physics is ready!")
            >>> handle = sim.backend_manager.register_callback(on_physics_ready, PhysicsEvent.PHYSICS_READY)
            >>> # Later, to remove:
            >>> handle.deregister()
        """
        self.end_freed_owners()
        # IDs stay unique for this owner even when callbacks are cleared and registered again.
        cid = self._callback_id
        self._callback_id += 1
        callback = OwnedCallback(callback, self._owner_ref(owner))
        subscription = self._subscribe_to_event(cid, callback, event, order, name)

        self._callbacks[cid] = (event, callback, order, name, subscription)
        return CallbackHandle(cid, self)

    def deregister_callback(self, callback_id: int | CallbackHandle) -> None:
        """Remove a registered callback.

        Args:
            callback_id: The ID or CallbackHandle returned by register_callback().
        """
        cid = callback_id.id if isinstance(callback_id, CallbackHandle) else callback_id
        if cid not in self._callbacks:
            return

        event, callback, order, name, subscription = self._callbacks.pop(cid)
        self._unsubscribe_from_event(cid, event, subscription)

    def deregister_owner(self, owner: object) -> None:
        """End every registration of ``owner``, as when it is removed or closed."""
        self._end_registrations(lambda owner_ref: owner_ref() is owner)

    def end_freed_owners(self) -> None:
        """End the registrations of freed owners.

        Freeing an owner only marks its registrations; they end here, at a point where none of them runs. Dispatch,
        registration and the step call it.
        """
        if self._owners_freed:
            self._owners_freed = False
            self._end_registrations(lambda owner_ref: owner_ref() is None)

    def _end_registrations(self, ends: Callable[[weakref.ref], bool]) -> None:
        """Deregister the callbacks whose owner ``ends`` selects; subclasses end their other registrations too."""
        for cid, (_, callback, *_) in list(self._callbacks.items()):
            if callback.owner_ref is not None and ends(callback.owner_ref):
                self.deregister_callback(cid)

    def _owner_ref(self, owner: object | None) -> weakref.ref | None:
        """Reference ``owner`` weakly; freeing it marks its registrations to end at the next safe point."""
        return None if owner is None else weakref.ref(owner, self._note_owner_freed)

    def _note_owner_freed(self, _owner_ref: weakref.ref) -> None:
        self._owners_freed = True

    def has_callbacks(self, event: PhysicsEvent) -> bool:
        """Whether live consumers require an event."""
        self.end_freed_owners()
        return any(ev == event for ev, *_ in self._callbacks.values())

    def dispatch_event(self, event: PhysicsEvent, payload: Any = None) -> None:
        """Dispatch an event to all registered callbacks.

        This is the default implementation using simple callback lists.
        Subclasses may override or extend with platform-specific dispatch.

        Args:
            event: The event to dispatch.
            payload: Optional data to pass to callbacks.
        """
        self.end_freed_owners()
        matching = [(cid, cb, order) for cid, (ev, cb, order, name, sub) in self._callbacks.items() if ev == event]
        matching.sort(key=lambda x: x[2])

        for _, callback, _ in matching:
            callback(payload)

    def clear_callbacks(self) -> None:
        """Remove all registered callbacks.

        IDs remain unique for this manager's lifetime. Otherwise a retained handle could deregister a new callback
        after a close and reinitialization of the same manager.
        """
        for cid in list(self._callbacks.keys()):
            self.deregister_callback(cid)
        self._callbacks.clear()

    def _subscribe_to_event(
        self,
        callback_id: int,
        callback: Callable,
        event: PhysicsEvent,
        order: int,
        name: str | None,
    ) -> Any:
        """Subscribe to a platform-specific event.

        Override in subclasses to integrate with platform event systems
        (e.g., Omniverse event bus, timeline events).

        Args:
            callback_id: Unique ID for this callback.
            callback: The callback function.
            event: The event to subscribe to.
            order: Priority order.
            name: Optional name.

        Returns:
            Platform-specific subscription object (stored for cleanup).
        """
        return None

    def _unsubscribe_from_event(
        self,
        callback_id: int,
        event: PhysicsEvent,
        subscription: Any,
    ) -> None:
        """Unsubscribe from a platform-specific event.

        Override in subclasses to clean up platform subscriptions.

        Args:
            callback_id: The callback ID being removed.
            event: The event that was subscribed to.
            subscription: The subscription object from _subscribe_to_event().
        """
        pass

    def apply_collision_filter(self, plan: ClonePlan, policy: CollisionFilter | None) -> None:
        """Realize collision policy after USD assembly and before native physics construction.

        Args:
            plan: Completed clone layout.
            policy: Compiled scene collision groups, or ``None`` to isolate worlds only.
        """
        if policy:
            raise NotImplementedError(f"{type(self).__name__} does not implement declarative collision filtering.")

    def initialize(self, sim_context: SimulationContext) -> None:
        """Attach the manager to its simulation context.

        The context's device becomes the manager's. A manager configured completely at
        construction needs nothing else; subclasses that set up native resources against the context call
        ``super().initialize()`` first.

        Args:
            sim_context: Parent simulation context.
        """
        self._sim = sim_context
        self._device = sim_context.cfg.device

    @abstractmethod
    def reset(self, soft: bool = False) -> None:
        """Reset physics simulation.

        Args:
            soft: If True, skip full reinitialization.
        """
        pass

    @abstractmethod
    def forward(self) -> None:
        """Update kinematics without stepping physics (for rendering)."""
        pass

    @abstractmethod
    def get_scene_data_backend(self) -> SceneDataBackend:
        """Return the SceneDataBackend for the SceneDataProvider."""
        pass

    def step_with_callback(self, after_step: Callable[[int], None]) -> None:
        """Step physics, calling ``after_step`` with each completed tick count before the next tick.

        Backends that fold decimation into one step must split that work when host consumers need intermediate
        states. The default backend integrates one tick per call.
        """
        after_step(self.step())

    @abstractmethod
    def step(self) -> int:
        """Step physics (no rendering) and return the physics steps integrated, zero while recording a graph."""
        pass

    def check_step(self) -> None:
        """Report asynchronous physics failures after completed work and its clock have been published.

        Called by the simulation context after stepping and graph replays. Capturable backends must skip device
        reads while recording a graph. Backends without asynchronous diagnostics need no work here.
        """

    def pre_render(self) -> None:
        """Sync deferred physics state to the rendering backend.

        Called by :meth:`~isaaclab.sim.SimulationContext.render` before cameras
        and visualizers read scene data. The default implementation is a no-op.
        Backends that defer transform writes (e.g. Newton's dirty-flag pattern)
        should override this to flush pending updates.
        """
        pass

    def after_visualizers_render(self) -> None:
        """Hook after visualizers have stepped during :meth:`~isaaclab.sim.SimulationContext.render`.

        Use for physics-backend sync (e.g. fabric) if needed. Default is a no-op.
        """
        pass

    def video_capture_backend(self) -> str | None:
        """Return the video capture backend identifier for this physics manager.

        Used by :class:`~isaaclab.envs.utils.video_recorder.VideoRecorder` to select
        how perspective video frames are captured when no visualizer is active.

        Returns:
            ``"kit"`` for backends that use Kit/Replicator (e.g. :class:`~isaaclab_isaacsim.physics.PhysxManager`),
            ``"newton"`` for backends that use a headless Newton GL viewer
            (e.g. :class:`~isaaclab_newton.physics.NewtonManager`),
            or ``None`` if the backend does not support perspective video capture.
        """
        return None

    def close(self) -> None:
        """Clean up physics resources.

        Subclasses whose STOP listeners own backend handles should call
        ``super().close()`` before backend-specific cleanup so those listeners
        can invalidate their handles while the backend is still live.

        All STOP listeners are given a chance to run. If one or more listeners
        fail, callback and shared simulation state is still cleared before an
        aggregate :class:`RuntimeError` is raised from the first failure.
        """
        callback_errors = self._dispatch_event_collect_errors(PhysicsEvent.STOP)

        try:
            self.clear_callbacks()
        finally:
            self.views.clear()
            self._sim = None

        if callback_errors:
            raise RuntimeError(
                f"{len(callback_errors)} callback(s) failed during PhysicsEvent.STOP dispatch."
            ) from callback_errors[0]

    def _dispatch_event_collect_errors(self, event: PhysicsEvent, payload: Any = None) -> list[Exception]:
        """Dispatch an event to every listener and collect direct or backend-stored failures."""
        matching = [
            (callback, order)
            for registered_event, callback, order, _name, _subscription in self._callbacks.values()
            if registered_event == event
        ]
        matching.sort(key=lambda item: item[1])
        callback_errors: list[Exception] = []
        raise_stored = getattr(self, "raise_callback_exception_if_any", None)

        def drain_stored_error() -> None:
            if callable(raise_stored):
                try:
                    raise_stored()
                except Exception as exc:
                    callback_errors.append(exc)

        for callback, _order in matching:
            try:
                callback(payload)
            except Exception as exc:
                callback_errors.append(exc)
            drain_stored_error()
        return callback_errors

    def get_physics_dt(self) -> float:
        """Get the physics timestep in seconds."""
        return self._sim.cfg.dt if self._sim else 1.0 / 60.0

    def get_device(self) -> str:
        """Get the physics simulation device."""
        return self._device

    def get_simulation_time(self) -> float:
        """Get the current simulation time [s]: the physics steps integrated times the physics time step."""
        return self._sim.get_physics_step_count() * self._sim.cfg.dt if self._sim else 0.0

    def get_physics_sim_view(self) -> Any:
        """Get the physics simulation view. Override in subclasses."""
        return None

    def play(self) -> None:
        """Start or resume physics simulation. Default is no-op."""
        pass

    def pause(self) -> None:
        """Pause physics simulation. Default is no-op."""
        pass

    def stop(self) -> None:
        """Stop physics simulation. Default is no-op."""
        pass

    def wait_for_playing(self) -> None:
        """Block until the timeline is playing. Default is no-op."""
        pass

    def set_decimation(self, decimation: int) -> None:
        """Inform the physics backend how many substeps the environment runs per policy step.

        Backends that can fold the full decimation loop into a single
        :meth:`step` call (e.g. Newton with all-graphable actuators) use this
        to size their internal loop / CUDA graph.  The default implementation
        is a no-op.

        Args:
            decimation: Number of physics steps per environment step.
        """
        pass

    def handles_decimation(self) -> bool:
        """``True`` when :meth:`step` executes the full decimation loop internally.

        When this returns ``True`` the environment should call :meth:`step`
        once per policy step instead of looping ``decimation`` times.
        """
        return False

    def after_replay(self, num_steps: int) -> int:
        """Do the host work of :meth:`step` for steps whose device work a CUDA graph replayed, and return the physics
        steps they integrated, one per call by default.

        Args:
            num_steps: Calls of :meth:`step` that the graph recorded.
        """
        return num_steps

    def supports_step_capture(self) -> bool:
        """Whether :meth:`step` can be recorded into a CUDA graph by :meth:`capture`, as part of a step of an
        environment that replays the graph. The default is ``False``: such environments step the physics eagerly."""
        return False

    def supports_write_capture(self) -> bool:
        """Whether the assets' masked writes of the simulation state and their data reads run on the device without
        host synchronization, so that a CUDA graph can record them, such as reset events. The default is ``False``."""
        return False

    def capture(self, fn: Callable[[], None]) -> Any:
        """Record ``fn`` into a Warp graph, without running it, for :func:`warp.capture_launch` to replay.

        ``fn`` may call :meth:`step` if :meth:`supports_step_capture` is ``True``. The backend chooses how to capture,
        such as on a stream of its own while a renderer shares the device; the default records on Warp's current
        stream of the device.

        Args:
            fn: Work to record. Perform lazy initialization before capture.

        Returns:
            The captured graph.
        """
        import warp as wp

        with wp.ScopedCapture(device=self._device) as capture:
            fn()
        return capture.graph

    def handle_actions(self, actions: ActionManager, scene: InteractiveScene) -> bool:
        """Run the environment's actions and asset writes inside :meth:`step`, before every physics step.

        The default implementation handles nothing.

        Args:
            actions: Environment action manager.
            scene: Scene whose assets write to the simulation.

        Returns:
            Whether :meth:`step` now applies the actions and writes the assets.
        """
        return False

    def get_backend(self) -> str:
        """Get the tensor backend being used ("numpy" or "torch")."""
        return "torch" if "cuda" in self._device else "numpy"
