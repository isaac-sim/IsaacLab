# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
import warp as wp

from ..physics import PhysicsEvent
from ..sim.simulation_context import SimulationContext
from ..utils.warp import ProxyArray
from .asset import Asset

if TYPE_CHECKING:
    from .asset_base_cfg import AssetBaseCfg


_SELECTOR_CACHE_CAPACITY = 128


class _AssetSelectorCache:
    """Per-asset LRU cache for device-local finder selectors."""

    def __init__(self, capacity: int = _SELECTOR_CACHE_CAPACITY):
        self._capacity = capacity
        self._entries: OrderedDict[tuple[str, tuple[int, ...]], ProxyArray] = OrderedDict()

    def get(self, domain: str, indices: Sequence[int], device: str) -> ProxyArray:
        """Return the cached Warp ``int32`` selector for an ordered index sequence."""
        key = (domain, tuple(int(index) for index in indices))
        selector = self._entries.pop(key, None)
        if selector is None:
            selector = ProxyArray(wp.array(key[1], dtype=wp.int32, device=device))
        self._entries[key] = selector
        if len(self._entries) > self._capacity:
            self._entries.popitem(last=False)
        return selector

    def clear(self) -> None:
        """Release all cached selectors."""
        self._entries.clear()


class _EnvironmentIndex:
    """Read-only mapping shared by assets with the same ordered set of environments."""

    def __init__(self, ids: Sequence[int], all_ids: torch.Tensor):
        self.members = frozenset(ids)
        if len(self.members) != len(ids) or any(i < 0 or i >= len(all_ids) for i in ids):
            raise ValueError("A partial view must have at most one instance per environment.")
        self.env_ids = torch.tensor(ids, device=all_ids.device, dtype=torch.long)
        self.instance_ids = torch.full_like(all_ids, -1)
        self.instance_ids[self.env_ids] = all_ids[: len(ids)]
        self.mask = self.instance_ids >= 0


class AssetBase(Asset, ABC):
    """The base interface class for assets.

    An asset corresponds to any physics-enabled object that can be spawned in the simulation. These include
    rigid objects, articulated objects, deformable objects etc. The core functionality of an asset is to
    provide a set of buffers that can be used to interact with the simulator. The buffers are updated
    by the asset class and can be written into the simulator using the their respective ``write`` methods.
    This allows a convenient way to perform post-processing operations on the buffers before writing them
    into the simulator and obtaining the corresponding simulation results.

    The class extends :class:`Asset` with physics handles and runtime data buffers. Construction first authors
    the asset and then registers callbacks that initialize its runtime view.

    Unlike backend-specific interfaces (e.g. Isaac Sim PhysX) where one usually needs to call
    initialize explicitly, the asset class automatically initializes and invalidates physics
    handles when the simulation is ready or stopped. This is done by registering callbacks
    for physics initialization (by default :attr:`PhysicsEvent.PHYSICS_READY`)
    and :attr:`PhysicsEvent.STOP`.

    Additionally, the class registers a callback for debug visualization of the asset if a debug visualization
    is implemented in the asset class. This can be enabled by setting the :attr:`AssetBaseCfg.debug_vis` attribute
    to True. The debug visualization is implemented through the :meth:`_set_debug_vis_impl` and
    :meth:`_debug_vis_callback` methods.
    """

    _check_shapes: bool = __debug__
    """Class-level default for shape validation. Overridden per-instance in ``__init__``."""

    is_graphable: ClassVar[bool] = False
    """Whether :meth:`write_data_to_sim` can be recorded into a CUDA graph."""

    _env_index: _EnvironmentIndex | None = None
    _all_env_ids: torch.Tensor | None = None

    def __init__(self, cfg: AssetBaseCfg, sim: SimulationContext):
        """Initialize the asset base.

        Args:
            cfg: The configuration class for the asset.
            sim: The simulation the asset belongs to.
        """
        super().__init__(cfg, sim)
        # Resolve shape-check flag once: True means checks are active.
        # cfg.disable_shape_checks: None -> follow __debug__
        # True -> force disable checks; False -> force enable checks.
        if self.cfg.disable_shape_checks is None:
            self._check_shapes = __debug__
        else:
            self._check_shapes = not self.cfg.disable_shape_checks
        self._is_initialized = False
        self._is_visualizing = False
        self._register_callbacks()

        self.set_debug_vis(self.cfg.debug_vis)

    """
    Properties
    """

    @property
    def is_initialized(self) -> bool:
        """Whether the asset is initialized.

        Returns True if the asset is initialized, False otherwise.
        """
        return self._is_initialized

    @property
    @abstractmethod
    def num_instances(self) -> int:
        """Number of instances of the asset.

        This is equal to the number of asset instances per environment multiplied by the number of environments.
        """
        raise NotImplementedError

    @property
    def env_ids(self) -> torch.Tensor:
        """Global environment ID of each instance in physics view order. Treat the tensor as read-only."""
        if self._env_index is not None:
            return self._env_index.env_ids
        if self._all_env_ids is None:
            self._all_env_ids = torch.arange(self.num_instances, device=self.device)
        return self._all_env_ids

    @property
    def env_mask(self) -> torch.Tensor:
        """Boolean mask of the environments containing this asset."""
        if self._env_index is None:
            return torch.ones(self.num_instances, dtype=torch.bool, device=self.device)
        return self._env_index.mask

    @property
    def device(self) -> str:
        """Memory device for computation."""
        return self._device

    @property
    @abstractmethod
    def data(self) -> Any:
        """Data related to the asset."""
        raise NotImplementedError

    @property
    def has_debug_vis_implementation(self) -> bool:
        """Whether the asset has a debug visualization implemented."""
        # check if function raises NotImplementedError
        source_code = inspect.getsource(self._set_debug_vis_impl)
        return "NotImplementedError" not in source_code

    """
    Operations.
    """

    def instance_ids_for(self, other: AssetBase) -> slice | torch.Tensor:
        """Index this asset in another asset's environment order. Every requested instance must exist."""
        index = self._env_index
        if index is other._env_index:
            return slice(None)
        if index is None:
            return other.env_ids
        required = other._env_index.members if other._env_index is not None else range(other.num_instances)
        if not index.members.issuperset(required):
            raise ValueError("The selected assets do not share all required environments.")
        return index.instance_ids[other.env_ids]

    def select_envs(self, env_ids: Sequence[int] | slice | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return matching local instance IDs and global environment IDs in request order."""
        if self._env_index is None:
            ids = self.env_ids[env_ids, ...]
            return ids, ids
        instances = self._env_index.instance_ids[env_ids, ...]
        instances = instances[instances >= 0]
        return instances, self.env_ids[instances]

    def scatter_to_envs(self, values: torch.Tensor) -> torch.Tensor:
        """Return per-instance values in scene order, with zeros for absent instances."""
        if self._env_index is None:
            return values
        result = values.new_zeros((len(self._env_index.mask), *values.shape[1:]))
        return result.index_copy_(0, self.env_ids, values)

    def set_debug_vis(self, debug_vis: bool) -> bool:
        """Sets whether to visualize the asset data.

        Args:
            debug_vis: Whether to visualize the asset data.

        Returns:
            Whether the debug visualization was successfully set. False if the asset
            does not support debug visualization.
        """
        # check if debug visualization is supported
        if not self.has_debug_vis_implementation:
            return False
        # toggle debug visualization objects
        self._set_debug_vis_impl(debug_vis)
        self._is_visualizing = debug_vis
        # toggle the debug visualization callback
        if debug_vis:
            self._sim.vis_marker_registry.add_debug_vis_callback(self)
        else:
            self._clear_debug_vis_callback()
        return True

    def _resolve_finder_indices(
        self,
        indices: Sequence[int],
        *,
        proxy_indices: Sequence[int] | None = None,
        domain: str,
        as_proxy: bool = False,
        legacy_type: Literal["list", "tensor"],
    ) -> list[int] | torch.Tensor | ProxyArray:
        """Return cached proxy indices or the legacy container."""
        if not isinstance(as_proxy, bool):
            raise TypeError(f"as_proxy must be a bool, got {type(as_proxy).__name__}.")

        normalized_indices = tuple(int(index) for index in indices)
        if as_proxy:
            normalized_proxy_indices = normalized_indices if proxy_indices is None else tuple(map(int, proxy_indices))
            selector_cache = getattr(self, "_selector_cache", None)
            if selector_cache is None:
                selector_cache = _AssetSelectorCache()
                self._selector_cache = selector_cache
            return selector_cache.get(domain, normalized_proxy_indices, self.device)

        if legacy_type == "list":
            return list(normalized_indices)
        return torch.tensor(normalized_indices, dtype=torch.int32, device=self.device)

    def _clear_selector_cache(self) -> None:
        """Release all cached finder selectors owned by this asset."""
        selector_cache = getattr(self, "_selector_cache", None)
        if selector_cache is not None:
            selector_cache.clear()

    def _clear_debug_vis_callback(self) -> None:
        """Unregister the debug visualization callback."""
        self._sim.vis_marker_registry.clear_debug_vis_callback(self)

    @abstractmethod
    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Resets all internal buffers of selected environments.

        Args:
            env_ids: The indices of the object to reset. Defaults to None (all instances).
            env_mask: Boolean mask of the environments to reset. Shape is (num_instances,). Takes precedence over
                ``env_ids``; implementations must leave the unselected environments unchanged and must not
                synchronize the device. Defaults to None.
        """
        raise NotImplementedError

    @abstractmethod
    def write_data_to_sim(self):
        """Writes data to the simulator."""
        raise NotImplementedError

    @abstractmethod
    def update(self, dt: float):
        """Update the internal buffers.

        The time step ``dt`` is used to compute numerical derivatives of quantities such as joint
        accelerations which are not provided by the simulator.

        Args:
            dt: The amount of time passed from last ``update`` call.
        """
        raise NotImplementedError

    """
    Validation.
    """

    # Mapping from warp dtype to the trailing dimensions that a torch.Tensor
    # would have for the same data.  Subclasses may extend this (e.g. custom
    # ``vec6f`` in deformable objects) by updating the dict in their ``__init__``.
    _DTYPE_TO_TORCH_TRAILING_DIMS: dict[type, tuple[int, ...]] = {
        wp.float32: (),
        wp.int32: (),
        wp.vec2f: (2,),
        wp.vec3f: (3,),
        wp.vec4f: (4,),
        wp.transformf: (7,),
        wp.spatial_vectorf: (6,),
    }
    _SHAPE_AXIS_LIMITS = (("env_ids", "num_instances"),)

    def assert_shape_and_dtype(
        self,
        tensor: float | torch.Tensor | wp.array,
        shape: tuple[int, ...],
        dtype: type,
        name: str = "",
        *,
        axis_sizes: tuple[int, ...] | None = None,
    ) -> None:
        """Assert the shape and dtype of a tensor or warp array.

        Controlled by :attr:`AssetBaseCfg.disable_shape_checks`. When checks are
        disabled this method is a no-op.

        Args:
            tensor: The tensor or warp array to assert the shape of. Floats are skipped.
            shape: The expected leading dimensions (e.g. ``(num_envs, num_joints)``).
            dtype: The expected warp dtype.
            name: Optional parameter name for error messages.
            axis_sizes: Optional selector sizes. Defaults to the expected leading dimensions.
        """
        if self._check_shapes:
            cls = type(self).__name__
            prefix = f"{cls}: '{name}' " if name else f"{cls}: "
            for size, (axis_name, limit_name) in zip(axis_sizes or shape, self._SHAPE_AXIS_LIMITS):
                limit = getattr(self, limit_name)
                assert size <= limit, f"{prefix}{axis_name} size exceeds asset dimension: {size} > {limit}"
            if isinstance(tensor, (int, float)):
                return
            elif isinstance(tensor, wp.array):
                assert tensor.dtype == dtype, f"{prefix}Dtype mismatch: {tensor.dtype} != {dtype}"
                assert tensor.shape == shape, f"{prefix}Shape mismatch: {tensor.shape} != {shape}"
            elif isinstance(tensor, torch.Tensor):
                offset = self._DTYPE_TO_TORCH_TRAILING_DIMS.get(dtype)
                if offset is None:
                    raise ValueError(f"Unsupported dtype: {dtype}")
                assert tensor.shape == (*shape, *offset), (
                    f"{prefix}Shape mismatch: {tensor.shape} != {(*shape, *offset)}"
                )

    def assert_shape_and_dtype_mask(
        self,
        tensor: float | torch.Tensor | wp.array,
        masks: tuple[wp.array, ...],
        dtype: type,
        name: str = "",
        trailing_dims: tuple[int, ...] = (),
    ) -> None:
        """Assert the shape of a tensor or warp array against mask dimensions.

        Mask-based write methods expect **full-sized** data — one element per entry in each mask
        dimension, regardless of how many entries are ``True``. The expected leading shape is therefore
        ``(mask_0.shape[0], mask_1.shape[0], ...)`` (i.e. the *total* size of each dimension, not the
        number of selected entries).

        Controlled by :attr:`AssetBaseCfg.disable_shape_checks`. When checks are
        disabled this method is a no-op.

        Args:
            tensor: The tensor or warp array to assert the shape of. Floats are skipped.
            masks: Tuple of mask arrays whose ``shape[0]`` dimensions form the expected leading shape.
            dtype: The expected warp dtype.
            name: Optional parameter name for error messages.
            trailing_dims: Extra trailing dimensions to append (e.g. ``(9,)`` for inertias with ``wp.float32``).
        """
        if self._check_shapes:
            shape = (*tuple(m.shape[0] for m in masks), *trailing_dims)
            self.assert_shape_and_dtype(tensor, shape, dtype, name)

    """
    Implementation specific.
    """

    @abstractmethod
    def _initialize_impl(self):
        """Initializes the physics handles and internal buffers for the current backend."""
        raise NotImplementedError

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set debug visualization into visualization objects.

        This function is responsible for creating the visualization objects if they don't exist
        and input ``debug_vis`` is True. If the visualization objects exist, the function should
        set their visibility into the stage.
        """
        raise NotImplementedError(f"Debug visualization is not implemented for {self.__class__.__name__}.")

    def _debug_vis_callback(self, event):
        """Callback for debug visualization.

        This function calls the visualization objects and sets the data to visualize into them.
        """
        raise NotImplementedError(f"Debug visualization is not implemented for {self.__class__.__name__}.")

    """
    Internal simulation callbacks.
    """

    def _register_callbacks(self):
        """Registers physics lifecycle callbacks via the current backend's physics manager.

        The manager holds this asset weakly and ends these registrations when the asset is freed.
        """
        physics_mgr = self._backend_manager = self._sim.backend_manager
        # Acquire native physics resources once the runtime is ready.
        physics_mgr.register_callback(self._initialize_callback, PhysicsEvent.PHYSICS_READY, order=10, owner=self)
        physics_mgr._register_physics_consumer(self)
        physics_mgr.register_callback(self._invalidate_initialize_callback, PhysicsEvent.STOP, order=10, owner=self)

    def _initialize_callback(self, event):
        """Initializes the scene elements.

        .. note::
            Native physics handles must be valid. Backends may prepare this consumer
            directly before publishing :attr:`PhysicsEvent.PHYSICS_READY`.
        """
        if not self._is_initialized:
            self._backend = self._backend_manager.get_backend()
            self._device = self._backend_manager.get_device()
            self._initialize_impl()
            self._is_initialized = True

    def _invalidate_initialize_callback(self, event):
        """Invalidates the scene elements."""
        self._is_initialized = False
        self._env_index = self._all_env_ids = None
        self._clear_selector_cache()
        self._clear_debug_vis_callback()

    def _clear_callbacks(self) -> None:
        """Ends every registration of this asset."""
        self._backend_manager.deregister_owner(self)
        self._clear_debug_vis_callback()
