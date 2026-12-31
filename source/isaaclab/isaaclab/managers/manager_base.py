# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import torch

from ..physics import PhysicsEvent
from ..utils import string as string_utils
from ..utils import string_to_callable, to_dict
from ..utils.configclass import config_items, walk_config
from ..utils.tensor_processors import TensorProcessorCfg
from .manager_term_cfg import ManagerTermBaseCfg
from .scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from ..envs import ManagerBasedEnv
    from ..scene import InteractiveScene


def resolve_scene_entity(cfg: SceneEntityCfg, scene: InteractiveScene) -> None:
    """Resolve a term's member selections in place before constructing the term.

    Args:
        cfg: A private copy of the selection for this scene.
        scene: Scene with initialized assets and sensors.
    """
    if cfg.name not in scene.keys():
        raise ValueError(f"The scene entity '{cfg.name}' does not exist. Available entities: {scene.keys()}.")
    entity = scene[cfg.name]
    for axis, member, finder in (
        ("joint", "joint", "find_joints"),
        ("fixed_tendon", "fixed_tendon", "find_fixed_tendons"),
        ("body", "body", "find_bodies"),
        ("object_collection", "object", "find_objects"),
    ):
        names = getattr(cfg, f"{axis}_names")
        ids = getattr(cfg, f"{axis}_ids")
        if ids is None:
            ids = slice(None)
            setattr(cfg, f"{axis}_ids", ids)
        if names is None and ids == slice(None):
            continue
        if axis == "body" and hasattr(entity, "find_sensors"):
            member, finder = "sensor", "find_sensors"
        labels = getattr(entity, f"{member}_names")
        if isinstance(ids, int):
            ids = [ids]
        if isinstance(ids, slice) and ids.step is not None and ids.step < 0:
            ids = list(range(len(labels))[ids])
        if names is None:
            names = labels[ids] if isinstance(ids, slice) else [labels[i] for i in ids]
        else:
            names = [names] if isinstance(names, str) else names
            matched, _ = getattr(entity, finder)(names, preserve_order=cfg.preserve_order)
            if ids == slice(None):
                ids = slice(None) if names == labels else matched
            else:
                requested = list(range(len(labels))[ids]) if isinstance(ids, slice) else list(ids)
                if requested != list(matched):
                    raise ValueError(
                        f"Inconsistent {axis}_names and {axis}_ids for '{cfg.name}': {matched} != {requested}."
                    )
        setattr(cfg, f"{axis}_names", names)
        setattr(cfg, f"{axis}_ids", ids)


def finalize_scene_entities(configs: Iterable[SceneEntityCfg], device: str) -> None:
    """Share one read-only device tensor per ordered index list after all term constructors have run.

    Args:
        configs: Resolved selections that will be used together.
        device: Simulation device.
    """
    indices = {}
    for cfg in configs:
        for field in ("joint_ids", "fixed_tendon_ids", "body_ids", "object_collection_ids"):
            ids = getattr(cfg, field)
            if isinstance(ids, (slice, torch.Tensor)):
                continue
            key = tuple(ids)
            if key not in indices:
                indices[key] = torch.tensor(key, dtype=torch.long, device=device)
            setattr(cfg, field, indices[key])


class ManagerTermBase(ABC):
    """Base class for manager terms.

    Manager term implementations can be functions or classes. If the term is a class, it should
    inherit from this base class and implement the required methods.

    Each manager is implemented as a class that inherits from the :class:`ManagerBase` class. Each manager
    class should also have a corresponding configuration class that defines the configuration terms for the
    manager. Each term should the :class:`ManagerTermBaseCfg` class or its subclass.

    Example pseudo-code for creating a manager:

    .. code-block:: python

        from isaaclab.utils import configclass
        from isaaclab.managers import ManagerBase, ManagerTermBaseCfg


        @configclass
        class MyManagerCfg:
            my_term_1: ManagerTermBaseCfg = ManagerTermBaseCfg(...)
            my_term_2: ManagerTermBaseCfg = ManagerTermBaseCfg(...)
            my_term_3: ManagerTermBaseCfg = ManagerTermBaseCfg(...)


        # define manager instance
        my_manager = ManagerBase(cfg=ManagerCfg(), env=env)

    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        """Initialize the manager term.

        Args:
            cfg: The configuration object.
            env: The environment instance.
        """
        if isinstance(cfg, ManagerTermBaseCfg):
            _populate_term_defaults(self.__call__, cfg.params)
        # store the inputs
        self.cfg = cfg
        self._env = env

    """
    Properties.
    """

    @property
    def num_envs(self) -> int:
        """Number of environments."""
        return self._env.num_envs

    @property
    def device(self) -> str:
        """Device on which to perform computations."""
        return self._env.device

    @property
    def __name__(self) -> str:
        """Return the name of the class or subclass."""
        return self.__class__.__name__

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Resets the manager term.

        Args:
            env_ids: The environment ids. Defaults to None, in which case
                all environments are considered.
        """
        pass

    def serialize(self) -> dict:
        """General serialization call. Includes the configuration dict."""
        return {"cfg": to_dict(self.cfg)}

    def __call__(self, *args) -> Any:
        """Returns the value of the term required by the manager.

        In case of a class implementation, this function is called by the manager
        to get the value of the term. The arguments passed to this function are
        the ones specified in the term configuration (see :attr:`ManagerTermBaseCfg.params`).

        .. attention::
            To be consistent with memory-less implementation of terms with functions, it is
            recommended to ensure that the returned mutable quantities are cloned before
            returning them. For instance, if the term returns a tensor, it is recommended
            to ensure that the returned tensor is a clone of the original tensor. This prevents
            the manager from storing references to the tensors and altering the original tensors.

        Args:
            *args: Variable length argument list.

        Returns:
            The value of the term.
        """
        raise NotImplementedError("The method '__call__' should be implemented by the subclass.")


class ManagerBase(ABC):
    """Base class for all managers."""

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        """Initialize the manager.

        This function is responsible for parsing the configuration object and creating the terms.

        If the simulation is not playing, the scene entities are not resolved immediately.
        Instead, the resolution is deferred until the simulation starts. This is done to ensure
        that the scene entities are resolved even if the manager is created after the simulation
        has already started.

        Args:
            cfg: The configuration object. If None, the manager is initialized without any terms.
            env: The environment instance.
        """
        self.cfg = copy.deepcopy(cfg)
        self._env = env
        self._scene_entity_cfgs: dict[int, SceneEntityCfg] = {}
        self._pending_terms: list[tuple[str, ManagerTermBaseCfg]] | None = None
        if not env.sim.is_playing():
            self._pending_terms = []
            # Assets and sensors initialize at order 10, before terms resolve their selections.
            self._env.sim.backend_manager.register_callback(
                self._resolve_terms_callback, PhysicsEvent.PHYSICS_READY, order=20, owner=self
            )

        # parse config to create terms information
        if self.cfg:
            self._prepare_terms()
            if self._pending_terms is None:
                self._finalize_scene_entities()

    """
    Properties.
    """

    @property
    def num_envs(self) -> int:
        """Number of environments."""
        return self._env.num_envs

    @property
    def device(self) -> str:
        """Device on which to perform computations."""
        return self._env.device

    @property
    @abstractmethod
    def active_terms(self) -> list[str] | dict[str, list[str]]:
        """Name of active terms."""
        raise NotImplementedError

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """Resets the manager and returns logging information for the current time-step.

        Args:
            env_ids: The environment ids for which to log data.
                Defaults None, which logs data for all environments.

        Returns:
            Dictionary containing the logging information.
        """
        return {}

    def find_terms(self, name_keys: str | Sequence[str]) -> list[str]:
        """Find terms in the manager based on the names.

        This function searches the manager for terms based on the names. The names can be
        specified as regular expressions or a list of regular expressions. The search is
        performed on the active terms in the manager.

        Please check the :func:`~isaaclab.utils.string.resolve_matching_names` function for more
        information on the name matching.

        Args:
            name_keys: A regular expression or a list of regular expressions to match the term names.

        Returns:
            A list of term names that match the input keys.
        """
        # resolve search keys
        if isinstance(self.active_terms, dict):
            list_of_strings = []
            for names in self.active_terms.values():
                list_of_strings.extend(names)
        else:
            list_of_strings = self.active_terms

        # return the matching names
        return string_utils.resolve_matching_names(name_keys, list_of_strings)[1]

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples.

        The first element of the tuple is the name of the term and the second element is the raw value(s) of the term.

        Returns:
            The active terms.
        """
        raise NotImplementedError

    """
    Implementation specific.
    """

    @abstractmethod
    def _prepare_terms(self):
        """Prepare terms information from the configuration object."""
        raise NotImplementedError

    """
    Internal callbacks.
    """

    def _resolve_terms_callback(self, event):
        """Resolve just the terms registered during preparation, including grouped terms."""
        if self._pending_terms is None:
            return
        for name, term in self._pending_terms:
            self._process_term_cfg_at_play(name, term)
        self._finalize_scene_entities()
        self._pending_terms = None

    """
    Internal functions.
    """

    def _resolve_common_term_cfg(self, term_name: str, term_cfg: ManagerTermBaseCfg, min_argc: int = 1):
        """Resolve common attributes of the term configuration.

        Usually, called by the :meth:`_prepare_terms` method to resolve common attributes of the term
        configuration. These include:

        * Resolving the term function and checking if it is callable.
        * Checking if the term function's arguments are matched by the parameters.
        * Resolving special attributes of the term configuration like ``asset_cfg``, ``sensor_cfg``, etc.
        * Initializing the term if it is a class.

        The last two steps are only possible once the simulation starts playing.

        By default, all term functions are expected to have at least one argument, which is the
        environment object. Some other managers may expect functions to take more arguments, for
        instance, the environment indices as the second argument. In such cases, the
        ``min_argc`` argument can be used to specify the minimum number of arguments
        required by the term function to be called correctly by the manager.

        Args:
            term_name: The name of the term.
            term_cfg: The term configuration.
            min_argc: The minimum number of arguments required by the term function to be called correctly
                by the manager.

        Raises:
            TypeError: If the term configuration is not of type :class:`ManagerTermBaseCfg`.
            ValueError: If the scene entity defined in the term configuration does not exist.
            AttributeError: If the term function is not callable.
            ValueError: If the term function's arguments are not matched by the parameters.
        """
        # check if the term is a valid term config
        if not isinstance(term_cfg, ManagerTermBaseCfg):
            raise TypeError(
                f"Configuration for the term '{term_name}' is not of type ManagerTermBaseCfg."
                f" Received: '{type(term_cfg)}'."
            )

        if isinstance(term_cfg.func, str):
            term_cfg.func = string_to_callable(term_cfg.func)
        func = term_cfg.func
        if inspect.isclass(func):
            if not issubclass(func, ManagerTermBase):
                raise TypeError(
                    f"Configuration for the term '{term_name}' is not of type ManagerTermBase. Received: '{func}'."
                )
            func = func.__call__
            min_argc += 1  # self
        if not callable(func):
            raise AttributeError(f"The term '{term_name}' is not callable. Received: {term_cfg.func}")

        supplied = list(term_cfg.params)
        parameters = _populate_term_defaults(func, term_cfg.params)
        required = [k for k, p in parameters.items() if p.default is inspect.Parameter.empty]
        optional = [k for k, p in parameters.items() if p.default is not inspect.Parameter.empty]
        expected = (required + optional)[min_argc:]
        if expected and set(expected) != set(supplied + optional):
            raise ValueError(
                f"The term '{term_name}' expects mandatory parameters: {required[min_argc:]}"
                f" and optional parameters: {optional}, but received: {supplied}."
            )

        if self._pending_terms is None:
            self._process_term_cfg_at_play(term_name, term_cfg)
        else:
            self._pending_terms.append((term_name, term_cfg))

    def _process_term_cfg_at_play(self, term_name: str, term_cfg: ManagerTermBaseCfg):
        """Resolve manager-owned fields before constructing their enclosing class terms."""

        def children(node: Any) -> Iterable[tuple[Any, Any]]:
            if isinstance(node, (ManagerTermBaseCfg, TensorProcessorCfg)):
                if node is not term_cfg:
                    if isinstance(node.func, str):
                        node.func = string_to_callable(node.func)
                    if isinstance(node, ManagerTermBaseCfg):
                        _populate_term_defaults(node.func, node.params)
                return ((f.name, getattr(node, f.name)) for f in fields(node) if f.name != "func")
            return config_items(node) if isinstance(node, (dict, list, tuple)) else ()

        for path, node in walk_config(term_cfg, term_name, children=children):
            if isinstance(node, SceneEntityCfg) and id(node) not in self._scene_entity_cfgs:
                try:
                    resolve_scene_entity(node, self._env.scene)
                except ValueError as e:
                    raise ValueError(f"Error while parsing '{path}'. {e}") from e
                self._scene_entity_cfgs[id(node)] = node
            elif isinstance(node, ManagerTermBaseCfg) and inspect.isclass(node.func):
                node.func = node.func(cfg=node, env=self._env)

    def _finalize_scene_entities(self) -> None:
        """Keep host selections available until every class term has been constructed."""
        finalize_scene_entities(self._scene_entity_cfgs.values(), self.device)
        self._scene_entity_cfgs.clear()


def _populate_term_defaults(func: Callable, params: dict[str, Any]) -> Mapping[str, inspect.Parameter]:
    """Give each term its own omitted keyword defaults without replacing explicit parameters."""
    parameters = inspect.signature(func.__call__ if inspect.isclass(func) else func).parameters
    defaults = {
        name: parameter.default
        for name, parameter in parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and parameter.default is not inspect.Parameter.empty
        and name not in params
    }
    if defaults:
        params.update(copy.deepcopy(defaults))
    return parameters
