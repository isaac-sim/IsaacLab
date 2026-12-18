# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation manager for computing observation signals for a given world."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from prettytable import PrettyTable

from ..envs.utils.io_descriptors import _warn_io_descriptors_deprecated
from ..sensors import Camera, SensorBase
from ..utils import instantiate, noise, tensor_processors, to_dict
from ..utils.buffers import CircularBuffer, DelayBuffer
from .manager_base import ManagerBase, ManagerTermBase
from .manager_term_cfg import ObservationGroupCfg, ObservationTermCfg

if TYPE_CHECKING:
    from ..envs import ManagerBasedEnv


class ObservationManager(ManagerBase):
    """Manager for computing observation signals for a given world.

    Observations are organized into groups based on their intended usage. This allows having different observation
    groups for different types of learning such as asymmetric actor-critic and student-teacher training. Each
    group contains observation terms which contain information about the observation function to call, the noise
    corruption model to use, and the sensor to retrieve data from.

    Each observation group should inherit from the :class:`ObservationGroupCfg` class. Within each group, each
    observation term should instantiate the :class:`ObservationTermCfg` class. Based on the configuration, the
    observations in a group can be concatenated into a single tensor or returned as a dictionary with keys
    corresponding to the term's name.

    If the observations in a group are concatenated, the shape of the concatenated tensor is computed based on the
    shapes of the individual observation terms. This information is stored in the :attr:`group_obs_dim` dictionary
    with keys as the group names and values as the shape of the observation tensor. When the terms in a group are not
    concatenated, the attribute stores a list of shapes for each term in the group.

    .. note::
        When the observation terms in a group do not have the same shape, the observation terms cannot be
        concatenated. In this case, please set the :attr:`ObservationGroupCfg.concatenate_terms` attribute in the
        group configuration to False.

    Observations can also have history. This means a running history is updated per sim step. History can be controlled
    per :class:`ObservationTermCfg` (See the :attr:`ObservationTermCfg.history_length` and
    :attr:`ObservationTermCfg.flatten_history_dim`). History can also be controlled via :class:`ObservationGroupCfg`
    where group configuration overwrites per term configuration if set. History dim order is set by
    :attr:`ObservationTermCfg.history_newest_first` or :attr:`ObservationGroupCfg.history_newest_first`.

    The observation manager can be used to compute observations for all the groups or for a specific group. The
    observations are computed by calling the registered functions for each term in the group. The functions are
    called in the order of the terms in the group. The functions are expected to return a tensor with shape
    (num_envs, ...).

    If a noise model or custom tensor processor is registered for a term, it transforms
    the observation and returns a tensor with the same shape as the observation.
    The observations are clipped and scaled as per the configuration settings.

    Returned observations are independent snapshots, including dictionary entries and history.
    Copies are made before mutating borrowed storage or retaining it across term evaluations.
    Ordinary term and custom callback outputs are treated as borrowed. Terms declaring the
    keyword-only parameter ``out=None`` write into a fresh manager allocation. Clipping and scaling create
    independent storage when needed, allowing subsequent processing to reuse that storage.
    """

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        """Initialize observation manager.

        Args:
            cfg: The configuration object or dictionary (``dict[str, ObservationGroupCfg]``).
            env: The environment instance.

        Raises:
            ValueError: If the configuration is None.
            RuntimeError: If the shapes of the observation terms in a group are not compatible for concatenation
                and the :attr:`~ObservationGroupCfg.concatenate_terms` attribute is set to True.
        """
        # check that cfg is not None
        if cfg is None:
            raise ValueError("Observation manager configuration is None. Please provide a valid configuration.")

        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)

        # A camera can appear in several active terms or groups. Keep its first observation order.
        self._observed_cameras: list[Camera] = []
        for name in dict.fromkeys(entity_cfg.name for entity_cfg in self._scene_entity_cfgs):
            entity = env.scene[name]
            if isinstance(entity, Camera) and entity.supports_batch_update:
                self._observed_cameras.append(entity)

        # compute combined vector for obs group
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        for group_name, group_term_dims in self._group_obs_term_dim.items():
            # if terms are concatenated, compute the combined shape into a single tuple
            # otherwise, keep the list of shapes as is
            if self._group_obs_concatenate[group_name]:
                try:
                    term_dims = torch.stack([torch.tensor(dims, device="cpu") for dims in group_term_dims], dim=0)
                    if len(term_dims.shape) > 1:
                        if self._group_obs_concatenate_dim[group_name] >= 0:
                            dim = self._group_obs_concatenate_dim[group_name] - 1  # account for the batch offset
                        else:
                            dim = self._group_obs_concatenate_dim[group_name]
                        dim_sum = torch.sum(term_dims[:, dim], dim=0)
                        term_dims[0, dim] = dim_sum
                        term_dims = term_dims[0]
                    else:
                        term_dims = torch.sum(term_dims, dim=0)
                    self._group_obs_dim[group_name] = tuple(term_dims.tolist())
                except RuntimeError:
                    raise RuntimeError(
                        f"Unable to concatenate observation terms in group '{group_name}'."
                        f" The shapes of the terms are: {group_term_dims}."
                        " Please ensure that the shapes are compatible for concatenation."
                        " Otherwise, set 'concatenate_terms' to False in the group configuration."
                    )
            else:
                self._group_obs_dim[group_name] = group_term_dims

        # Stores the latest observations.
        self._obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None

    def __str__(self) -> str:
        """Returns: A string representation for the observation manager."""
        msg = f"<ObservationManager> contains {len(self._group_obs_term_names)} groups.\n"

        # add info for each group
        for group_name, group_dim in self._group_obs_dim.items():
            # create table for term information
            table = PrettyTable()
            table.title = f"Active Observation Terms in Group: '{group_name}'"
            if self._group_obs_concatenate[group_name]:
                table.title += f" (shape: {group_dim})"
            table.field_names = ["Index", "Name", "Shape"]
            # set alignment of table columns
            table.align["Name"] = "l"
            # add info for each term
            obs_terms = zip(
                self._group_obs_term_names[group_name],
                self._group_obs_term_dim[group_name],
            )
            for index, (name, dims) in enumerate(obs_terms):
                # resolve inputs to simplify prints
                tab_dims = tuple(dims)
                # add row
                table.add_row([index, name, tab_dims])
            # convert table to string
            msg += table.get_string()
            msg += "\n"

        return msg

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples.

        The first element of the tuple is the name of the term and the second element is the raw value(s) of the term.

        Args:
            env_idx: The specific environment to pull the active terms from.

        Returns:
            The active terms.
        """
        terms = []

        if self._obs_buffer is None:
            self.compute()
        obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] = self._obs_buffer

        for group_name, term_layout in self.group_obs_term_layout.items():
            if not self.group_obs_concatenate[group_name]:
                for name, term in obs_buffer[group_name].items():
                    terms.append((group_name + "-" + name, term[env_idx].cpu().tolist()))
                continue
            # the layout picks each term's values out of the group's output, oldest history sample first
            values = obs_buffer[group_name][env_idx].flatten().cpu()
            term_cfgs, term_dims = self._group_obs_term_cfgs[group_name], self._group_obs_term_dim[group_name]
            for (name, layout), cfg, shape in zip(term_layout.items(), term_cfgs, term_dims):
                layout = layout.flip(0) if cfg.history_newest_first else layout
                terms.append((group_name + "-" + name, values[layout].reshape(shape).tolist()))

        return terms

    """
    Properties.
    """

    @property
    def active_terms(self) -> dict[str, list[str]]:
        """Name of active observation terms in each group.

        The keys are the group names and the values are the list of observation term names in the group.
        """
        return self._group_obs_term_names

    @property
    def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]:
        """Shape of computed observations in each group.

        The key is the group name and the value is the shape of the observation tensor.
        If the terms in the group are concatenated, the value is a single tuple representing the
        shape of the concatenated observation tensor. Otherwise, the value is a list of tuples,
        where each tuple represents the shape of the observation tensor for a term in the group.
        """
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
        """Shape of individual observation terms in each group.

        The key is the group name and the value is a list of tuples representing the shape of the observation terms
        in the group. The order of the tuples corresponds to the order of the terms in the group.
        This matches the order of the terms in the :attr:`active_terms`.
        """
        return self._group_obs_term_dim

    @property
    def group_obs_concatenate(self) -> dict[str, bool]:
        """Whether the observation terms are concatenated in each group or not.

        The key is the group name and the value is a boolean specifying whether the observation terms in the group
        are concatenated into a single tensor. If True, the observations are concatenated along
        :attr:`~ObservationGroupCfg.concatenate_dim` (the last dimension by default).

        The values are set based on the :attr:`~ObservationGroupCfg.concatenate_terms` attribute in the group
        configuration.
        """
        return self._group_obs_concatenate

    @property
    def group_obs_term_layout(self) -> dict[str, dict[str, torch.Tensor]]:
        """Where each value of each observation term lands in its group's output.

        The keys are the group and term names. Each tensor has shape (``max(history_length, 1)``, ...), one row per
        history sample from oldest to newest followed by the shape of one sample, and holds the flat index of each
        value in the group's output for one environment. For a group that does not concatenate, the index is into the
        term's own output. The layout is built on first access.
        """
        if self._group_obs_term_layout is None:
            self._group_obs_term_layout = {
                group_name: self._layout(group_name) for group_name in self._group_obs_term_names
            }
        return self._group_obs_term_layout

    @property
    def get_IO_descriptors(self, group_names_to_export: list[str] = ["policy"]):
        """Get the IO descriptors for the observation manager.

        .. deprecated:: 3.0
           IO descriptors will be removed in Isaac Lab 3.2.

        Returns:
            A dictionary with keys as the group names and values as the IO descriptors.
        """
        _warn_io_descriptors_deprecated(stacklevel=3)
        return self._collect_io_descriptors(group_names_to_export)

    def _collect_io_descriptors(self, group_names_to_export: list[str] = ["policy"]):
        """Collect IO descriptors without emitting a deprecation warning."""
        group_data = {}

        for group_name in self._group_obs_term_names:
            group_data[group_name] = []
            # check if group name is valid
            if group_name not in self._group_obs_term_names:
                raise ValueError(
                    f"Unable to find the group '{group_name}' in the observation manager."
                    f" Available groups are: {list(self._group_obs_term_names.keys())}"
                )
            # iterate over all the terms in each group
            group_term_names = self._group_obs_term_names[group_name]
            # read attributes for each term
            obs_terms = zip(group_term_names, self._group_obs_term_cfgs[group_name])
            for term_name, term_cfg in obs_terms:
                # Call to the observation function to get the IO descriptor with the inspect flag set to True
                try:
                    term_cfg.func(self._env, **term_cfg.params, inspect=True)
                    # Copy the descriptor and update with the term's own extra parameters
                    desc = term_cfg.func._descriptor.__dict__.copy()
                    # Create a dictionary to store the overloads
                    overloads = {}
                    # Iterate over the term's own parameters and add them to the overloads dictionary
                    for k, v in term_cfg.__dict__.items():
                        # For now we do not add the noise model
                        if k in [
                            "tensor_processors",
                            "clip",
                            "scale",
                            "delay_min_lag",
                            "delay_max_lag",
                            "delay_hold_prob",
                            "history_length",
                            "flatten_history_dim",
                            "history_newest_first",
                        ]:
                            overloads[k] = v
                    desc.update(overloads)
                    group_data[group_name].append(desc)
                except Exception as e:
                    print(f"Error getting IO descriptor for term '{term_name}' in group '{group_name}': {e}")
        # Format the data for YAML export
        formatted_data = {}
        for group_name, data in group_data.items():
            formatted_data[group_name] = []
            for item in data:
                name = item.pop("name")
                formatted_item = {"name": name, "overloads": {}, "extras": item.pop("extras")}
                for k, v in item.items():
                    # Check if v is a tuple and convert to list
                    if isinstance(v, tuple):
                        v = list(v)
                    # Check if v is a tensor and convert to list
                    if isinstance(v, torch.Tensor):
                        v = v.detach().cpu().numpy().tolist()
                    if k in [
                        "scale",
                        "clip",
                        "delay_min_lag",
                        "delay_max_lag",
                        "delay_hold_prob",
                        "history_length",
                        "flatten_history_dim",
                        "history_newest_first",
                    ]:
                        formatted_item["overloads"][k] = v
                    elif k in ["tensor_processors", "description", "units"]:
                        formatted_item["extras"][k] = v
                    else:
                        formatted_item[k] = v
                formatted_data[group_name].append(formatted_item)
        formatted_data = {k: v for k, v in formatted_data.items() if k in group_names_to_export}
        return formatted_data

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # call all terms that are classes
        for group_name, group_cfg in self._group_obs_class_term_cfgs.items():
            for term_cfg in group_cfg:
                term_cfg.func.reset(env_ids=env_ids)
            # reset delay and observation histories for the selected environments
            for term_name in self._group_obs_term_names[group_name]:
                if term_name in self._group_obs_term_delay_buffer[group_name]:
                    self._group_obs_term_delay_buffer[group_name][term_name].reset(env_ids)
                if term_name in self._group_obs_term_history_buffer[group_name]:
                    self._group_obs_term_history_buffer[group_name][term_name].reset(batch_ids=env_ids)
        # call all tensor processors that are classes
        for tensor_processor in self._group_obs_class_instances:
            tensor_processor.reset(env_ids=env_ids)

        # nothing to log here
        return {}

    def compute(self, update_history: bool = False) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Compute the observations per group for all groups.

        The method computes the observations for all the groups handled by the observation manager.
        Please check the :meth:`compute_group` on the processing of observations per group.

        Args:
            update_history: Whether to record a new sample in delay and observation history buffers.
                Defaults to False, which reads recorded data without advancing either buffer. For a delay
                buffer with no sample since initialization or reset, the current observation is returned.

        Returns:
            A dictionary with keys as the group names and values as the computed observations.
            The observations are either concatenated into a single tensor or returned as a dictionary
            with keys corresponding to the term's name.
        """
        if len(self._observed_cameras) > 1:
            # Scene updates already advanced the sensor clocks. Refresh only pending captures.
            SensorBase._process_batch(self._observed_cameras)

        # create a buffer for storing obs from all the groups
        obs_buffer = dict()
        # iterate over all the terms in each group
        for group_name in self._group_obs_term_names:
            obs_buffer[group_name] = self.compute_group(group_name, update_history=update_history)
        # otherwise return a dict with observations of all groups

        # Cache the observations.
        self._obs_buffer = obs_buffer
        return obs_buffer

    def compute_group(self, group_name: str, update_history: bool = False) -> torch.Tensor | dict[str, torch.Tensor]:
        """Computes the observations for a given group.

        The observations for a given group are computed by calling the registered functions for each
        term in the group. The functions are called in the order of the terms in the group. The functions
        are expected to return a tensor with shape (num_envs, ...).

        The following steps are performed for each observation term:

        1. Compute observation term by calling the function
        2. Apply custom tensor processors in the order specified in :attr:`ObservationTermCfg.tensor_processors`
        3. Apply corruption/noise model based on :attr:`ObservationTermCfg.noise`
        4. Apply clipping based on :attr:`ObservationTermCfg.clip`
        5. Apply scaling based on :attr:`ObservationTermCfg.scale`
        6. Apply delay based on :attr:`ObservationTermCfg.delay_min_lag` and :attr:`ObservationTermCfg.delay_max_lag`
        7. Append the delayed observation to history if requested

        We apply noise before clipping and scaling to maintain the integrity of how noise affects the data
        as it truly exists in the real world. If the noise is applied after clipping or scaling, the noise
        could be artificially constrained or amplified, which might misrepresent how noise naturally occurs
        in the data.

        Args:
            group_name: The name of the group for which to compute the observations.
            update_history: Whether to record a new sample in delay and observation history buffers.
                Defaults to False, which reads recorded data without advancing either buffer. For a delay
                buffer with no sample since initialization or reset, the current observation is returned.

        Returns:
            Depending on the group's configuration, the tensors for individual observation terms are
            concatenated along the last dimension into a single tensor. Otherwise, they are returned as
            a dictionary with keys corresponding to the term's name.

        Raises:
            ValueError: If input ``group_name`` is not a valid group handled by the manager.
        """
        if group_name not in self._group_obs_term_names:
            raise ValueError(
                f"Unable to find the group '{group_name}' in the observation manager."
                f" Available groups are: {list(self._group_obs_term_names.keys())}"
            )
        group_term_names = self._group_obs_term_names[group_name]
        group_obs = dict.fromkeys(group_term_names, None)
        term_cfgs = self._group_obs_term_cfgs[group_name]
        obs_terms = zip(group_term_names, term_cfgs)

        # evaluate terms: compute, apply custom tensor processors, add noise, clip, scale
        for term_name, term_cfg in obs_terms:
            output_spec = self._term_output_specs.get((group_name, term_name))
            owned = output_spec is not None
            if output_spec is not None:
                shape, dtype, device = output_spec
                obs = torch.empty(shape, dtype=dtype, device=device)
                if term_cfg.func(self._env, **term_cfg.params, out=obs) is not obs:
                    raise ValueError(
                        f"Observation term '{group_name}/{term_name}' must return the supplied 'out' tensor."
                    )
            else:
                obs = term_cfg.func(self._env, **term_cfg.params)
            # apply post-processing
            if term_cfg.tensor_processors is not None:
                for tensor_processor_cfg in term_cfg.tensor_processors:
                    owned = False
                    # Custom callbacks may modify or retain their input.
                    obs = obs.clone()
                    if isinstance(tensor_processor_cfg.func, tensor_processors.TensorProcessor):
                        obs = tensor_processor_cfg.func(obs)
                    else:
                        obs = tensor_processor_cfg.func(obs, **tensor_processor_cfg.params)
            # Noise callbacks must not modify their input, but may return borrowed storage.
            if isinstance(term_cfg.noise, noise.NoiseCfg):
                obs = term_cfg.noise.func(obs, term_cfg.noise)
                owned = False
            elif isinstance(term_cfg.noise, noise.NoiseModelCfg) and term_cfg.noise.func is not None:
                obs = term_cfg.noise.func(obs)
                owned = False
            if term_cfg.clip:
                obs = (
                    obs.clip_(min=term_cfg.clip[0], max=term_cfg.clip[1])
                    if owned
                    else obs.clip(min=term_cfg.clip[0], max=term_cfg.clip[1])
                )
                owned = True
            if term_cfg.scale is not None:
                obs = obs.mul_(term_cfg.scale) if owned else obs * term_cfg.scale
                owned = True
            if term_name in self._group_obs_term_delay_buffer[group_name]:
                obs = self._group_obs_term_delay_buffer[group_name][term_name].compute(
                    obs, update_history=update_history
                )
                # the delay buffer returns storage independent of its history
                owned = True
            # Update the history buffer if observation term has history enabled
            if term_cfg.history_length > 0:
                circular_buffer = self._group_obs_term_history_buffer[group_name][term_name]
                if update_history:
                    circular_buffer.append(obs)
                elif circular_buffer._buffer is None:
                    # because circular buffer only exits after the simulation steps,
                    # this guards history buffer from corruption by external calls before simulation start
                    circular_buffer = CircularBuffer(
                        max_len=circular_buffer.max_length,
                        batch_size=circular_buffer.batch_size,
                        device=circular_buffer.device,
                        stack_dim=1 if obs.ndim > 1 else None,
                    )
                    circular_buffer.append(obs)

                obs = self._arrange_history(term_cfg, circular_buffer.buffer)
                # flip always copies, so a newest-first result no longer borrows the history storage
                owned = term_cfg.history_newest_first
            # Secure borrowed storage before another term can overwrite it, including shared scratch buffers.
            group_obs[term_name] = obs if owned else obs.clone()

        return self._concatenate(group_name, group_obs) if self._group_obs_concatenate[group_name] else group_obs

    def _concatenate(self, group_name: str, group_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Join the outputs of a concatenating group's terms, each with a leading batch dimension."""
        if len(group_obs) == 1:
            return next(iter(group_obs.values()))
        if self._group_obs_time_major[group_name]:
            history_length = self._group_obs_term_cfgs[group_name][0].history_length
            batch = next(iter(group_obs.values())).shape[0]
            return torch.cat([obs.reshape(batch, history_length, -1) for obs in group_obs.values()], dim=-1).reshape(
                batch, -1
            )
        # the concatenate dimension accounts for the batch dimension if a positive dimension is given
        return torch.cat(list(group_obs.values()), dim=self._group_obs_concatenate_dim[group_name])

    @staticmethod
    def _arrange_history(term_cfg: ObservationTermCfg, history: torch.Tensor) -> torch.Tensor:
        """Order and flatten a term's history, shaped (batch, history, ...), as the term outputs it."""
        if term_cfg.history_newest_first:
            history = history.flip(1)
        return history.flatten(1) if term_cfg.flatten_history_dim else history

    def _layout(self, group_name: str) -> dict[str, torch.Tensor]:
        """Place each term's values in its output by arranging their identities as :meth:`compute_group` does."""
        identities, outputs, offset = {}, {}, 0
        term_names, term_cfgs = self._group_obs_term_names[group_name], self._group_obs_term_cfgs[group_name]
        for term_name, term_cfg, shape in zip(term_names, term_cfgs, self._group_obs_term_sample_shape[group_name]):
            identities[term_name] = torch.arange(offset, offset + math.prod(shape), device="cpu").view(shape)
            offset += identities[term_name].numel()
            samples = identities[term_name].unsqueeze(0)
            outputs[term_name] = self._arrange_history(term_cfg, samples) if term_cfg.history_length else samples[:, 0]
        orders = (
            [self._concatenate(group_name, outputs)] if self._group_obs_concatenate[group_name] else outputs.values()
        )
        position = torch.empty(offset, dtype=torch.long, device="cpu")
        for order in orders:
            position[order.flatten()] = torch.arange(order.numel(), device="cpu")
        return {term_name: position[identity] for term_name, identity in identities.items()}

    def serialize(self) -> dict:
        """Serialize the observation term configurations for all active groups.

        Returns:
            A dictionary where each group name maps to its serialized observation term configurations.
        """
        output = {
            group_name: {
                term_name: (
                    term_cfg.func.serialize()
                    if isinstance(term_cfg.func, ManagerTermBase)
                    else {"cfg": to_dict(term_cfg)}
                )
                for term_name, term_cfg in zip(
                    self._group_obs_term_names[group_name],
                    self._group_obs_term_cfgs[group_name],
                )
            }
            for group_name in self.active_terms.keys()
        }

        return output

    """
    Helper functions.
    """

    def _resolve_common_term_cfg(self, term_name: str, term_cfg: ObservationTermCfg, min_argc: int = 1):
        if "out" in term_cfg.params:
            raise ValueError(f"Observation term '{term_name}': 'out' is reserved for the manager.")
        super()._resolve_common_term_cfg(term_name, term_cfg, min_argc)
        # The destination is supplied by the manager, not by the term configuration.
        term_cfg.params.pop("out", None)

    def _prepare_term_output(self, group_name: str, term_name: str, term_cfg: ObservationTermCfg) -> tuple[int, ...]:
        """Probe output dimensions and cache destination specifications for explicitly supported terms."""
        out_param = inspect.signature(term_cfg.func).parameters.get("out")
        writes_output = out_param is not None and out_param.kind is inspect.Parameter.KEYWORD_ONLY
        if writes_output and out_param.default is not None:
            raise ValueError(f"Observation term '{group_name}/{term_name}' must declare keyword-only 'out=None'.")
        sample = term_cfg.func(self._env, **term_cfg.params)
        if not isinstance(sample, torch.Tensor):
            raise TypeError(
                f"Observation term '{group_name}/{term_name}' must return a torch.Tensor."
                f" Received: {type(sample).__name__}."
            )
        shape = tuple(sample.shape)
        if writes_output:
            self._term_output_specs[group_name, term_name] = (shape, sample.dtype, sample.device)
        return shape

    def _prepare_terms(self):  # noqa: C901
        """Prepares a list of observation terms functions."""
        # create buffers to store information for each observation group
        # TODO: Make this more convenient by using data structures.
        self._term_output_specs: dict[tuple[str, str], tuple[tuple[int, ...], torch.dtype, torch.device]] = {}
        self._group_obs_term_names: dict[str, list[str]] = {}
        self._group_obs_term_dim: dict[str, list[tuple[int, ...]]] = {}
        self._group_obs_term_cfgs: dict[str, list[ObservationTermCfg]] = {}
        self._group_obs_class_term_cfgs: dict[str, list[ObservationTermCfg]] = {}
        self._group_obs_concatenate: dict[str, bool] = {}
        self._group_obs_concatenate_dim: dict[str, int] = {}
        self._group_obs_time_major: dict[str, bool] = {}
        self._group_obs_term_sample_shape: dict[str, list[tuple[int, ...]]] = {}
        self._group_obs_term_layout: dict[str, dict[str, torch.Tensor]] | None = None

        self._group_obs_term_delay_buffer: dict[str, dict[str, DelayBuffer]] = {}
        self._group_obs_term_history_buffer: dict[str, dict] = {}
        # create a list to store class instances, e.g., for tensor processors and noise models
        # we store it as a separate list to only call reset on them and prevent unnecessary calls
        self._group_obs_class_instances: list[tensor_processors.TensorProcessor | noise.NoiseModel] = []

        # make sure the simulation is playing since we compute obs dims which needs asset quantities
        if not self._env.sim.is_playing():
            raise RuntimeError(
                "Simulation is not playing. Observation manager requires the simulation to be playing"
                " to compute observation dimensions. Please start the simulation before using the"
                " observation manager."
            )

        # check if config is dict already
        if isinstance(self.cfg, dict):
            group_cfg_items = self.cfg.items()
        else:
            group_cfg_items = self.cfg.__dict__.items()
        # iterate over all the groups
        for group_name, group_cfg in group_cfg_items:
            # check for non config
            if group_cfg is None:
                continue
            # check if the term is a curriculum term
            if not isinstance(group_cfg, ObservationGroupCfg):
                raise TypeError(
                    f"Observation group '{group_name}' is not of type 'ObservationGroupCfg'."
                    f" Received: '{type(group_cfg)}'."
                )
            # initialize list for the group settings
            self._group_obs_term_names[group_name] = []
            self._group_obs_term_dim[group_name] = []
            self._group_obs_term_cfgs[group_name] = []
            self._group_obs_class_term_cfgs[group_name] = []

            # history buffers
            group_entry_delay_buffer: dict[str, DelayBuffer] = {}
            group_entry_history_buffer: dict[str, CircularBuffer] = {}
            self._group_obs_term_sample_shape[group_name] = []

            # read common config for the group
            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
            # to account for the batch dimension
            self._group_obs_concatenate_dim[group_name] = (
                group_cfg.concatenate_dim + 1 if group_cfg.concatenate_dim >= 0 else group_cfg.concatenate_dim
            )
            self._group_obs_time_major[group_name] = (
                group_cfg.history_order == "time"
                and group_cfg.history_length is not None
                and group_cfg.history_length > 0
                and group_cfg.flatten_history_dim
                and group_cfg.concatenate_terms
                and group_cfg.concatenate_dim == -1
            )

            # check if config is dict already
            if isinstance(group_cfg, dict):
                term_cfg_items = group_cfg.items()
            else:
                term_cfg_items = group_cfg.__dict__.items()
            # iterate over all the terms in each group
            for term_name, term_cfg in term_cfg_items:
                # skip non-obs settings
                if term_name in [
                    "enable_corruption",
                    "concatenate_terms",
                    "history_length",
                    "flatten_history_dim",
                    "history_order",
                    "history_newest_first",
                    "concatenate_dim",
                ]:
                    continue
                # check for non config
                if term_cfg is None:
                    continue
                if not isinstance(term_cfg, ObservationTermCfg):
                    raise TypeError(
                        f"Configuration for the term '{term_name}' is not of type ObservationTermCfg."
                        f" Received: '{type(term_cfg)}'."
                    )
                term_cfg._migrate_modifiers()
                term_cfg.validate_config()
                # resolve common terms in the config
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg, min_argc=1)

                # check noise settings
                if not group_cfg.enable_corruption:
                    term_cfg.noise = None
                # check group history params and override terms
                if group_cfg.history_length is not None:
                    term_cfg.history_length = group_cfg.history_length
                    term_cfg.flatten_history_dim = group_cfg.flatten_history_dim
                if group_cfg.history_newest_first is not None:
                    term_cfg.history_newest_first = group_cfg.history_newest_first
                # add term config to list
                self._group_obs_term_names[group_name].append(term_name)
                self._group_obs_term_cfgs[group_name].append(term_cfg)
                # call function the first time to fill up dimensions
                obs_dims = self._prepare_term_output(group_name, term_name, term_cfg)

                # if scale is set, check if single float or tuple
                if term_cfg.scale is not None:
                    if not isinstance(term_cfg.scale, (float, int, tuple)):
                        raise TypeError(
                            f"Scale for observation term '{term_name}' in group '{group_name}'"
                            f" is not of type float, int or tuple. Received: '{type(term_cfg.scale)}'."
                        )
                    if isinstance(term_cfg.scale, tuple) and len(term_cfg.scale) != obs_dims[1]:
                        raise ValueError(
                            f"Scale for observation term '{term_name}' in group '{group_name}'"
                            f" does not match the dimensions of the observation. Expected: {obs_dims[1]}"
                            f" but received: {len(term_cfg.scale)}."
                        )

                    # cast the scale into torch tensor
                    term_cfg.scale = torch.tensor(term_cfg.scale, dtype=torch.float, device=self._env.device)

                # prepare tensor processors for each observation
                if term_cfg.tensor_processors is not None:
                    # initialize list of tensor processors for term
                    for tensor_processor_cfg in term_cfg.tensor_processors:
                        if not isinstance(tensor_processor_cfg, tensor_processors.TensorProcessorCfg):
                            raise TypeError(
                                f"Tensor processor configuration '{tensor_processor_cfg}' of observation term"
                                f" '{term_name}' is not of"
                                f" required type TensorProcessorCfg, Received: '{type(tensor_processor_cfg)}'"
                            )

                        # construct stateful tensor processors with the observation size
                        if inspect.isclass(tensor_processor_cfg.func):
                            tensor_processor_cfg.func = tensor_processor_cfg.func(
                                cfg=tensor_processor_cfg, data_dim=obs_dims, device=self._env.device
                            )
                            if not isinstance(tensor_processor_cfg.func, tensor_processors.TensorProcessor):
                                raise TypeError(
                                    f"Tensor processor function '{tensor_processor_cfg.func}' for observation term"
                                    f" '{term_name}' is not an instance of 'TensorProcessor'."
                                    f" Received: '{type(tensor_processor_cfg.func)}'."
                                )
                            self._group_obs_class_instances.append(tensor_processor_cfg.func)

                        # check if function is callable
                        if not callable(tensor_processor_cfg.func):
                            raise AttributeError(
                                f"Tensor processor '{tensor_processor_cfg}' of observation term '{term_name}'"
                                " is not callable."
                                f" Received: {tensor_processor_cfg.func}"
                            )

                        # TODO(jichuanh): improvement can be made in two ways:
                        #                 1. checks specific to a tensor processor can be done in its class
                        #                 2. general param vs function matching check can be a common utility
                        # check if term's arguments are matched by params
                        term_params = list(tensor_processor_cfg.params.keys())
                        args = inspect.signature(tensor_processor_cfg.func).parameters
                        args_with_defaults = [arg for arg in args if args[arg].default is not inspect.Parameter.empty]
                        args_without_defaults = [arg for arg in args if args[arg].default is inspect.Parameter.empty]
                        args = args_without_defaults + args_with_defaults
                        # ignore first two arguments for env and env_ids
                        # Think: Check for cases when kwargs are set inside the function?
                        if len(args) > 1:
                            if set(args[1:]) != set(term_params + args_with_defaults):
                                raise ValueError(
                                    f"Tensor processor '{tensor_processor_cfg}' of observation term '{term_name}'"
                                    f" expects mandatory parameters: {args_without_defaults[1:]}"
                                    f" and optional parameters: {args_with_defaults}, but received: {term_params}."
                                )

                # prepare noise model classes
                if term_cfg.noise is not None and isinstance(term_cfg.noise, noise.NoiseModelCfg):
                    term_cfg.noise.func = instantiate(
                        term_cfg.noise, num_envs=self._env.num_envs, device=self._env.device
                    )
                    # verify the instance is the correct type
                    if not isinstance(term_cfg.noise.func, noise.NoiseModel):
                        raise TypeError(
                            f"Noise model for observation term '{term_name}' is not an instance of 'NoiseModel'."
                            f" Received: '{type(term_cfg.noise.func)}'."
                        )
                    self._group_obs_class_instances.append(term_cfg.noise.func)

                if term_cfg.delay_max_lag > 0:
                    group_entry_delay_buffer[term_name] = DelayBuffer(
                        term_cfg.delay_max_lag,
                        self.num_envs,
                        self.device,
                        min_lag=term_cfg.delay_min_lag,
                        hold_prob=term_cfg.delay_hold_prob,
                    )

                # one row per history sample, for the layout built on first access
                self._group_obs_term_sample_shape[group_name].append((max(term_cfg.history_length, 1), *obs_dims[1:]))
                # create history buffers and calculate history term dimensions
                if term_cfg.history_length > 0:
                    group_entry_history_buffer[term_name] = CircularBuffer(
                        max_len=term_cfg.history_length,
                        batch_size=self._env.num_envs,
                        device=self._env.device,
                        stack_dim=1 if len(obs_dims) > 1 else None,
                    )
                    old_dims = list(obs_dims)
                    old_dims.insert(1, term_cfg.history_length)
                    obs_dims = tuple(old_dims)
                    if term_cfg.flatten_history_dim:
                        # Cast to ``int`` so the dim is a plain Python int rather than ``np.int64``;
                        # otherwise the tuple would render as ``(np.int64(N),)`` in __str__.
                        obs_dims = (obs_dims[0], int(np.prod(obs_dims[1:])))

                self._group_obs_term_dim[group_name].append(obs_dims[1:])

                # add term in a separate list if term is a class
                if isinstance(term_cfg.func, ManagerTermBase):
                    self._group_obs_class_term_cfgs[group_name].append(term_cfg)
                    # call reset (in-case above call to get obs dims changed the state)
                    term_cfg.func.reset()
            # time-major output joins terms per history index, so all terms must share the direction
            directions = {cfg.history_newest_first for cfg in self._group_obs_term_cfgs[group_name]}
            if self._group_obs_time_major[group_name] and len(directions) > 1:
                raise ValueError(
                    f"Observation group '{group_name}' uses history_order='time' but its terms mix"
                    " history_newest_first values. Set history_newest_first on the group instead."
                )
            # add history buffers for each group
            self._group_obs_term_delay_buffer[group_name] = group_entry_delay_buffer
            self._group_obs_term_history_buffer[group_name] = group_entry_history_buffer
