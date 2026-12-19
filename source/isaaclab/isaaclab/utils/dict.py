# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module for utilities for working with dictionaries."""

import collections.abc
import copy
import dataclasses
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sized
from enum import Enum
from typing import Any

import torch

from .array import TENSOR_TYPE_CONVERSIONS, TENSOR_TYPES
from .string import ResolvableString, callable_to_string, string_to_slice

"""
Dictionary <-> Class operations.
"""


def _serialize_value(value: Any) -> Any:
    """Serialize a nested attribute or sequence element for :func:`class_to_dict`."""
    # Keep lazy callable references as strings; don't force callable introspection.
    if isinstance(value, ResolvableString):
        return str(value)
    # Enum members carry a ``__dict__`` of internals, so serialize the value they stand for.
    if isinstance(value, Enum):
        return value.value
    # Treat torch tensors specially because ``torch.Tensor.__dict__`` returns an empty dict.
    if isinstance(value, torch.Tensor):
        return value
    # Named callables (functions, classes) serialize as callable reference strings.
    if callable(value) and hasattr(value, "__name__"):
        return callable_to_string(value)
    # A callable instance is dumped as its type and fields.
    if callable(value) and hasattr(value, "__dict__"):
        return {"_type": callable_to_string(type(value)), **class_to_dict(value)}
    # Recurse into lists and tuples before checking __dict__ so sequence subclasses keep their container type.
    if isinstance(value, (list, tuple)):
        if hasattr(value, "_fields"):
            return type(value)(*(_serialize_value(v) for v in value))
        return type(value)([_serialize_value(v) for v in value])
    # Recurse into objects and dictionaries.
    if hasattr(value, "__dict__") or isinstance(value, dict):
        return class_to_dict(value)
    return value


def class_to_dict(obj: object) -> dict[Any, Any]:
    """Convert an object into dictionary recursively.

    Note:
        Ignores string keys starting with "__".
        Non-string dictionary keys are preserved.

    Args:
        obj: An instance of a class to convert.

    Returns:
        Converted dictionary mapping.
    """
    # ResolvableString is a str subclass — serialize as plain str so OmegaConf accepts it.
    if isinstance(obj, ResolvableString):
        return str(obj)
    # Enum members carry a ``__dict__`` of internals, so serialize the value they stand for.
    if isinstance(obj, Enum):
        return obj.value
    # convert object to dictionary
    if isinstance(obj, dict):
        obj_dict = obj
    elif isinstance(obj, torch.Tensor):
        # We have to treat torch tensors specially because `torch.tensor.__dict__` returns an empty
        # dict, which would mean that a torch.tensor would be stored as an empty dict. Instead we
        # want to store it directly as the tensor.
        return obj
    elif hasattr(obj, "__dict__"):
        obj_dict = obj.__dict__
    else:
        return obj

    # convert to dictionary
    data = {}
    for key, value in obj_dict.items():
        # disregard builtin attributes
        if isinstance(key, str) and key.startswith("__"):
            continue
        data[key] = _serialize_value(value)
    return data


def update_class_from_dict(obj, data: dict[str, Any], _ns: str = "") -> None:
    """Reads a dictionary and sets object variables recursively.

    This function performs in-place update of the class member attributes.
    Sequences containing mappings are merged element by element, preserving existing nested
    objects and the destination list or tuple type. Other elements are replaced. Such sequences
    must match the existing length; sequences without mappings may replace a different-length value.
    Frozen dataclass members cannot be updated in place, so they are rebuilt with :func:`dataclasses.replace`.
    Scalar replacements are not checked against the stored value's type or field annotations.
    For configclasses, enforce domain constraints in ``validate_config`` hooks and call ``validate``
    after updating; annotations are not validated automatically.

    Args:
        obj: An instance of a class to update.
        data: Input dictionary to update from.
        _ns: Namespace of the current object. This is useful for nested configuration
            classes or dictionaries. Defaults to "".

    Raises:
        TypeError: When input is not a dictionary.
        ValueError: When a sequence cannot be merged, a callable replacement is invalid,
            or an enum value is invalid.
        KeyError: When dictionary has a key that does not exist in the default config type.
    """
    for key, value in data.items():
        # key_ns is the full namespace of the key
        key_ns = f"{_ns}/{key}"

        # -- A) if key is present in the object ------------------------------------
        present = key in obj if isinstance(obj, dict) else isinstance(key, str) and hasattr(obj, key)
        if present:
            obj_mem = obj[key] if isinstance(obj, dict) else getattr(obj, key)

            # -- 1) nested mapping → recurse ---------------------------
            if isinstance(value, Mapping):
                value = _update_mapping_member(obj_mem, value, _ns=key_ns)
                if value is obj_mem:
                    continue

            # -- 2) iterable (list / tuple / etc.) ---------------------
            elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
                value = _update_iterable_member(obj_mem, value, _ns=key_ns)
                if value is obj_mem:
                    continue

            # -- 3) callable attribute → keep string lazily resolvable --------------
            elif callable(obj_mem):
                if isinstance(value, str):
                    if not isinstance(value, ResolvableString):
                        value = ResolvableString(value)
                elif not callable(value):
                    raise ValueError(
                        f"[Config]: Incorrect type under namespace: {key_ns}."
                        f" Expected callable or callable-string, Received: {type(value)}."
                    )

            # -- 3b) enum attribute → rebuild the member from its value ------------
            elif isinstance(obj_mem, Enum) and value is not None:
                # class_to_dict serializes members as their value, so restore the member here
                value = type(obj_mem)(value)

            # -- 4) final assignment ---------------------------------
            if isinstance(obj, dict):
                obj[key] = value
            else:
                setattr(obj, key, value)

        # -- B) if key is not present ------------------------------------
        else:
            raise KeyError(f"[Config]: Key not found under namespace: {key_ns}.")


# Keep callable identity unchanged for existing serialized configuration references.
to_dict = class_to_dict
update_from_dict = update_class_from_dict


"""
Dictionary <-> Hashable operations.
"""


def dict_to_md5_hash(data: object) -> str:
    """Convert a dictionary into a hashable key using MD5 hash.

    Args:
        data: Input dictionary or configuration object to convert.

    Returns:
        A string object of double length containing only hexadecimal digits.
    """
    if not isinstance(data, dict):
        data = class_to_dict(data)
    return hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()


"""
Dictionary operations.
"""


def convert_dict_to_backend(
    data: dict, backend: str = "numpy", array_types: Iterable[str] = ("numpy", "torch", "warp")
) -> dict:
    """Convert all arrays or tensors in a dictionary to a given backend.

    This function iterates over the dictionary, converts all arrays or tensors with the given types to
    the desired backend, and stores them in a new dictionary. It also works with nested dictionaries.

    Currently supported backends are "numpy", "torch", and "warp".

    Note:
        This function only converts arrays or tensors. Other types of data are left unchanged. Mutable types
        (e.g. lists) are referenced by the new dictionary, so they are not copied.

    Args:
        data: An input dict containing array or tensor data as values.
        backend: The backend ("numpy", "torch", "warp") to which arrays in this dict should be converted.
            Defaults to "numpy".
        array_types: A list containing the types of arrays that should be converted to
            the desired backend. Defaults to ("numpy", "torch", "warp").

    Raises:
        ValueError: If the specified ``backend`` or ``array_types`` are unknown, i.e. not in the list of supported
            backends ("numpy", "torch", "warp").

    Returns:
        The updated dict with the data converted to the desired backend.
    """
    # THINK: Should we also support converting to a specific device, e.g. "cuda:0"?
    # Check the backend is valid.
    if backend not in TENSOR_TYPE_CONVERSIONS:
        raise ValueError(f"Unknown backend '{backend}'. Supported backends are 'numpy', 'torch', and 'warp'.")
    # Define the conversion functions for each backend.
    tensor_type_conversions = TENSOR_TYPE_CONVERSIONS[backend]

    # Materialize the selection once so nested dictionaries can reuse it.
    array_types = tuple(array_types)
    # Parse the array types and convert them to the corresponding types: "numpy" -> np.ndarray, etc.
    parsed_types = []
    for t in array_types:
        # Check type is valid.
        if t not in TENSOR_TYPES:
            raise ValueError(f"Unknown array type: '{t}'. Supported array types are 'numpy', 'torch', and 'warp'.")
        # Exclude types that match the backend, since we do not need to convert these.
        if t == backend:
            continue
        # Convert the string types to the corresponding types.
        parsed_types.append(TENSOR_TYPES[t])

    # Convert the data to the desired backend.
    output_dict = {}
    for key, value in data.items():
        # Obtain the data type of the current value.
        data_type = type(value)
        # -- arrays
        if data_type in parsed_types:
            # check if we have a known conversion.
            if data_type not in tensor_type_conversions:
                raise ValueError(f"No registered conversion for data type: {data_type} to {backend}!")
            # convert the data to the desired backend.
            output_dict[key] = tensor_type_conversions[data_type](value)
        # -- nested dictionaries
        elif isinstance(value, dict):
            output_dict[key] = convert_dict_to_backend(value, backend=backend, array_types=array_types)
        # -- everything else
        else:
            output_dict[key] = value

    return output_dict


def update_dict(orig_dict: dict, new_dict: collections.abc.Mapping) -> dict:
    """Updates existing dictionary with values from a new dictionary.

    This function mimics dict.update() and recursively merges nested mappings.
    A mapping replaces an existing non-mapping value.

    Args:
        orig_dict: The original dictionary to insert items to.
        new_dict: The new dictionary to insert items from.

    Returns:
        The updated dictionary.
    """
    for keyname, value in new_dict.items():
        if isinstance(value, collections.abc.Mapping):
            current = orig_dict.get(keyname)
            if not isinstance(current, collections.abc.MutableMapping):
                current = dict(current) if isinstance(current, collections.abc.Mapping) else {}
            orig_dict[keyname] = update_dict(current, value)
        else:
            orig_dict[keyname] = value
    return orig_dict


def replace_slices_with_strings(data: dict) -> dict:
    """Replace slice objects with their string representations in a dictionary.

    Args:
        data: The dictionary to process.

    Returns:
        The dictionary with slice objects replaced by their string representations.
    """
    if isinstance(data, dict):
        return {k: replace_slices_with_strings(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [replace_slices_with_strings(v) for v in data]
    elif type(data) is tuple:
        return tuple(replace_slices_with_strings(v) for v in data)
    elif isinstance(data, slice):
        return f"slice({data.start},{data.stop},{data.step})"
    else:
        return data


def replace_strings_with_slices(data: dict) -> dict:
    """Replace string representations of slices with slice objects in a dictionary.

    Args:
        data: The dictionary to process.

    Returns:
        The dictionary with string representations of slices replaced by slice objects.
    """
    if isinstance(data, dict):
        return {k: replace_strings_with_slices(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [replace_strings_with_slices(v) for v in data]
    elif type(data) is tuple:
        return tuple(replace_strings_with_slices(v) for v in data)
    elif isinstance(data, str) and data.startswith("slice("):
        return string_to_slice(data)
    else:
        return data


def print_dict(val, nesting: int = -4, start: bool = True):
    """Outputs a nested dictionary."""
    if isinstance(val, dict):
        if not start:
            print("")
        nesting += 4
        for k in val:
            print(nesting * " ", end="")
            print(k, end=": ")
            print_dict(val[k], nesting, start=False)
    else:
        # deal with functions in print statements
        if callable(val):
            print(callable_to_string(val))
        else:
            print(val)


def _snapshot_and_has_mapping(value: Iterable[Any]) -> tuple[Any, bool]:
    """Snapshot one-shot iterators and check whether a sequence contains any nested mapping."""
    if isinstance(value, torch.Tensor):
        return value, False
    if isinstance(value, Iterator):
        value = list(value)
    has_mapping = False
    rebuilt: list[Any] | None = None
    for idx, el in enumerate(value):
        if isinstance(el, Mapping):
            has_mapping = True
        elif isinstance(el, (list, tuple, Iterator)):
            snap, sub_has = _snapshot_and_has_mapping(el)
            if snap is not el:
                if rebuilt is None:
                    rebuilt = list(value)
                rebuilt[idx] = snap
            if sub_has:
                has_mapping = True
    if rebuilt is not None:
        value = tuple(rebuilt) if isinstance(value, tuple) else rebuilt
    return value, has_mapping


def _update_iterable_member(obj_mem: Any, value: Iterable[Any], _ns: str) -> Any:
    """Update a sequence member, recursively merging nested mappings and sequences into existing objects."""
    value, has_mapping = _snapshot_and_has_mapping(value)
    if not has_mapping:
        # class_to_dict serialized enum members as their values, so rebuild them
        # from the member type the existing container holds.
        if isinstance(obj_mem, Iterable) and not isinstance(obj_mem, (str, bytes, torch.Tensor)):
            enum_types = {type(el) for el in obj_mem if isinstance(el, Enum)}
            if len(enum_types) == 1:
                enum_type = enum_types.pop()
                value = [el if isinstance(el, Enum) else enum_type(el) for el in value]
        if hasattr(obj_mem, "_fields"):
            return type(obj_mem)(*value)
        return tuple(value) if isinstance(obj_mem, tuple) else value

    if obj_mem is None:
        raise ValueError(f"[Config]: Cannot merge list under namespace: {_ns} because the existing value is None.")

    if isinstance(obj_mem, Sized) and isinstance(value, Sized) and len(obj_mem) != len(value):
        raise ValueError(
            f"[Config]: Incorrect length under namespace: {_ns}. Expected: {len(obj_mem)}, Received: {len(value)}."
        )

    # Keep nested objects while also applying non-mapping replacements.
    merged_value = list(value)
    for i, item in enumerate(merged_value):
        if isinstance(item, Mapping):
            merged_value[i] = _update_mapping_member(obj_mem[i], item, _ns=f"{_ns}/{i}")
        elif isinstance(item, (list, tuple, Iterator)):
            merged_value[i] = _update_iterable_member(obj_mem[i], item, _ns=f"{_ns}/{i}")
    if isinstance(obj_mem, list):
        obj_mem[:] = merged_value
        return obj_mem
    if hasattr(obj_mem, "_fields"):
        return type(obj_mem)(*merged_value)
    return tuple(merged_value) if isinstance(obj_mem, tuple) else merged_value


def _update_mapping_member(obj: Any, data: Mapping[str, Any], _ns: str) -> Any:
    """Update a member from a mapping and return it; frozen dataclasses are rebuilt instead of mutated."""
    # class_to_dict tags a callable instance with its type, which must still be the instance's.
    if "_type" in data and callable(obj) and not hasattr(obj, "__name__"):
        if data["_type"] != callable_to_string(type(obj)):
            raise ValueError(
                f"[Config]: Incorrect _type under namespace: {_ns}. Expected:"
                f" {callable_to_string(type(obj))}, Received: {data['_type']}."
            )
        data = {name: item for name, item in data.items() if name != "_type"}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and obj.__dataclass_params__.frozen:
        members = {field.name: getattr(obj, field.name) for field in dataclasses.fields(obj) if field.init}
        # the original may be shared, so update copies of the members being changed
        members |= copy.deepcopy({name: member for name, member in members.items() if name in data})
        update_class_from_dict(members, data, _ns=_ns)
        return dataclasses.replace(obj, **members)
    update_class_from_dict(obj, data, _ns=_ns)
    return obj
