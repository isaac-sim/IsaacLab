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
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum
from typing import Any

from .array import TENSOR_TYPE_CONVERSIONS, TENSOR_TYPES
from .string import ResolvableString, callable_to_string, string_to_slice

"""
Dictionary <-> Class operations.
"""


_PLAIN_VALUES = (str, int, float, bool, bytes, type(None))
_ARRAY_TYPES = tuple(TENSOR_TYPES.values())


def _is_sequence(value: Any) -> bool:
    """Only rebuild lists and plain tuples. Named tuples have their own constructor and fields."""
    return isinstance(value, list) or type(value) is tuple


def class_to_dict(obj: object) -> dict[Any, Any]:
    """Convert an object into a dictionary recursively.

    Lists and tuples encode their elements just like object fields. Named callables become import paths.
    Nested callable objects keep their fields and a type tag so they can update an existing instance.
    Arrays and byte payloads retain their original values.

    Note:
        Ignores string keys starting with "__".
        Non-string dictionary keys are preserved.

    Args:
        obj: An instance of a class to convert.

    Returns:
        Converted dictionary mapping.
    """

    def encode(value):
        if type(value) in _PLAIN_VALUES:
            return value
        if isinstance(value, ResolvableString):
            return str(value)
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, _ARRAY_TYPES):
            return value
        if _is_sequence(value):
            return type(value)([encode(item) for item in value])
        if value is not obj and callable(value) and hasattr(value, "__name__"):
            return callable_to_string(value)
        if isinstance(value, Mapping):
            members = value
        elif hasattr(value, "__dict__"):
            members = vars(value)
        else:
            return value
        data = {k: encode(v) for k, v in members.items() if not (isinstance(k, str) and k.startswith("__"))}
        if value is not obj and callable(value):
            data["_type"] = callable_to_string(type(value))
        return data

    return encode(obj)


def update_class_from_dict(obj, data: dict[str, Any], _ns: str = "") -> None:
    """Reads a dictionary and sets object variables recursively.

    This function performs in-place update of the class member attributes.
    Lists and tuples containing mappings are merged element by element, preserving existing nested
    objects and the destination list or tuple type. Other elements are replaced. Such sequences
    must match the existing length; sequences without mappings may replace a different-length value.
    Iterators are consumed once. Arrays and byte payloads replace the entire value.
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
        path = f"{_ns}/{key}"
        present = key in obj if isinstance(obj, dict) else isinstance(key, str) and hasattr(obj, key)
        if not present:
            raise KeyError(f"[Config]: Key not found under namespace: {path}.")
        current = obj[key] if isinstance(obj, dict) else getattr(obj, key)
        updated = _update_member(current, value, path)
        if updated is current:
            continue
        if isinstance(obj, dict):
            obj[key] = updated
        else:
            setattr(obj, key, updated)


def _contains_mapping(items: list | tuple) -> bool:
    """A nested mapping needs an existing destination at every enclosing index."""
    return any(isinstance(item, Mapping) or (_is_sequence(item) and _contains_mapping(item)) for item in items)


def _update_member(current: Any, value: Any, path: str) -> Any:
    """Apply the same conversion to a field, mapping entry or sequence element."""
    if type(value) in _PLAIN_VALUES and type(current) in _PLAIN_VALUES:
        return value
    if isinstance(value, Mapping):
        return _update_mapping_member(current, value, path)
    if isinstance(value, Iterator):
        value = list(value)
    if _is_sequence(value):
        # Mappings patch existing members. Flat sequences are replacement values and can change length.
        sequence = _is_sequence(current)
        aligned = sequence and len(current) == len(value)
        if not aligned and _contains_mapping(value):
            raise ValueError(f"[Config]: Cannot merge sequence of length {len(value)} under namespace: {path}.")
        if aligned and any(
            isinstance(new, Mapping) or _is_sequence(new) or callable(old) for old, new in zip(current, value)
        ):
            items = [_update_member(old, new, f"{path}/{i}") for i, (old, new) in enumerate(zip(current, value))]
            if isinstance(current, list):
                current[:] = items
                return current
            return tuple(items)
        if sequence:
            enum_types = {type(item) for item in current if isinstance(item, Enum)}
            if len(enum_types) == 1:
                enum_type = enum_types.pop()
                value = [item if isinstance(item, Enum) else enum_type(item) for item in value]
        return tuple(value) if type(current) is tuple else value
    if callable(current):
        if isinstance(value, str):
            return value if isinstance(value, ResolvableString) else ResolvableString(value)
        if not callable(value):
            raise ValueError(f"[Config]: Expected callable or callable-string at {path}, got {type(value)}.")
    if isinstance(current, Enum) and value is not None:
        return type(current)(value)
    return value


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


def _update_mapping_member(obj: Any, data: Mapping[str, Any], _ns: str) -> Any:
    """Update a member from a mapping and return it; frozen dataclasses are rebuilt instead of mutated."""
    # class_to_dict tags a callable instance with its type, which must still be the instance's.
    if "_type" in data and callable(obj) and not hasattr(obj, "__name__"):
        expected = callable_to_string(type(obj))
        if data["_type"] != expected:
            raise ValueError(
                f"[Config]: Incorrect _type under namespace: {_ns}. Expected: {expected}, Received: {data['_type']}."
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
