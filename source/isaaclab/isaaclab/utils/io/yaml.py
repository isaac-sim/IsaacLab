# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for file I/O with yaml."""

import os

import torch
import yaml

from .. import to_dict


class _Dumper(yaml.Dumper):
    """Writes tensors, such as reset states given as tensors, as their shape and dtype, and slices, such as the
    default index selections of :class:`~isaaclab.managers.SceneEntityCfg`, as ``"slice(start,stop,step)"`` strings
    rather than pickled, since :func:`load_yaml` does not read pickled objects back."""


_Dumper.add_multi_representer(
    torch.Tensor,
    lambda dumper, tensor: dumper.represent_str(f"tensor(shape={list(tensor.shape)}, dtype={tensor.dtype})"),
)
# same format as :func:`~isaaclab.utils.dict.replace_slices_with_strings`, which
# :func:`~isaaclab.utils.dict.replace_strings_with_slices` turns back into slices
_Dumper.add_representer(
    slice, lambda dumper, value: dumper.represent_str(f"slice({value.start},{value.stop},{value.step})")
)


def load_yaml(filename: str) -> dict:
    """Loads a UTF-8 or BOM-marked UTF-16 YAML file, independently of the system encoding.

    Args:
        filename: The path to the YAML file.

    Raises:
        FileNotFoundError: When the specified file does not exist.

    Returns:
        The data read from the input file.
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")
    with open(filename, "rb") as f:
        data = yaml.full_load(f)
    return data


def dump_yaml(filename: str, data: dict | object, sort_keys: bool = False):
    """Saves data into a UTF-8 encoded YAML file safely.

    Note:
        The function creates any missing directory along the file's path. Tensors are written as their shape and
        dtype, and slices as ``"slice(start,stop,step)"`` strings.

    Args:
        filename: The path to save the file at.
        data: The data to save either a dictionary or class object.
        sort_keys: Whether to sort the keys in the output file. Defaults to False.
    """
    # check ending
    if not filename.lower().endswith((".yaml", ".yml")):
        filename += ".yaml"
    # create directory
    directory = os.path.dirname(filename)
    if directory:
        os.makedirs(directory, exist_ok=True)
    # convert data into dictionary
    if not isinstance(data, dict):
        data = to_dict(data)
    # save data
    with open(filename, "w", encoding="utf-8") as f:
        yaml.dump(data, f, Dumper=_Dumper, default_flow_style=False, sort_keys=sort_keys)
