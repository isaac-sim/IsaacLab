# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NumPy conversions for the OpenPI MessagePack protocol."""

import numpy as np


def pack_array(value):
    """Encode NumPy arrays/scalars in openpi's MessagePack wire format."""
    if isinstance(value, np.ndarray):
        return {b"__ndarray__": True, b"data": value.tobytes(), b"dtype": value.dtype.str, b"shape": value.shape}
    if isinstance(value, np.generic):
        return {b"__npgeneric__": True, b"data": value.item(), b"dtype": value.dtype.str}
    raise TypeError(f"Cannot encode {type(value).__name__} in the policy request.")


def unpack_array(value: dict):
    """Decode NumPy arrays/scalars from openpi's MessagePack wire format."""
    if b"__ndarray__" not in value and b"__npgeneric__" not in value:
        return value

    dtype = np.dtype(value[b"dtype"])
    # Object arrays would interpret bytes from the policy server as Python object pointers.
    if dtype.hasobject:
        raise ValueError("OpenPI policy messages cannot contain object dtypes.")

    if b"__ndarray__" in value:
        return np.ndarray(buffer=value[b"data"], dtype=dtype, shape=value[b"shape"])
    return dtype.type(value[b"data"])
