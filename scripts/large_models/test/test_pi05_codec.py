# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the NumPy object hook used for OpenPI metadata and action responses."""

import numpy as np
import pytest

from scripts.large_models.pi05_codec import unpack_array


@pytest.mark.parametrize("dtype", ["|O", "i4,O"])
def test_reject_object_arrays(dtype):
    # Empty arrays exercise dtype validation without supplying any object pointers.
    with pytest.raises(ValueError, match="object"):
        unpack_array({b"__ndarray__": True, b"dtype": dtype, b"shape": [0], b"data": b""})


def test_reject_object_scalar():
    with pytest.raises(ValueError, match="object"):
        unpack_array({b"__npgeneric__": True, b"dtype": "|O", b"data": 1})


def test_plain_metadata():
    assert unpack_array({"action_space": "absolute_joint_position"}) == {"action_space": "absolute_joint_position"}


def test_numeric_array():
    actions = np.array([[1.0, -0.5]], dtype="<f4")
    decoded = unpack_array({b"__ndarray__": True, b"dtype": "<f4", b"shape": [1, 2], b"data": actions.tobytes()})
    np.testing.assert_array_equal(decoded, actions, strict=True)


def test_numeric_scalar():
    decoded = unpack_array({b"__npgeneric__": True, b"dtype": "<f4", b"data": 0.5})
    assert isinstance(decoded, np.float32)
    assert decoded == 0.5
