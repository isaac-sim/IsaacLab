# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for compute-device selection utilities."""

import sys
from types import SimpleNamespace

import pytest

from isaaclab.utils.device import set_cuda_device


@pytest.mark.parametrize(
    "device,warp_device", [("cuda:2", "cuda:2"), (3, "cuda:3")], ids=["string", "integer-normalized-for-warp"]
)
def test_set_cuda_device_sets_torch_before_warp(monkeypatch, device, warp_device):
    """Setting a CUDA device must update PyTorch before Warp, with Warp given a CUDA alias."""
    calls = []
    torch = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda device: calls.append(("torch", device))))
    warp = SimpleNamespace(set_device=lambda device: calls.append(("warp", device)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "warp", warp)

    set_cuda_device(device)

    assert calls == [("torch", device), ("warp", warp_device)]
