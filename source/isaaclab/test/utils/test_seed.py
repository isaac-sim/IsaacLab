# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.seed import configure_seed, preserve_torch_determinism

pytestmark = pytest.mark.unit


def test_plain_seeding_keeps_requested_determinism(monkeypatch):
    """Only an explicit request writes PyTorch's determinism, and the run that made it restores the caller's."""
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    caller = _determinism_state()
    with preserve_torch_determinism():
        configure_seed(0, torch_deterministic=True)
        configure_seed(1)  # an environment seeding itself, as on every init and seeded reset
        assert _determinism_state() == (True, False, True)
    assert _determinism_state() == caller


def _determinism_state() -> tuple[bool, bool, bool]:
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
