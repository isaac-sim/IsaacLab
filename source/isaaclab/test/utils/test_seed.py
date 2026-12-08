# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.seed import configure_seed, preserve_torch_determinism

pytestmark = pytest.mark.unit


def test_seeding_an_environment_keeps_the_determinism_its_run_enabled_until_the_run_returns(monkeypatch):
    """Only an explicit request writes PyTorch's determinism, and the run that made it restores the caller's."""
    cudnn = torch.backends.cudnn
    monkeypatch.setattr(cudnn, "benchmark", True)
    state = lambda: (torch.are_deterministic_algorithms_enabled(), cudnn.benchmark, cudnn.deterministic)  # noqa: E731
    caller = state()
    with preserve_torch_determinism():
        configure_seed(0, torch_deterministic=True)
        configure_seed(1)  # an environment seeding itself, as on every init and seeded reset
        assert state() == (True, False, True)
    assert state() == caller
