# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from isaaclab.utils.seed import configure_seed

pytestmark = pytest.mark.unit


def test_plain_seeding_keeps_requested_determinism(monkeypatch):
    """Seeding without a determinism request, as every environment init does, leaves an enabled mode on."""
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        configure_seed(0, torch_deterministic=True)
        configure_seed(1)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(deterministic)
