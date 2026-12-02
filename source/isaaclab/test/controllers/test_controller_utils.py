# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for loading TorchScript controller policies (no simulator)."""

import pytest
import torch

from isaaclab.utils.io.torchscript import load_torchscript_model

pytestmark = pytest.mark.pr


class _Policy(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x


def test_load_torchscript_model(tmp_path):
    """A saved TorchScript policy loads in eval mode and runs; invalid files fail with the path in the error."""
    model_path = tmp_path / "policy.pt"
    torch.jit.save(torch.jit.script(_Policy().train()), str(model_path))

    model = load_torchscript_model(str(model_path), device="cpu")

    assert model.training is False
    torch.testing.assert_close(model(torch.ones(2)), torch.full((2,), 2.0))

    bad_path = tmp_path / "bad.pt"
    bad_path.write_bytes(b"invalid torchscript content")
    with pytest.raises(RuntimeError, match="Failed to load TorchScript model") as exc_info:
        load_torchscript_model(str(bad_path))
    assert str(bad_path) in str(exc_info.value)
