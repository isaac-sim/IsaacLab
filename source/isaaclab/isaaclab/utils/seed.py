# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
import warp as wp

from .module import preserve_attribute


def configure_seed(seed: int | None, torch_deterministic: bool = False) -> int:
    """Set seed across all random number generators (torch, numpy, random, warp).

    Args:
        seed: The random seed value. If None, generates a random seed.
        torch_deterministic: Whether to enable PyTorch deterministic algorithms. ``False`` leaves PyTorch's
            settings as they are, so seeding an environment never undoes a mode its launcher enabled.

    Returns:
        The seed value that was set.
    """
    if seed is None or seed == -1:
        seed = 42 if torch_deterministic else random.randint(0, 10000)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wp.rand_init(seed)

    if torch_deterministic:
        # refer to https://docs.nvidia.com/cuda/cublas/index.html#cublasApi_reproducibility
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

    return seed


@contextmanager
def preserve_torch_determinism() -> Iterator[None]:
    """Restore the PyTorch settings that :func:`configure_seed` enables, for a run inside the caller's process.

    Covers the deterministic-algorithm mode, including its warn-only flag, and the cuDNN determinism flags.
    """
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with (
        preserve_attribute(torch.backends.cudnn, "deterministic"),
        preserve_attribute(torch.backends.cudnn, "benchmark"),
    ):
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
