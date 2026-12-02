# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Match export entrypoints by disabling TorchScript before importing task and environment helpers.

Also puts this directory on ``sys.path`` so the sibling helper modules import under every pytest import
mode, including ``--import-mode=importlib``, which does not add a test file's directory.
"""

import sys
from pathlib import Path

import torch

torch.jit._state.disable()

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)
