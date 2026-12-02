# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make the sibling ``teleop_stubs`` helper importable under every pytest import mode.

``--import-mode=importlib`` does not put a test file's directory on ``sys.path``, which a shared
multi-package pytest process needs because several packages have test modules with the same basename.
"""

import sys
from pathlib import Path

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)
