# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable test helpers for Isaac Lab environment suites.

This subpackage is installed with ``isaaclab_tasks`` so both in-tree test suites and
external projects can import the shared environment smoke-test helpers without
manipulating ``sys.path`` or vendoring files from ``source/isaaclab_tasks/test``.
"""

from isaaclab.utils.module import lazy_export

lazy_export()
