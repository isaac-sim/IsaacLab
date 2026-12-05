# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""World-model services for Isaac Lab, and the protocol their clients share.

A service runs a world model in its own process and environment, so Isaac Lab does not install the model's framework.
:mod:`.service` serves any model that provides :class:`~.service.ServedModel`; :mod:`.cosmos3` is one.
"""
