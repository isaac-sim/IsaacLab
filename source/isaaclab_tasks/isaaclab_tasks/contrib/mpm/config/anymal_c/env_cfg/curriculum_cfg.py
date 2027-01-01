# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp


@configclass
class CurriculumCfg:
    """The robots move to harder or easier terrain by how far they walk, as in the rigid rough task."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
