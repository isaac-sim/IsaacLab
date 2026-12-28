# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the MDP2 velocity tasks."""

import warp as wp
from isaaclab_experimental.mdp2 import Term


@wp.func
def _passed(
    world: int, root_link_pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f), distance: float
) -> bool:
    return wp.transform_get_translation(root_link_pose_w[world])[0] - env_origins[world][0] > distance


passed = Term(
    torch=lambda root_link_pose_w, env_origins, *, distance: root_link_pose_w[:, 0] - env_origins[:, 0] > distance,
    warp=_passed,
)
"""Whether the root is more than ``distance`` along +x from its environment origin."""
