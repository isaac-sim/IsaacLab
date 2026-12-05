# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Sim PhysX configuration of the stack tasks with a surface gripper."""

from isaaclab_isaacsim.physics import PhysxCfg

SURFACE_GRIPPER_PHYSX_CFG = PhysxCfg(
    bounce_threshold_velocity=0.01,
    gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
    gpu_total_aggregate_pairs_capacity=2**21,
    friction_correlation_distance=0.00625,
    # Let object contacts stall position-driven grippers before they tunnel through a grasp.
    solve_articulation_contact_last=True,
)
"""Isaac Sim PhysX configuration of the stack tasks with a surface gripper, which only Isaac Sim implements."""
