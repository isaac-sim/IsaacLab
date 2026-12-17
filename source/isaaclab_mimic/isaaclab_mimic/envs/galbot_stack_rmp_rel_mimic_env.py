# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from .franka_stack_ik_rel_mimic_env import FrankaCubeStackIKRelMimicEnv
from .galbot_stack_ik_rel_mimic_env import IKGalbotCubeStackRelMimicEnv


class RmpFlowGalbotCubeStackRelMimicEnv(FrankaCubeStackIKRelMimicEnv):
    """
    Isaac Lab Mimic environment wrapper class for Galbot Cube Stack RmpFlow Rel env.
    """

    get_object_poses = IKGalbotCubeStackRelMimicEnv.get_object_poses
