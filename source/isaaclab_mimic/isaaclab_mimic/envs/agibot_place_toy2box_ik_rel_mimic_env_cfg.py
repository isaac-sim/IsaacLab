# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from isaaclab_ov.sim.schemas import PhysxArticulationCfg

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.place.config.agibot.place_toy2box_ik_rel_env_cfg import (
    IKRelAgibotPlaceToy2BoxEnvCfg,
)


@configclass
class IKAgibotPlaceToy2BoxMimicEnvCfg(IKRelAgibotPlaceToy2BoxEnvCfg, MimicEnvCfg):
    """Generate toy-to-box demonstrations with the right arm and relative differential IK."""

    class_type: type | str = "{DIR}.agibot_place_toy2box_ik_rel_mimic_env:IKAgibotPlaceToy2BoxMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        # Resolve finger contacts at a smaller timestep without changing the control period.
        self.decimation *= 2
        self.sim.dt /= 2
        self.sim.render_interval *= 2
        for props in self.scene.robot.spawn.articulation_props:
            if isinstance(props, PhysxArticulationCfg):
                props.solver_position_iteration_count = 48
                props.solver_velocity_iteration_count = 4

        # Maintain contact on the truck during the transfer to the box.
        self.actions.gripper_action.close_command_expr = {"right_hand_joint1": 0.24, "right_.*_Support_Joint": 0.24}
        self.actions.arm_action.clip = {"pos_.*": (-0.025, 0.025), "rot_.*": (-0.12, 0.12)}
        self.actions.arm_action.controller = replace(
            self.actions.arm_action.controller,
            orientation_weight=0.15,
            joint_limit_avoidance_gain=0.06,
        )

        self.datagen_config.name = "demo_src_place_toy2box_task_D0"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = True
        self.datagen_config.generation_select_src_per_arm = True
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True

        # Complete the initial lift relative to the truck before moving into the box frame.
        self.subtask_configs["agibot"] = [
            SubTaskConfig(
                object_ref=object_name,
                subtask_term_signal=signal,
                subtask_term_offset_range=offset,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.001,
                num_interpolation_steps=25,
            )
            for object_name, signal, offset in (("toy_truck", "grasp", (40, 50)), ("box", None, (0, 0)))
        ]
