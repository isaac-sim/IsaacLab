# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab.utils.datasets import EpisodeData

from isaaclab_mimic.locomanipulation_sdg.data_classes import LocomanipulationSDGInputData
from isaaclab_mimic.locomanipulation_sdg.scene_utils import HasPose, SceneFixture


class LocomanipulationSDGEnv(ManagerBasedRLEnv):
    """An abstract base class that wraps the underlying environment, exposing methods needed for integration with
    locomanipulation replay.

    This class defines the core methods needed to integrate an environment with the locomanipulation SDG pipeline for
    locomanipulation replay.  By implementing these methods for a new environment, the environment can be used with
    the locomanipulation SDG replay function.
    """

    def reset_to_recording(self, episode: EpisodeData) -> None:
        """Restore a single source demo using env-local fixture poses.

        Older manipulation recordings omit both tables. Only the single-environment
        generator can supply those defaults, since resetting physics affects every scene.
        """
        if self.num_envs != 1:
            raise ValueError("Restoring a source demonstration requires a single environment.")
        # Remove this fallback when the source demonstrations include both table states.
        state = episode.get_initial_state()
        rigid_objects = state["rigid_object"].copy()
        for fixture in (self.get_start_fixture(), self.get_end_fixture()):
            name = fixture.entity_name
            if name not in rigid_objects and name in self.scene.rigid_objects:
                table = self.scene.rigid_objects[name]
                rigid_objects[name] = {
                    "root_pose": table.data.default_root_pose.torch,
                    "root_velocity": table.data.default_root_vel.torch,
                }
        self.sim.reset()
        self.reset_to(
            state={**state, "rigid_object": rigid_objects},
            env_ids=torch.tensor([0], device=self.device),
            is_relative=True,
        )

    def load_input_data(self, episode_data: EpisodeData, step: int) -> LocomanipulationSDGInputData:
        raise NotImplementedError

    def build_action_vector(
        self,
        left_hand_pose_target: torch.Tensor,
        right_hand_pose_target: torch.Tensor,
        left_hand_joint_positions_target: torch.Tensor,
        right_hand_joint_positions_target: torch.Tensor,
        base_velocity_target: torch.Tensor,
    ):
        raise NotImplementedError

    def get_base(self) -> HasPose:
        """Get the robot base body."""
        raise NotImplementedError

    def get_left_hand(self) -> HasPose:
        """Get the robot left hand body."""
        raise NotImplementedError

    def get_right_hand(self) -> HasPose:
        """Get the robot right hand body."""
        raise NotImplementedError

    def get_object(self) -> HasPose:
        """Get the target object body."""
        raise NotImplementedError

    def get_start_fixture(self) -> SceneFixture:
        """Get the start fixture body."""
        raise NotImplementedError

    def get_end_fixture(self) -> SceneFixture:
        """Get the end fixture body."""
        raise NotImplementedError

    def get_obstacle_fixtures(self) -> list[SceneFixture]:
        """Get the set of obstacle fixtures."""
        raise NotImplementedError

    def get_background_fixture(self) -> SceneFixture | None:
        """Get the background fixture body."""
        raise NotImplementedError
