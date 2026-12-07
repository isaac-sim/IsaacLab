# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Base class for data generator."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import isaaclab.utils.math as PoseUtils

logger = logging.getLogger(__name__)

from isaaclab.envs import (
    ManagerBasedRLMimicEnv,
    MimicEnvCfg,
    SubTaskConstraintConfig,
    SubTaskConstraintCoordinationScheme,
    SubTaskConstraintType,
)
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils.datasets import EpisodeRecorder

from isaaclab_mimic.datagen.datagen_info import DatagenInfo
from isaaclab_mimic.datagen.selection_strategy import make_selection_strategy
from isaaclab_mimic.datagen.waypoint import MultiWaypoint, Waypoint, WaypointSequence, WaypointTrajectory

from .datagen_info_pool import DataGenInfoPool


@contextlib.asynccontextmanager
async def _optional_lock(lock):
    """Async context manager that acquires the lock only if it is not None."""
    if lock is not None:
        async with lock:
            yield
    else:
        yield


@dataclass
class _Coordination:
    """One source segment and rigid transform shared by a pair for one generation attempt."""

    cfg: SubTaskConstraintConfig
    demo: int | None = None
    transform: torch.Tensor | None = None
    segments: dict[tuple[str, int], slice] | None = None
    synchronous_steps: int = 0


def get_delta_pose_with_scheme(
    src_obj_pose: torch.Tensor, cur_obj_pose: torch.Tensor | None, cfg: SubTaskConstraintConfig
) -> torch.Tensor:
    """Compute the shared source-to-scene transform, including one draw of the configured noise."""
    if cfg.coordination_scheme == SubTaskConstraintCoordinationScheme.TRANSFORM:
        delta = cur_obj_pose @ PoseUtils.pose_inv(src_obj_pose)
    else:
        delta = torch.eye(4, device=src_obj_pose.device, dtype=src_obj_pose.dtype)
        if cfg.coordination_scheme == SubTaskConstraintCoordinationScheme.TRANSLATE:
            delta[:3, 3] = cur_obj_pose[:3, 3] - src_obj_pose[:3, 3]

    pos = cfg.coordination_scheme_pos_noise_scale
    rot = cfg.coordination_scheme_rot_noise_scale
    if pos:
        delta[:3, 3] += PoseUtils.sample_uniform(-pos, pos, (3,), device=delta.device)
    if rot:
        angles = PoseUtils.sample_uniform(-rot, rot, (3,), device=delta.device)
        noise = PoseUtils.matrix_from_quat(PoseUtils.quat_from_euler_xyz(*angles))
        delta[:3, :3] = noise.to(delta.dtype) @ delta[:3, :3]
    return delta


class DataGenerator:
    """The main data generator class that generates new trajectories from source datasets.

    The data generator, inspired by the MimicGen, enables the generation of new datasets based on a
    few human collected source demonstrations.

    The data generator works by parsing demonstrations into object-centric subtask segments, stored in
    :class:`DataGenInfoPool`. It then adapts these subtask segments to new scenes by transforming each
    segment according to the new scene's context, stitching them into a coherent trajectory for a robotic
    end-effector to execute.
    """

    def __init__(
        self,
        env: ManagerBasedRLMimicEnv,
        recorder: EpisodeRecorder,
        src_demo_datagen_info_pool: DataGenInfoPool | None = None,
        dataset_path: str | None = None,
        demo_keys: list[str] | None = None,
    ):
        """
        Args:
            env: environment to use for data generation
            recorder: Episode storage shared with the explicit environment loop.
            src_demo_datagen_info_pool: source demo datagen info pool
            dataset_path: path to hdf5 dataset to use for generation
            demo_keys: list of demonstration keys to use in file. If not provided,
                all demonstration keys will be used.
        """
        self.env = env
        self.recorder = recorder
        self.env_cfg = env.cfg
        assert isinstance(self.env_cfg, MimicEnvCfg)
        self.dataset_path = dataset_path

        # Sanity check on task spec offset ranges - final subtask should not have any offset randomization
        for subtask_configs in self.env_cfg.subtask_configs.values():
            assert subtask_configs[-1].subtask_term_offset_range[0] == 0
            assert subtask_configs[-1].subtask_term_offset_range[1] == 0

        self.demo_keys = demo_keys

        if src_demo_datagen_info_pool is not None:
            self.src_demo_datagen_info_pool = src_demo_datagen_info_pool
        elif dataset_path is not None:
            self.src_demo_datagen_info_pool = DataGenInfoPool(
                env=self.env, env_cfg=self.env_cfg, device=self.env.device
            )
            self.src_demo_datagen_info_pool.load_from_dataset_file(dataset_path, select_demo_keys=self.demo_keys)
        else:
            raise ValueError("Either src_demo_datagen_info_pool or dataset_path must be provided")

    def __repr__(self):
        """Pretty print this object."""
        msg = str(self.__class__.__name__)
        msg += f" (\n\tdataset_path={self.dataset_path}\n\tdemo_keys={self.demo_keys}\n)"
        return msg

    def randomize_subtask_boundaries(self) -> dict[str, np.ndarray]:
        """Apply random offsets to sample subtask boundaries according to the task spec.

        Recall that each demonstration is segmented into a set of subtask segments, and the
        end index (and start index when skillgen is enabled) of each subtask can have a random offset.
        """

        randomized_subtask_boundaries = {}

        for eef_name, subtask_boundaries in self.src_demo_datagen_info_pool.subtask_boundaries.items():
            # Initial subtask start and end indices - shape (N, S, 2)
            subtask_boundaries = np.array(subtask_boundaries)

            # Randomize the start of the first subtask
            low, high = self.env_cfg.subtask_configs[eef_name][0].first_subtask_start_offset_range
            subtask_boundaries[:, 0, 0] += np.random.randint(low, high + 1, size=subtask_boundaries.shape[0])

            # For each subtask, sample all end offsets at once for each demonstration
            # Add them to subtask end indices, and then set them as the start indices of next subtask too
            for i in range(subtask_boundaries.shape[1]):
                # If skillgen is enabled, sample a random start offset to increase demonstration variety.
                if self.env_cfg.datagen_config.use_skillgen:
                    start_offset = np.random.randint(
                        low=self.env_cfg.subtask_configs[eef_name][i].subtask_start_offset_range[0],
                        high=self.env_cfg.subtask_configs[eef_name][i].subtask_start_offset_range[1] + 1,
                        size=subtask_boundaries.shape[0],
                    )
                    subtask_boundaries[:, i, 0] += start_offset
                elif i > 0:
                    # Without skillgen, the start of a subtask is the end of the previous one.
                    subtask_boundaries[:, i, 0] = subtask_boundaries[:, i - 1, 1]

                # Sample end offset for each demonstration
                end_offsets = np.random.randint(
                    low=self.env_cfg.subtask_configs[eef_name][i].subtask_term_offset_range[0],
                    high=self.env_cfg.subtask_configs[eef_name][i].subtask_term_offset_range[1] + 1,
                    size=subtask_boundaries.shape[0],
                )
                subtask_boundaries[:, i, 1] = subtask_boundaries[:, i, 1] + end_offsets

            # Ensure non-empty subtasks
            assert np.all((subtask_boundaries[:, :, 1] - subtask_boundaries[:, :, 0]) > 0), "got empty subtasks!"

            # Ensure subtask indices increase (both starts and ends)
            assert np.all((subtask_boundaries[:, 1:, :] - subtask_boundaries[:, :-1, :]) > 0), (
                "subtask indices do not strictly increase"
            )

            # Ensure subtasks are in order
            subtask_inds_flat = subtask_boundaries.reshape(subtask_boundaries.shape[0], -1)
            assert np.all((subtask_inds_flat[:, 1:] - subtask_inds_flat[:, :-1]) >= 0), "subtask indices not in order"

            randomized_subtask_boundaries[eef_name] = subtask_boundaries

        return randomized_subtask_boundaries

    def select_source_demo(
        self,
        eef_name: str,
        eef_pose: np.ndarray,
        object_pose: np.ndarray,
        src_demo_current_subtask_boundaries: np.ndarray,
        subtask_object_name: str,
        selection_strategy_name: str,
        selection_strategy_kwargs: dict | None = None,
    ) -> int:
        """Helper method to run source subtask segment selection.

        Args:
            eef_name: name of end effector
            eef_pose: current end effector pose
            object_pose: current object pose for this subtask
            src_demo_current_subtask_boundaries: start and end indices for subtask segment
                in source demonstrations of shape (N, 2)
            subtask_object_name: name of reference object for this subtask
            selection_strategy_name: name of selection strategy
            selection_strategy_kwargs: extra kwargs for running selection strategy

        Returns:
            The selected source demo index
        """
        if subtask_object_name is None:
            # no reference object - only random selection is supported
            assert selection_strategy_name == "random", selection_strategy_name

        # We need to collect the datagen info objects over the timesteps for the subtask segment in each source
        # demo, so that it can be used by the selection strategy.
        src_subtask_datagen_infos = []
        for i in range(len(self.src_demo_datagen_info_pool.datagen_infos)):
            # Datagen info over all timesteps of the src trajectory
            src_ep_datagen_info = self.src_demo_datagen_info_pool.datagen_infos[i]

            # Time indices for subtask
            subtask_start_ind = src_demo_current_subtask_boundaries[i][0]
            subtask_end_ind = src_demo_current_subtask_boundaries[i][1]

            # Get subtask segment using indices
            src_subtask_datagen_infos.append(
                DatagenInfo(
                    eef_pose=src_ep_datagen_info.eef_pose[eef_name][subtask_start_ind:subtask_end_ind],
                    # Only include object pose for relevant object in subtask
                    object_poses=(
                        {
                            subtask_object_name: src_ep_datagen_info.object_poses[subtask_object_name][
                                subtask_start_ind:subtask_end_ind
                            ]
                        }
                        if (subtask_object_name is not None)
                        else None
                    ),
                    # Subtask termination signal is unused
                    subtask_term_signals=None,
                    target_eef_pose=src_ep_datagen_info.target_eef_pose[eef_name][subtask_start_ind:subtask_end_ind],
                    gripper_action=src_ep_datagen_info.gripper_action[eef_name][subtask_start_ind:subtask_end_ind],
                )
            )

        # Make selection strategy object
        selection_strategy_obj = make_selection_strategy(selection_strategy_name)

        # Run selection
        if selection_strategy_kwargs is None:
            selection_strategy_kwargs = dict()
        selected_src_demo_ind = selection_strategy_obj.select_source_demo(
            eef_pose=eef_pose,
            object_pose=object_pose,
            src_subtask_datagen_infos=src_subtask_datagen_infos,
            **selection_strategy_kwargs,
        )

        return selected_src_demo_ind

    def generate_eef_subtask_trajectory(
        self,
        env_id: int,
        eef_name: str,
        subtask_ind: int,
        all_randomized_subtask_boundaries: dict,
        coordination: _Coordination | None,
        selected_src_demo_inds: dict,
    ) -> WaypointTrajectory:
        """Build a transformed waypoint trajectory for a single subtask of an end-effector.

        This method selects a source demonstration segment for the specified subtask,
        slices the corresponding EEF poses/targets/gripper actions using the randomized
        subtask boundaries, optionally prepends the first robot EEF pose (to interpolate
        from the robot pose instead of the first target), applies an object/coordination
        based transform to the pose sequence, and returns the result as a `WaypointTrajectory`.

        Args:
            env_id: Environment index used to query current robot/object poses.
            eef_name: End-effector key whose subtask trajectory is being generated.
            subtask_ind: Index of the subtask within `subtask_configs[eef_name]`.
            all_randomized_subtask_boundaries: For each EEF, an array of per-demo
                randomized (start, end) indices for every subtask.
            coordination: Shared source and transform for a coordinated pair, if any.
            selected_src_demo_inds: Per-EEF mapping for the currently selected source demo index
                (may be reused across arms if configured).

        Returns:
            WaypointTrajectory: The transformed trajectory for the selected subtask segment.
        """
        key = (eef_name, subtask_ind)
        subtask = self.env_cfg.subtask_configs[eef_name][subtask_ind]
        datagen = self.env_cfg.datagen_config
        is_first_subtask = subtask_ind == 0
        obj = subtask.object_ref
        needs_object = obj and (coordination is None or coordination.demo is None)
        object_poses = self.env.get_object_poses(env_ids=[env_id]) if needs_object else {}
        demo = selected_src_demo_inds[eef_name]
        if coordination is not None and coordination.demo is not None:
            demo = coordination.demo
        elif demo is None or (datagen.generation_select_src_per_arm and datagen.generation_select_src_per_subtask):
            demo = self.select_source_demo(
                eef_name=eef_name,
                eef_pose=self.env.get_robot_eef_pose(env_ids=[env_id], eef_name=eef_name)[0],
                object_pose=object_poses[obj][0] if obj else None,
                src_demo_current_subtask_boundaries=all_randomized_subtask_boundaries[eef_name][:, subtask_ind],
                subtask_object_name=subtask.object_ref,
                selection_strategy_name=subtask.selection_strategy,
                selection_strategy_kwargs=subtask.selection_strategy_kwargs,
            )
            if not datagen.generation_select_src_per_arm:
                selected_src_demo_inds.update(dict.fromkeys(self.env_cfg.subtask_configs, demo))
        selected_src_demo_inds[eef_name] = demo
        source = self.src_demo_datagen_info_pool.datagen_infos[demo]
        if coordination is None:
            segment = slice(*all_randomized_subtask_boundaries[eef_name][demo, subtask_ind])
        else:
            if coordination.demo is None:
                # Keep both slices fixed even if the demonstration pool grows while the other arm approaches.
                coordination.demo = demo
                coordination.segments = {
                    (name, index): slice(*all_randomized_subtask_boundaries[name][demo, index])
                    for name, index in coordination.cfg.eef_subtask_constraint_tuple
                }
                coordination.synchronous_steps = min(s.stop - s.start for s in coordination.segments.values())
            segment = coordination.segments[key]

        src_subtask_target_poses = source.target_eef_pose[eef_name][segment]
        src_subtask_gripper_actions = source.gripper_action[eef_name][segment]

        if is_first_subtask or datagen.generation_transform_first_robot_pose:
            # Source segment consists of first robot eef pose and the target poses. This ensures that
            # We will interpolate to the first robot eef pose in this source segment, instead of the
            # first robot target pose.
            src_eef_poses = torch.cat([source.eef_pose[eef_name][segment][:1], src_subtask_target_poses], dim=0)
            # Account for extra timestep added to @src_eef_poses
            src_subtask_gripper_actions = torch.cat(
                [src_subtask_gripper_actions[0:1], src_subtask_gripper_actions], dim=0
            )
        else:
            # Source segment consists of just the target poses.
            src_eef_poses = src_subtask_target_poses

        if coordination is not None:
            if coordination.transform is None:
                cfg = coordination.cfg
                if cfg.coordination_scheme == SubTaskConstraintCoordinationScheme.REPLAY:
                    src_pose, cur_pose = src_eef_poses[0], None
                else:
                    # The first declared object reference anchors both arms, regardless of arrival order.
                    name, index = next(
                        k for k in coordination.segments if self.env_cfg.subtask_configs[k[0]][k[1]].object_ref
                    )
                    obj = self.env_cfg.subtask_configs[name][index].object_ref
                    src_pose = source.object_poses[obj][coordination.segments[name, index].start]
                    if not object_poses:
                        object_poses = self.env.get_object_poses(env_ids=[env_id])
                    cur_pose = object_poses[obj][0]
                coordination.transform = get_delta_pose_with_scheme(src_pose, cur_pose, cfg)
            src_eef_poses = coordination.transform @ src_eef_poses
        elif obj:
            src_eef_poses = PoseUtils.transform_poses_from_frame_A_to_frame_B(
                src_eef_poses, object_poses[obj][0], source.object_poses[obj][segment.start]
            )

        # Construct trajectory for the transformed segment.
        transformed_seq = WaypointSequence.from_poses(
            poses=src_eef_poses,
            gripper_actions=src_subtask_gripper_actions,
            action_noise=subtask.action_noise,
        )
        transformed_traj = WaypointTrajectory()
        transformed_traj.add_waypoint_sequence(transformed_seq)

        return transformed_traj

    def merge_eef_subtask_trajectory(
        self,
        env_id: int,
        eef_name: str,
        subtask_index: int,
        prev_executed_traj: list[Waypoint] | None,
        subtask_trajectory: WaypointTrajectory,
    ) -> list[Waypoint]:
        """Merge a subtask trajectory into an executable trajectory for the robot end-effector.

        This constructs a new `WaypointTrajectory` by first creating an initial
        interpolation segment, then merging the provided `subtask_trajectory` onto it.
        The initial segment begins either from the last executed target waypoint of the
        previous subtask (if configured) or from the robot's current end-effector pose.

        Behavior:

        - If `datagen_config.generation_interpolate_from_last_target_pose` is True and
          this is not the first subtask, interpolation starts from the last waypoint of
          `prev_executed_traj`.
        - Otherwise, interpolation starts from the current robot EEF pose (queried from the env)
          and uses the first waypoint's gripper action and the subtask's action noise.
        - The merge uses `num_interpolation_steps`, `num_fixed_steps`, and optionally
          `apply_noise_during_interpolation` from the corresponding `SubTaskConfig`.
        - The temporary initial waypoint used to enable interpolation is removed before returning.

        Args:
            env_id: Environment index to query the current robot EEF pose when needed.
            eef_name: Name/key of the end-effector whose trajectory is being merged.
            subtask_index: Index of the subtask within `subtask_configs[eef_name]` driving interpolation parameters.
            prev_executed_traj: The previously executed trajectory used to
                seed interpolation from its last target waypoint. Required when interpolation-from-last-target
                is enabled and this is not the first subtask.
            subtask_trajectory:
                Trajectory segment for the current subtask that will be merged after the initial interpolation segment.

        Returns:
            The full sequence of waypoints to execute (initial interpolation segment followed by the subtask segment),
            with the temporary initial waypoint removed.
        """
        is_first_subtask = subtask_index == 0
        # We will construct a WaypointTrajectory instance to keep track of robot control targets
        # and then execute it once we have the trajectory.
        traj_to_execute = WaypointTrajectory()

        if self.env_cfg.datagen_config.generation_interpolate_from_last_target_pose and (not is_first_subtask):
            # Interpolation segment will start from last target pose (which may not have been achieved).
            assert prev_executed_traj is not None
            last_waypoint = prev_executed_traj[-1]
            init_sequence = WaypointSequence(sequence=[last_waypoint])
        else:
            # Interpolation segment will start from current robot eef pose.
            init_sequence = WaypointSequence.from_poses(
                poses=self.env.get_robot_eef_pose(env_ids=[env_id], eef_name=eef_name)[0].unsqueeze(0),
                gripper_actions=subtask_trajectory[0].gripper_action.unsqueeze(0),
                action_noise=self.env_cfg.subtask_configs[eef_name][subtask_index].action_noise,
            )
        traj_to_execute.add_waypoint_sequence(init_sequence)

        # Merge this trajectory into our trajectory using linear interpolation.
        # Interpolation will happen from the initial pose (@init_sequence) to the first element of @transformed_seq.
        traj_to_execute.merge(
            subtask_trajectory,
            num_steps_interp=self.env_cfg.subtask_configs[eef_name][subtask_index].num_interpolation_steps,
            num_steps_fixed=self.env_cfg.subtask_configs[eef_name][subtask_index].num_fixed_steps,
            action_noise=(
                float(self.env_cfg.subtask_configs[eef_name][subtask_index].apply_noise_during_interpolation)
                * self.env_cfg.subtask_configs[eef_name][subtask_index].action_noise
            ),
        )

        # We initialized @traj_to_execute with a pose to allow @merge to handle linear interpolation
        # for us. However, we can safely discard that first waypoint now, and just start by executing
        # the rest of the trajectory (interpolation segment and transformed subtask segment).
        traj_to_execute.pop_first()

        # Return the generated trajectory
        return list(traj_to_execute)

    async def generate(  # noqa: C901
        self,
        env_id: int,
        success_term: TerminationTermCfg,
        env_reset_queue: asyncio.Queue | None = None,
        env_action_queue: asyncio.Queue | None = None,
        pause_subtask: bool = False,
        export_demo: bool = True,
        motion_planner: Any | None = None,
    ) -> dict:
        """Attempt to generate a new demonstration.

        Args:
            env_id: environment ID
            success_term: success function to check if the task is successful
            env_reset_queue: queue to store environment IDs for reset
            env_action_queue: queue to store actions for each environment
            pause_subtask: whether to pause the subtask generation
            export_demo: whether to export the demo
            motion_planner: motion planner to use for motion planning

        Returns:
            A dictionary containing the following items:
                - initial_state (dict): initial simulator state for the executed trajectory
                - success (bool): whether the trajectory successfully solved the task or not

            If skillgen motion planning fails, only ``{"success": False}`` is returned.
        """
        # With skillgen, a motion planner is required to generate collision-free transitions between subtasks.
        if self.env_cfg.datagen_config.use_skillgen and motion_planner is None:
            raise ValueError("motion_planner must be provided if use_skillgen is True")

        # reset the env to create a new task demo instance
        env_id_tensor = torch.tensor([env_id], dtype=torch.int64, device=self.env.device)
        self.recorder.reset(env_ids=env_id_tensor)
        await env_reset_queue.put(env_id)
        await env_reset_queue.join()
        new_initial_state = self.env.scene.get_state(is_relative=True)

        coordinated = {}
        sequential = {}
        for cfg in self.env_cfg.task_constraint_configs:
            first, second = cfg.eef_subtask_constraint_tuple
            if cfg.constraint_type == SubTaskConstraintType.COORDINATION:
                coordinated[first] = coordinated[second] = _Coordination(cfg)
            else:
                sequential[second] = (first, cfg.sequential_min_time_diff)

        # Track if the generated trajectory was successful
        generated_success = False

        arms = self.env_cfg.subtask_configs
        command_order = sorted(arms)
        selected_demos = dict.fromkeys(arms)
        trajectories: dict[str, list[Waypoint]] = {name: [] for name in arms}
        subtasks = dict.fromkeys(arms, 0)
        steps = dict.fromkeys(arms)
        pending: dict[str, WaypointTrajectory] = {}
        done = set()

        prev_src_demo_datagen_info_pool_size = 0

        if self.env_cfg.datagen_config.use_navigation_controller:
            was_navigating = False

        # While loop that runs per time step
        while True:
            await asyncio.sleep(0)
            async with _optional_lock(self.src_demo_datagen_info_pool.asyncio_lock):
                if len(self.src_demo_datagen_info_pool.datagen_infos) > prev_src_demo_datagen_info_pool_size:
                    # src_demo_datagen_info_pool at this point may be updated with new demos,
                    # So we need to update subtask boundaries again
                    randomized_subtask_boundaries = (
                        self.randomize_subtask_boundaries()
                    )  # shape [N, S, 2], last dim is start and end action lengths
                    prev_src_demo_datagen_info_pool_size = len(self.src_demo_datagen_info_pool.datagen_infos)

                for name, step in steps.items():
                    if step is not None:
                        continue
                    index = subtasks[name]
                    if name in pending:
                        # The motion planner has reached the start of this subtask.
                        trajectory = pending.pop(name)
                    else:
                        trajectory = self.generate_eef_subtask_trajectory(
                            env_id,
                            name,
                            index,
                            randomized_subtask_boundaries,
                            coordinated.get((name, index)),
                            selected_demos,
                        )
                        if self.env_cfg.datagen_config.use_skillgen:
                            attachment = None
                            if hasattr(self.env, "get_expected_attached_object"):
                                attachment = self.env.get_expected_attached_object(name, index, self.env.cfg)
                            if not motion_planner.update_world_and_plan_motion(
                                target_pose=trajectory[0].pose,
                                expected_attached_object=attachment,
                                env_id=env_id,
                                step_size=getattr(motion_planner, "step_size", None),
                                enable_retiming=getattr(motion_planner, "step_size", None) is not None,
                            ):
                                logger.info("Env %s: motion planning failed for %s", env_id, name)
                                return {"success": False}
                            pending[name] = trajectory
                            trajectories[name] = self._convert_planned_trajectory_to_waypoints(
                                motion_planner, trajectory[0].gripper_action
                            )
                            steps[name] = 0
                            continue

                    trajectories[name] = self.merge_eef_subtask_trajectory(
                        env_id, name, index, trajectories[name], trajectory
                    )
                    steps[name] = 0

            # Decide who waits from one snapshot, before advancing any arm.
            remaining = {
                (name, index): len(trajectories[name]) - steps[name]
                for name, index in subtasks.items()
                if name not in pending and name not in done
            }
            waiting = done.copy()
            for key, steps_left in remaining.items():
                if key in sequential:
                    (name, index), gap = sequential[key]
                    # Sequential arms hold the first commanded waypoint and resume at the next one.
                    blocked = name not in done and subtasks[name] <= index
                    if blocked and steps[key[0]] > 0 and (gap == -1 or steps_left <= gap):
                        waiting.add(key[0])
                elif key in coordinated:
                    pair = coordinated[key]
                    first, second = pair.cfg.eef_subtask_constraint_tuple
                    other = remaining.get(second if key == first else first)
                    if other is None:
                        hold = pair.cfg.coordination_synchronize_start or steps_left <= pair.synchronous_steps
                    else:
                        hold = steps_left <= pair.synchronous_steps < other
                    if hold:
                        waiting.add(key[0])

            eef_waypoint_dict = {}
            for eef_name in command_order:
                step_ind = steps[eef_name]
                if eef_name in waiting:
                    step_ind = max(0, step_ind - 1)
                eef_waypoint_dict[eef_name] = trajectories[eef_name][step_ind]

            if motion_planner and motion_planner.visualize_spheres:
                current_joints = self.env.scene["robot"].data.joint_pos.torch[env_id]
                motion_planner._update_visualization_at_joint_positions(current_joints)

            multi_waypoint = MultiWaypoint(eef_waypoint_dict)

            await asyncio.sleep(0)

            # Execute the next waypoints for all eefs
            exec_success = await multi_waypoint.execute(
                env=self.env,
                success_term=success_term,
                env_id=env_id,
                env_action_queue=env_action_queue,
            )

            # Update success state
            generated_success = generated_success or exec_success

            # Navigation changes the stride for the whole group, never an individual arm.
            stride = 1
            if self.env_cfg.datagen_config.use_navigation_controller and "body" not in waiting:
                navigation = self.env.get_navigation_state(env_id)
                navigating = bool(navigation["is_navigating"])
                last = len(trajectories["body"]) - 1
                if steps["body"] + 1 == last and navigating and not navigation["navigation_goal_reached"]:
                    stride = 0
                elif was_navigating and not navigating:
                    stride = max(1, last - steps["body"])
                was_navigating = navigating

            for name in arms:
                if name in waiting:
                    continue
                if stride > 1:
                    steps[name] = min(steps[name] + stride, len(trajectories[name]) - 1)
                    continue
                steps[name] += stride
                if steps[name] < len(trajectories[name]):
                    continue
                if name in pending:
                    steps[name] = None
                    continue
                if pause_subtask:
                    input(f"Pausing after subtask {subtasks[name]} of {name} execution. Press any key to continue...")
                if subtasks[name] == len(arms[name]) - 1:
                    done.add(name)
                    steps[name] = len(trajectories[name])
                else:
                    steps[name] = None
                    subtasks[name] += 1

            if len(done) == len(arms):
                break

        # Set success to the recorded episode data and export to file
        self.recorder.set_success_to_episodes(
            env_id_tensor, torch.tensor([[generated_success]], dtype=torch.bool, device=self.env.device)
        )
        if export_demo:
            self.recorder.export_episodes(env_id_tensor)

        results = dict(
            initial_state=new_initial_state,
            success=generated_success,
        )
        return results

    def _convert_planned_trajectory_to_waypoints(
        self, motion_planner: Any, gripper_action: torch.Tensor
    ) -> list[Waypoint]:
        """
        (skillgen) Convert a motion planner's output trajectory into a list of Waypoint objects.

        The motion planner provides a sequence of planned 4x4 poses. This method wraps each
        pose into a `Waypoint`, pairing it with the provided `gripper_action` and an optional
        per-timestep noise value sourced from the planner config (`motion_noise_scale`).

        Args:
            motion_planner: Planner instance exposing `get_planned_poses()` and an optional
                `config.motion_noise_scale` float.
            gripper_action: Gripper actuation to associate with each planned pose.

        Returns:
            list[Waypoint]: Sequence of waypoints corresponding to the planned trajectory.
        """
        # Get motion noise scale from the planner's configuration
        motion_noise_scale = getattr(motion_planner.config, "motion_noise_scale", 0.0)

        waypoints = []
        planned_poses = motion_planner.get_planned_poses()

        for planned_pose in planned_poses:
            waypoint = Waypoint(pose=planned_pose, gripper_action=gripper_action, noise=motion_noise_scale)
            waypoints.append(waypoint)

        return waypoints
