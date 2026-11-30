# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pink IK controller implementation for IsaacLab.

This module provides integration between Pink inverse kinematics solver and IsaacLab.
Pink is a differentiable inverse kinematics solver framework that provides task-space control capabilities.

Reference:
    Pink IK Solver: https://github.com/stephane-caron/pink
"""

from __future__ import annotations

import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from filelock import FileLock
from pink import solve_ik
from pink.tasks import Task
from qpsolvers.exceptions import SolverNotFound

from ...assets import ArticulationCfg
from ...utils import instantiate
from ...utils.assets import retrieve_file_path
from ...utils.string import resolve_matching_names_values
from .. import utils as controller_utils
from .null_space_posture_task import NullSpacePostureTask
from .pink_kinematics_configuration import PinkKinematicsConfiguration
from .pink_task_cfg import PinkIKTaskCfg

if TYPE_CHECKING:
    from .pink_ik_cfg import PinkIKControllerCfg

logger = logging.getLogger(__name__)

_QP_SOLVER = "daqp"


def _fixed_base_urdf(urdf_path: str) -> str:
    """Return a URDF in which the floating root joint the URDF exporter adds for a floating-base articulation is fixed.

    Pink IK targets are in the robot base frame, so the base stays at the world origin, as in a fixed-base export.
    The fixed copy is written next to ``urdf_path``, so relative mesh paths still resolve and the export is unchanged.
    """
    tree = ET.parse(urdf_path)
    floating_joints = [joint for joint in tree.iter("joint") if joint.get("type") == "floating"]
    if not floating_joints:
        return urdf_path
    for joint in floating_joints:
        joint.set("type", "fixed")
    fixed_base_urdf_path = os.path.splitext(urdf_path)[0] + ".pink.urdf"
    tree.write(fixed_base_urdf_path, encoding="unicode")
    return fixed_base_urdf_path


class PinkIKController:
    """Integration of Pink IK controller with Isaac Lab.

    The Pink IK controller solves differential inverse kinematics through weighted tasks. Each task is defined
    by a residual function e(q) that is driven to zero (e.g., e(q) = p_target - p_ee(q) for end-effector positioning).
    The controller computes joint velocities v satisfying J_e(q)v = -αe(q), where J_e(q) is the task Jacobian.
    Multiple tasks are resolved through weighted optimization, formulating a quadratic program that minimizes
    weighted task errors while respecting joint velocity limits.

    It supports user defined tasks, and we have provided a NullSpacePostureTask for maintaining desired
    joint configurations.

    Reference:
        Pink IK Solver: https://github.com/stephane-caron/pink
    """

    def __init__(
        self, cfg: PinkIKControllerCfg, robot_cfg: ArticulationCfg, device: str, controlled_joint_indices: list[int]
    ):
        """Initialize the Pink IK Controller.

        Args:
            cfg: The configuration for the Pink IK controller containing task definitions, solver parameters,
                and joint configurations.
            robot_cfg: The robot articulation configuration containing initial joint positions and robot
                specifications.
            device: The device to use for computations (e.g., 'cuda:0', 'cpu').
            controlled_joint_indices: A list of joint indices in the USD asset controlled by the Pink IK controller.

        Raises:
            ValueError: When joint_names or all_joint_names are not provided in the configuration.
        """
        if cfg.joint_names is None:
            raise ValueError("joint_names must be provided in the configuration")
        if cfg.all_joint_names is None:
            raise ValueError("all_joint_names must be provided in the configuration")

        self.cfg = cfg
        self.device = device
        self.controlled_joint_indices = controlled_joint_indices

        # Validate consistency between controlled_joint_indices and configuration
        self._validate_consistency(cfg, controlled_joint_indices)

        with ExitStack() as stack:
            # Resolve URDF/mesh paths at runtime. If only usd_path is provided, convert USD→URDF first.
            if cfg.urdf_path is None and cfg.usd_path is not None:
                urdf_output_dir = cfg.urdf_output_dir or tempfile.gettempdir()
                # Conversions share mesh filenames. Protect the output directory until Pinocchio finishes reading it.
                stack.enter_context(FileLock(os.path.join(urdf_output_dir, ".isaaclab_urdf.lock")))
                urdf_path, mesh_path = controller_utils.convert_usd_to_urdf(
                    cfg.usd_path, urdf_output_dir, force_conversion=True
                )
                urdf_path = _fixed_base_urdf(urdf_path)
            else:
                urdf_path = retrieve_file_path(cfg.urdf_path) if cfg.urdf_path else cfg.urdf_path
                # retrieve_file_path raises FileNotFoundError for a local directory, so pass that to Pinocchio as is.
                mesh_path = (
                    retrieve_file_path(cfg.mesh_path)
                    if cfg.mesh_path and not os.path.isdir(cfg.mesh_path)
                    else cfg.mesh_path
                )

            if urdf_path is None:
                raise ValueError("Either urdf_path or usd_path must be provided in the controller configuration")

            # Initialize the Kinematics model used by pink IK to control robot
            self.pink_configuration = PinkKinematicsConfiguration(
                urdf_path=urdf_path,
                mesh_path=mesh_path,
                controlled_joint_names=cfg.joint_names,
            )

        # Find the initial joint positions by matching Pink's joint names to robot_cfg.init_state.joint_pos,
        # where the joint_pos keys may be regex patterns and the values are the initial positions.
        # We want to assign to each Pink joint name the value from the first matching regex key in joint_pos.
        pink_joint_names = self.pink_configuration.model.names.tolist()[1:]
        joint_pos_dict = robot_cfg.init_state.joint_pos

        # Use resolve_matching_names_values to match Pink joint names to joint_pos values
        indices, _, values = resolve_matching_names_values(
            joint_pos_dict, pink_joint_names, preserve_order=False, strict=False
        )
        self.init_joint_positions = np.zeros(len(pink_joint_names))
        self.init_joint_positions[indices] = np.array(values)
        self._variable_input_tasks = [instantiate(task_cfg) for task_cfg in cfg.variable_input_tasks]
        self._fixed_input_tasks = [instantiate(task_cfg) for task_cfg in cfg.fixed_input_tasks]
        self.cfg.variable_input_tasks = cast(list[Task | PinkIKTaskCfg], self._variable_input_tasks)
        self.cfg.fixed_input_tasks = cast(list[Task | PinkIKTaskCfg], self._fixed_input_tasks)

        for task in self._variable_input_tasks:
            # If task is a NullSpacePostureTask, set the target to the initial joint positions
            if isinstance(task, NullSpacePostureTask):
                task.set_target(self.init_joint_positions)
            else:
                task.set_target_from_configuration(self.pink_configuration)
        for task in self._fixed_input_tasks:
            task.set_target_from_configuration(self.pink_configuration)

        # Create joint ordering mappings
        self._setup_joint_ordering_mappings()

    def _validate_consistency(self, cfg: PinkIKControllerCfg, controlled_joint_indices: list[int]) -> None:
        """Validate consistency between controlled_joint_indices and controller configuration.

        Args:
            cfg: The Pink IK controller configuration.
            controlled_joint_indices: List of joint indices in Isaac Lab joint space.

        Raises:
            ValueError: If any consistency checks fail.
        """
        # Check: Length consistency
        if cfg.joint_names is None:
            raise ValueError("cfg.joint_names cannot be None")
        if len(controlled_joint_indices) != len(cfg.joint_names):
            raise ValueError(
                f"Length mismatch: controlled_joint_indices has {len(controlled_joint_indices)} elements "
                f"but cfg.joint_names has {len(cfg.joint_names)} elements"
            )

        # Check: Joint name consistency - verify that the indices point to the expected joint names
        if cfg.all_joint_names is None:
            raise ValueError("cfg.all_joint_names cannot be None")
        actual_joint_names = [cfg.all_joint_names[idx] for idx in controlled_joint_indices]
        mismatches = [
            f"Index {i}: index {controlled_joint_indices[i]} points to '{actual}' but expected '{expected}'"
            for i, (actual, expected) in enumerate(zip(actual_joint_names, cfg.joint_names))
            if actual != expected
        ]
        if mismatches:
            raise ValueError(
                "Joint name mismatch between controlled_joint_indices and cfg.joint_names:\n" + "\n".join(mismatches)
            )

    def _setup_joint_ordering_mappings(self):
        """Setup joint ordering mappings between Isaac Lab and Pink conventions."""
        pink_joint_names = self.pink_configuration.all_joint_names_pinocchio_order
        isaac_lab_joint_names = self.cfg.all_joint_names

        if pink_joint_names is None:
            raise ValueError("pink_joint_names should not be None")
        if isaac_lab_joint_names is None:
            raise ValueError("isaac_lab_joint_names should not be None")

        # Create reordering arrays for all joints
        self.isaac_lab_to_pink_ordering = np.array(
            [isaac_lab_joint_names.index(pink_joint) for pink_joint in pink_joint_names]
        )
        self.pink_to_isaac_lab_ordering = np.array(
            [pink_joint_names.index(isaac_lab_joint) for isaac_lab_joint in isaac_lab_joint_names]
        )
        # Create reordering arrays for controlled joints only
        pink_controlled_joint_names = self.pink_configuration.controlled_joint_names_pinocchio_order
        isaac_lab_controlled_joint_names = self.cfg.joint_names

        if pink_controlled_joint_names is None:
            raise ValueError("pink_controlled_joint_names should not be None")
        if isaac_lab_controlled_joint_names is None:
            raise ValueError("isaac_lab_controlled_joint_names should not be None")

        self.isaac_lab_to_pink_controlled_ordering = np.array(
            [isaac_lab_controlled_joint_names.index(pink_joint) for pink_joint in pink_controlled_joint_names]
        )
        self.pink_to_isaac_lab_controlled_ordering = np.array(
            [pink_controlled_joint_names.index(isaac_lab_joint) for isaac_lab_joint in isaac_lab_controlled_joint_names]
        )

    def update_null_space_joint_targets(self, curr_joint_pos: np.ndarray):
        """Update the null space joint targets.

        This method updates the target joint positions for null space posture tasks based on the current
        joint configuration. This is useful for maintaining desired joint configurations when the primary
        task allows redundancy.

        Args:
            curr_joint_pos: The current joint positions of shape (num_joints,).
        """
        for task in self._variable_input_tasks:
            if isinstance(task, NullSpacePostureTask):
                task.set_target(curr_joint_pos)

    def compute(
        self,
        curr_joint_pos: np.ndarray,
        dt: float,
    ) -> torch.Tensor:
        """Compute the target joint positions based on current state and tasks.

        Performs inverse kinematics using the Pink solver to compute target joint positions that satisfy
        the defined tasks. The solver uses quadratic programming to find optimal joint velocities that
        minimize task errors while respecting constraints.

        Args:
            curr_joint_pos: The current joint positions of shape (num_joints,).
            dt: The time step for computing joint position changes in seconds.

        Returns:
            The target positions of the controlled joints as a tensor of shape (num_controlled_joints,) on the
            specified device. If the IK solver fails, returns the current controlled joint positions unchanged
            to maintain stability.
        """
        # Get the current controlled joint positions
        curr_controlled_joint_pos = [curr_joint_pos[i] for i in self.controlled_joint_indices]

        # Initialize joint positions for Pink, change from isaac_lab to pink/pinocchio joint ordering.
        joint_positions_pink = curr_joint_pos[self.isaac_lab_to_pink_ordering]

        # Update Pink's robot configuration with the current joint positions
        self.pink_configuration.update(joint_positions_pink)

        def _return_current_joint_positions(error: Exception) -> torch.Tensor:
            if self.cfg.show_ik_warnings:
                logger.warning(
                    "IK quadratic solver could not find a solution! Did not update the target joint positions."
                    f"\nError: {error}"
                )

            if self.cfg.xr_enabled:
                from ...ui.xr_widgets import XRVisualization

                XRVisualization.push_event("ik_error", {"error": error})
            return torch.tensor(curr_controlled_joint_pos, device=self.device, dtype=torch.float32)

        # Solve IK using Pink's solver
        try:
            velocity = solve_ik(
                self.pink_configuration,
                self._variable_input_tasks + self._fixed_input_tasks,
                dt,
                solver=_QP_SOLVER,
                safety_break=self.cfg.fail_on_joint_limit_violation,
            )
            assert not np.isnan(velocity).any(), "Solution to IK contains NaN."
            joint_angle_changes = velocity * dt
        except SolverNotFound as e:
            raise RuntimeError(
                f"Pink IK requires the '{_QP_SOLVER}' QP solver. Install the Pink IK stack with "
                "``uv sync`` or manually install the ``pin``, ``pin-pink`` and ``daqp``"
                " versions pinned in Isaac Lab's root ``pyproject.toml``."
            ) from e
        except TypeError as e:
            if "primal_start" in str(e):
                raise RuntimeError(
                    "Pink IK requires a DAQP version compatible with qpsolvers warm-start arguments. "
                    "Install the Pink IK stack with ``uv sync`` or manually install the "
                    "``pin``, ``pin-pink`` and ``daqp`` versions pinned in Isaac Lab's root "
                    "``pyproject.toml``."
                ) from e
            return _return_current_joint_positions(e)
        except Exception as e:
            return _return_current_joint_positions(e)

        # Reorder the joint angle changes back to Isaac Lab conventions
        joint_vel_isaac_lab = torch.tensor(
            joint_angle_changes[self.pink_to_isaac_lab_controlled_ordering],
            device=self.device,
            dtype=torch.float32,
        )

        # Add the velocity changes to the current joint positions to get the target joint positions
        target_joint_pos = torch.add(
            joint_vel_isaac_lab, torch.tensor(curr_controlled_joint_pos, device=self.device, dtype=torch.float32)
        )

        return target_joint_pos
