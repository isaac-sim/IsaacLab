# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helper functions for Isaac Lab controllers.

This module provides utility functions to help with controller implementations.
"""

import logging
import os
import re
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


def convert_usd_to_urdf(usd_path: str, output_path: str, force_conversion: bool = True) -> tuple[str, str]:
    """Convert a USD file to URDF format.

    Args:
        usd_path: Path to the USD file to convert.
        output_path: Directory to save the converted URDF and mesh files.
        force_conversion: Whether to force the conversion even if the URDF and mesh files already exist.
    Returns:
        A tuple containing the paths to the URDF file and the mesh directory.
    """

    urdf_output_dir = os.path.join(output_path, "urdf")
    urdf_file_name = os.path.splitext(os.path.basename(usd_path))[0] + ".urdf"
    urdf_output_path = os.path.join(urdf_output_dir, urdf_file_name)
    urdf_meshes_output_dir = os.path.join(output_path, "meshes")

    if not os.path.exists(urdf_output_path) or not os.path.exists(urdf_meshes_output_dir) or force_conversion:
        os.makedirs(urdf_output_dir, exist_ok=True)
        os.makedirs(urdf_meshes_output_dir, exist_ok=True)

        from isaacsim.asset.exporter.urdf import UsdToUrdfConverter

        usd_to_urdf = UsdToUrdfConverter(
            stage=usd_path,
            root_prim_path=None,
            mesh_dir_name="../meshes",
            mesh_path_prefix="../meshes/",
            visualize_collision_meshes=False,
        )
        usd_to_urdf.convert(urdf_output_path)

        _sanitize_urdf_for_pinocchio(urdf_output_path)
    return urdf_output_path, urdf_meshes_output_dir


def _sanitize_urdf_for_pinocchio(urdf_path: str) -> None:
    """Fill Pinocchio-required non-kinematic joint-limit fields in exported URDFs."""
    tree = ET.parse(urdf_path)
    changed = False
    for limit in tree.iter("limit"):
        for attr in ("effort", "velocity"):
            if limit.get(attr) in {None, "inf", "+inf", "-inf"}:
                limit.set(attr, "0.")
                changed = True
    if changed:
        tree.write(urdf_path, encoding="unicode")


def change_revolute_to_fixed(urdf_path: str, fixed_joints: list[str], verbose: bool = False):
    """Change revolute joints to fixed joints in a URDF file.

    This function modifies a URDF file by changing specified revolute joints to fixed joints.
    This is useful when you want to disable certain joints in a robot model.

    Args:
        urdf_path: Path to the URDF file to modify.
        fixed_joints: List of joint names to convert from revolute to fixed.
        verbose: Whether to print information about the changes being made.
    """
    with open(urdf_path) as file:
        content = file.read()

    for joint in fixed_joints:
        old_str = f'<joint name="{joint}" type="revolute">'
        new_str = f'<joint name="{joint}" type="fixed">'
        if verbose:
            logger.warning(f"Replacing {joint} with fixed joint")
            logger.warning(old_str)
            logger.warning(new_str)
            if old_str not in content:
                logger.warning(f"Error: Could not find revolute joint named '{joint}' in URDF file")
        content = content.replace(old_str, new_str)

    with open(urdf_path, "w") as file:
        file.write(content)


def change_revolute_to_fixed_regex(urdf_path: str, fixed_joints: list[str], verbose: bool = False):
    """Change revolute joints to fixed joints in a URDF file.

    This function modifies a URDF file by changing specified revolute joints to fixed joints.
    This is useful when you want to disable certain joints in a robot model.

    Args:
        urdf_path: Path to the URDF file to modify.
        fixed_joints: List of regular expressions matching joint names to convert from revolute to fixed.
        verbose: Whether to print information about the changes being made.
    """
    with open(urdf_path) as file:
        content = file.read()
    revolute_joints = re.findall(r'<joint name="([^"]+)" type="revolute">', content)
    # convert the revolute joints that match any of the fixed joint patterns
    matched_joints = [joint for joint in revolute_joints if any(re.match(pattern, joint) for pattern in fixed_joints)]
    change_revolute_to_fixed(urdf_path, matched_joints, verbose)


def import_lula():
    """Load the separately installed Lula dependency used by RMPFlow."""
    try:
        import lula
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "RMPFlow requires a separately installed Lula library. Install Lula or select an IK task."
        ) from exc
    return lula
