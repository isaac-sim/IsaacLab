# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helper functions for Isaac Lab controllers.

This module provides utility functions to help with controller implementations.
"""

import glob
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

# NOTE: As of Isaac Sim 6.0, ``isaacsim.robot_motion.lula`` (and ``isaacsim.robot_motion.motion_generation``)
# are deprecated -- ``lula`` has been subsumed by cuMotion (``isaacsim.robot_motion.cumotion``), which is
# built on the new experimental motion-generation API and is the long-term replacement for RMPFlow here.
# ``lula`` is still shipped (under ``extsDeprecated`` in pip installs) so this controller keeps working.

_LULA_EXT_NAME = "isaacsim.robot_motion.lula"
_RMPFLOW_EXT_PREFIX = "rmpflow_ext:"
_RMPFLOW_EXT_NAME = "isaacsim.robot_motion.motion_generation"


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


def _find_rmpflow_extension_dir() -> str | None:
    """Locate the extension directory shipping RMPFlow motion policy configs."""
    isaac_path = os.environ.get("ISAAC_PATH")
    if not isaac_path:
        return None

    candidates = [
        os.path.join(isaac_path, "exts", _RMPFLOW_EXT_NAME),
        os.path.join(isaac_path, "extsDeprecated", _RMPFLOW_EXT_NAME),
    ]
    for parent in ("extscache", "exts", "extsDeprecated"):
        candidates.extend(sorted(glob.glob(os.path.join(isaac_path, parent, f"{_RMPFLOW_EXT_NAME}*"))))
    candidates.extend(
        sorted(glob.glob(os.path.join(isaac_path, "kit", "data", "Kit", "*", "exts", "*", f"{_RMPFLOW_EXT_NAME}*")))
    )

    for ext_dir in candidates:
        if os.path.isdir(os.path.join(ext_dir, "motion_policy_configs")):
            return ext_dir
    return None


def resolve_rmpflow_path(path: str) -> str:
    """Resolve a sentinel ``rmpflow_ext:`` path to an absolute filesystem path.

    Paths stored in :class:`~isaaclab.controllers.rmp_flow_cfg.RmpFlowControllerCfg`
    that begin with ``"rmpflow_ext:"`` are relative to the
    ``isaacsim.robot_motion.motion_generation`` extension directory.  This avoids
    importing ``isaacsim`` in the cfg file.
    """
    if path.startswith(_RMPFLOW_EXT_PREFIX):
        ext_dir = _find_rmpflow_extension_dir()
        if ext_dir is not None:
            return os.path.join(ext_dir, path[len(_RMPFLOW_EXT_PREFIX) :])
        raise FileNotFoundError(
            f"Could not resolve '{path}' because the '{_RMPFLOW_EXT_NAME}' extension directory was not found."
        )
    return path


def find_lula_prebundle_dir() -> str | None:
    """Locate the ``pip_prebundle`` directory shipping the ``lula`` module, or ``None`` if not found.

    ``lula`` is prebundled inside the ``isaacsim.robot_motion.lula`` extension, under the Isaac Sim
    install directory named by the ``ISAAC_PATH`` environment variable. The extension lives under
    different sub-trees depending on the install: ``exts/<name>`` for binary installs,
    ``extscache/<name>-<version>`` for pip caches, and ``extsDeprecated/<name>`` for the Isaac Sim 6.0
    pip packages. All layouts are searched.
    """
    isaac_path = os.environ.get("ISAAC_PATH")
    if not isaac_path:
        return None
    candidates = [os.path.join(isaac_path, "exts", _LULA_EXT_NAME, "pip_prebundle")]
    for parent in ("extscache", "extsDeprecated", "exts"):
        candidates.extend(sorted(glob.glob(os.path.join(isaac_path, parent, f"{_LULA_EXT_NAME}*", "pip_prebundle"))))
    for prebundle in candidates:
        if os.path.isdir(prebundle):
            return prebundle
    return None


def import_lula():
    """Import and return the ``lula`` library.

    ``lula`` ships as a prebundled module of the ``isaacsim.robot_motion.lula`` Isaac Sim extension.
    It is imported directly when already on :data:`sys.path`; otherwise the prebundle directory found by
    :func:`find_lula_prebundle_dir` is added to :data:`sys.path`.
    """
    try:
        import lula

        return lula
    except ModuleNotFoundError:
        pass

    prebundle = find_lula_prebundle_dir()
    if prebundle is not None and prebundle not in sys.path:
        sys.path.insert(0, prebundle)
        try:
            import lula

            return lula
        except ModuleNotFoundError:
            pass

    raise ModuleNotFoundError(
        "Could not import 'lula', which is required by the RMPFlow controller. It ships with the"
        f" '{_LULA_EXT_NAME}' Isaac Sim extension, which was not found under ``ISAAC_PATH``."
    )
