# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A two-joint pan-tilt mount that turns a camera, for physical and hybrid gaze.

The mount stands on a fixed base. ``pan_joint`` turns about the base's +Z axis (positive turns left) and
``tilt_joint`` about the panned +X axis (positive turns up). At zero the mount faces +Y; a camera prim under
``base/pan_link/tilt_link`` at :data:`PAN_TILT_CAMERA_OFFSET` looks along it with +Z up. The mount has no visual
geometry, and :func:`spawn_pan_tilt` builds it in the stage, with or without Kit.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from pxr import Usd

_LINK_HEIGHT = 0.04
"""Height [m] of each joint above the link that carries it."""

_JOINT_LIMIT = 1.7
"""Limit [rad] of both joints, in either direction."""

_EFFORT_LIMIT = 20.0
"""Effort limit [N·m] of both joints."""

_LINKS = (
    # name, height above its parent [m], mass [kg], center of mass [m], diagonal inertia [kg·m²]
    ("base", 0.0, 0.501, (0.0, 0.0, 0.02), (2.014e-4, 2.014e-4, 2.01e-4)),
    ("pan_link", _LINK_HEIGHT, 0.1, (0.0, 0.0, 0.015), (3e-5, 3e-5, 3e-5)),
    ("tilt_link", _LINK_HEIGHT, 0.1, (0.0, 0.0, 0.0), (2e-5, 2e-5, 2e-5)),
)

_JOINTS = (
    # name, axis, parent link, child link
    ("pan_joint", "Z", "base", "base/pan_link"),
    ("tilt_joint", "X", "base/pan_link", "base/pan_link/tilt_link"),
)


@sim_utils.clone
def spawn_pan_tilt(
    prim_path: str,
    cfg: PanTiltCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Build the pan-tilt mount at ``prim_path``: three links, fixed to the world at its base.

    Args:
        prim_path: The prim path or expression to spawn the mount at.
        cfg: The spawner configuration.
        translation: The mount's translation from its parent prim. Defaults to None, which leaves it at the origin.
        orientation: The mount's orientation (x, y, z, w) relative to its parent prim. Defaults to None, which leaves
            it unrotated.

    Returns:
        The mount's root prim.
    """
    from pxr import Gf, UsdPhysics

    stage = sim_utils.get_current_stage()
    root = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation, stage=stage)
    link_path = prim_path
    for name, height, mass, center_of_mass, inertia in _LINKS:
        link_path = f"{link_path}/{name}"
        link = sim_utils.create_prim(link_path, "Xform", translation=(0.0, 0.0, height), stage=stage)
        UsdPhysics.RigidBodyAPI.Apply(link)
        mass_api = UsdPhysics.MassAPI.Apply(link)
        mass_api.CreateMassAttr(mass)
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))

    # The root prim is not a body, so the fixed joint holds the base where the root stands.
    root_joint = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/root_joint")
    root_joint.CreateBody0Rel().SetTargets([prim_path])
    root_joint.CreateBody1Rel().SetTargets([f"{prim_path}/base"])
    UsdPhysics.ArticulationRootAPI.Apply(root_joint.GetPrim())

    limit_deg = math.degrees(_JOINT_LIMIT)
    for name, axis, parent, child in _JOINTS:
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{prim_path}/{name}")
        joint.CreateBody0Rel().SetTargets([f"{prim_path}/{parent}"])
        joint.CreateBody1Rel().SetTargets([f"{prim_path}/{child}"])
        joint.CreateAxisAttr(axis)
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, _LINK_HEIGHT))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
        joint.CreateLowerLimitAttr(-limit_deg)
        joint.CreateUpperLimitAttr(limit_deg)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateMaxForceAttr(_EFFORT_LIMIT)
    return root


@configclass
class PanTiltCfg(sim_utils.SpawnerCfg):
    """Spawns the pan-tilt mount with :func:`spawn_pan_tilt`."""

    func = spawn_pan_tilt


PAN_TILT_CAMERA_OFFSET = CameraCfg.OffsetCfg(
    pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.70710678, 0.70710678), convention="world"
)
"""Pose of a camera under ``tilt_link`` that looks along the mount's forward axis (world convention)."""

PAN_TILT_STEREO_BASELINE = 0.065
"""Distance between the stereo eyes [m], about a human's."""

PAN_TILT_STEREO_OFFSETS = tuple(
    PAN_TILT_CAMERA_OFFSET.replace(pos=(side * PAN_TILT_STEREO_BASELINE / 2, 0.0, 0.0)) for side in (-1.0, 1.0)
)
"""Poses (left, right) of two cameras under ``tilt_link`` that look along the mount's forward axis, for binocular
gaze."""

PAN_TILT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/PanTilt",
    # Gravity stays on: Newton reads a body's disable-gravity flag as the whole scene's.
    spawn=PanTiltCfg(),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={"pan_joint": 0.0, "tilt_joint": 0.0}),
    actuators={
        "pan_tilt": ImplicitActuatorCfg(
            joint_names_expr=["pan_joint", "tilt_joint"],
            stiffness=10.0,
            damping=1.4,
            joint_effort_limit=_EFFORT_LIMIT,
            armature=0.05,
        )
    },
    soft_joint_pos_limit_factor=1.0,
)
"""The pan-tilt mount: about critically damped position drives that settle in about 0.3 s.

The armature carries the drives' inertia: the links themselves are too light for a stable stiff drive at Isaac Lab's
usual physics step."""
