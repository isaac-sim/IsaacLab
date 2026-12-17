# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the Inspire hand kinematics for Pink directly from the robot USD at action initialization."""

import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from scipy.spatial.transform import Rotation

from pxr import Usd, UsdPhysics

from isaaclab.envs.mdp.actions.pink_task_space_actions import PinkInverseKinematicsAction
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.configclass import replace


def _vector(values):
    return " ".join(f"{v:.12g}" for v in values)


def _rotation(quat):
    return Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])


def write_inspire_kinematics(stage: Usd.Stage, path: Path):
    """Export the G1 rigid-body tree without visuals. Pink only needs link frames and joint limits here."""
    root = stage.GetDefaultPrim()
    robot = ET.Element("robot", name=root.GetName())
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            ET.SubElement(robot, "link", name=prim.GetName())
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parents or not children:
            continue  # World anchor
        if not (prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.FixedJoint)):
            raise ValueError(f"Unsupported G1 joint at {prim.GetPath()}")
        kind = "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "fixed"
        node = ET.SubElement(robot, "joint", name=prim.GetName(), type=kind)
        ET.SubElement(node, "parent", link=parents[0].name)
        ET.SubElement(node, "child", link=children[0].name)
        # USD gives a joint frame in each body. URDF uses the child frame as the joint frame.
        child_rotation = _rotation(joint.GetLocalRot1Attr().Get())
        rotation = _rotation(joint.GetLocalRot0Attr().Get()) * child_rotation.inv()
        if joint.GetLocalPos1Attr().Get().GetLength() > 1e-7:
            raise ValueError(f"Expected a centered G1 joint at {prim.GetPath()}")
        ET.SubElement(
            node, "origin", xyz=_vector(joint.GetLocalPos0Attr().Get()), rpy=_vector(rotation.as_euler("xyz"))
        )
        if kind == "revolute":
            hinge = UsdPhysics.RevoluteJoint(prim)
            axis = "XYZ".index(hinge.GetAxisAttr().Get())
            ET.SubElement(node, "axis", xyz=_vector(child_rotation.as_matrix()[:, axis]))
            ET.SubElement(
                node,
                "limit",
                lower=str(math.radians(hinge.GetLowerLimitAttr().Get())),
                upper=str(math.radians(hinge.GetUpperLimitAttr().Get())),
                effort="0",
                velocity="0",
            )
    ET.ElementTree(robot).write(path, encoding="utf-8")


class InspirePinkAction(PinkInverseKinematicsAction):
    """Keep the generated kinematics available for the lifetime of this action."""

    def __init__(self, cfg, env):
        if cfg.controller.urdf_path is not None:
            super().__init__(cfg, env)
            return
        stage = Usd.Stage.Open(retrieve_file_path(env.cfg.scene.robot.spawn.usd_path))
        self._kinematics_dir = tempfile.TemporaryDirectory()
        path = Path(self._kinematics_dir.name) / "inspire.urdf"
        write_inspire_kinematics(stage, path)
        super().__init__(replace(cfg, controller=replace(cfg.controller, urdf_path=str(path))), env)
