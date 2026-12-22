# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare arm-only Reach controls from the original OneRobotics A1 V2.1 CAD export.

Pass the directory containing A1_URDF_V2_1. The source and the adjacent meshes
remain intact. Output goes into A1_URDF_V2_1/reach. Run this explicitly before
launching either A1 environment; no downloads or conversions occur on import.

Source: https://github.com/katazen/onerobot_h1/tree/e7f0ffbf6bcd8856a6fd35ae5f6bef51bc04cdf9
Assets © 2026 OneRobotics, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: extract the right arm, normalize names and combine the gripper parts at zero
into each wrist. The empty load frames are not rigid bodies and are excluded.
"""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_MANIFEST_SHA256 = "a5d6eebd5054e361103b08e7b3361a2b10e16d8bed0b7b0aa9ad510ddf0f6011"


def _numbers(values: np.ndarray) -> str:
    return " ".join(f"{x:.15g}" for x in values)


def _rpy(matrix: np.ndarray) -> np.ndarray:
    """Remove yaw before recovering roll, including finger poses with pitch near ±pi/2."""
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    pitch = np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0]))
    local = Rotation.from_euler("z", -yaw).as_matrix() @ matrix
    roll = np.arctan2(-local[1, 2], local[1, 1])
    return np.array([roll, pitch, yaw])


def _transform(element: ET.Element) -> np.ndarray:
    """Return the URDF child pose in its parent frame."""
    origin = element.find("origin")
    pose = np.eye(4)
    if origin is not None:
        pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        pose[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    return pose


def _attach_gripper(robot: ET.Element, wrist: ET.Element) -> None:
    """Rigidly combine a wrist and its gripper at the zero driver position.

    All mimic offsets in the pinned export are zero. Joint origins therefore
    describe the exact attachment poses, even for negative mimic multipliers.
    Transform each inertia about its own COM before applying the parallel-axis theorem.
    """
    parts = []
    pending = [(wrist, np.eye(4))]
    while pending:
        link, transform = pending.pop()
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is None:  # Empty load coordinate frame.
            continue
        mass = float(inertial.find("mass").get("value"))
        com_pose = transform @ _transform(inertial)
        rotation = com_pose[:3, :3]
        tensor = inertial.find("inertia")
        inertia = np.array([[float(tensor.get("i" + "".join(sorted((i, j))))) for j in "xyz"] for i in "xyz"])
        parts.append((mass, com_pose[:3, 3], rotation @ inertia @ rotation.T))
        if link is not wrist:
            for tag in ("visual", "collision"):
                for shape in link.findall(tag):
                    pose = transform @ _transform(shape)
                    shape = deepcopy(shape)
                    shape.set("name", f"{name}_{tag}")
                    origin = shape.find("origin")
                    origin.set("xyz", _numbers(pose[:3, 3]))
                    origin.set("rpy", _numbers(_rpy(pose[:3, :3])))
                    wrist.append(shape)
        for joint in robot.findall(f"joint/parent[@link='{name}']/.."):
            child = joint.find("child").get("link")
            pending.append((robot.find(f"link[@name='{child}']"), transform @ _transform(joint)))

    total = sum(mass for mass, _, _ in parts)
    center = sum(mass * com for mass, com, _ in parts) / total
    combined = np.zeros((3, 3))
    for mass, com, inertia in parts:
        offset = com - center
        combined += inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
    inertial = wrist.find("inertial")
    inertial.find("origin").attrib.update(xyz=_numbers(center), rpy="0 0 0")
    inertial.find("mass").set("value", f"{total:.15g}")
    for i, j in zip(*np.triu_indices(3), strict=True):
        inertial.find("inertia").set("i" + "xyz"[i] + "xyz"[j], f"{combined[i, j]:.15g}")


def _build_model(robot: ET.Element, *, bimanual: bool) -> ET.ElementTree:
    """Extract the seven arm joints per side and keep the exported shoulder transforms."""
    result = ET.Element("robot", name="A1_V21_Bimanual" if bimanual else "A1_V21_Right")
    if bimanual:
        result.append(deepcopy(robot.find("link[@name='base_link']")))
    for side in "rl" if bimanual else "r":
        base = "base_link-r" if side == "r" else "base_link-L"
        names = {base: f"Link_{side}0", **{f"Link{i}-{side}": f"Link_{side}{i}" for i in range(1, 8)}}
        for original, renamed in names.items():
            link = deepcopy(robot.find(f"link[@name='{original}']"))
            if original == f"Link7-{side}":
                _attach_gripper(robot, link)
            link.set("name", renamed)
            result.append(link)
        if bimanual:
            mount = deepcopy(robot.find(f"joint/child[@link='{base}']/.."))
            mount.find("child").set("link", names[base])
            result.append(mount)
        for index in range(1, 8):
            joint = deepcopy(robot.find(f"joint[@name='joint{index}-{side}']"))
            joint.set("name", f"joint_{side}{index}")
            for tag in ("parent", "child"):
                end = joint.find(tag)
                end.set("link", names[end.get("link")])
            result.append(joint)

    ET.indent(result)
    return ET.ElementTree(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_root", type=Path, help="Directory containing the original A1_URDF_V2_1 folder.")
    folder = parser.parse_args().asset_root.expanduser() / "A1_URDF_V2_1"
    manifest = (folder / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != _MANIFEST_SHA256:
        raise ValueError("Expected the OneRobotics A1 V2.1 manifest from e7f0ffbf.")
    for line in manifest.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"A1 V2.1 source checksum mismatch: {name}")

    robot = ET.parse(folder / "urdf" / "A1_URDF_V2_1.urdf").getroot()
    output = folder / "reach"
    output.mkdir(exist_ok=True)
    for filename, bimanual in (("a1_r.urdf", False), ("a1_bimanual_stand.urdf", True)):
        model = _build_model(robot, bimanual=bimanual)
        model.write(output / filename, encoding="utf-8", xml_declaration=True)
        print(output / filename)


if __name__ == "__main__":
    main()
