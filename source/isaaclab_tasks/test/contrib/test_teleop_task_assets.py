# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check hard-coded teleoperation task paths against the robot USD assets the tasks spawn.

These tests read the published assets without a simulator. They skip when the asset server is
unreachable.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_tasks.utils import resolve_presets

_ENV_ROBOT = "{ENV_REGEX_NS}/Robot"
_ROBOT_PATH = "/World/envs/env_0/Robot"


def _retrieve_asset(usd_path: str) -> str:
    try:
        return retrieve_file_path(usd_path)
    except (FileNotFoundError, RuntimeError) as exc:
        # The asset server is optional for local test runs: it may be unreachable or fail the download.
        pytest.skip(f"Robot asset is unavailable: {exc}")


def _spawn_robot(spawn: sim_utils.UsdFileCfg | sim_utils.AssemblyCfg) -> Usd.Stage:
    """Build the task's robot, including its variants and attachments, on a bare stage."""
    # Fixing the root needs an active simulation.
    spawn = resolve_presets(spawn.replace(fix_root_link=None))
    units = (
        [spawn.base, *(part.asset for part in spawn.parts.values())]
        if isinstance(spawn, sim_utils.AssemblyCfg)
        else [spawn]
    )
    for unit in units:
        unit.usd_path = _retrieve_asset(unit.usd_path)
    stage = sim_utils.create_new_stage(set_current=False)
    with sim_utils.use_stage(stage):
        spawn.func(_ROBOT_PATH, spawn)
    return stage


def _robot_paths(root: Usd.Prim, pattern: str) -> list[Usd.Prim]:
    """Return prims under the spawned ``Robot`` that fully match ``pattern``."""
    assert pattern.startswith(_ENV_ROBOT), pattern
    expression = re.compile(re.escape(str(root.GetPath())) + pattern[len(_ENV_ROBOT) :])
    return [
        prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if expression.fullmatch(str(prim.GetPath()))
    ]


@pytest.mark.parametrize("task", ["fixed_base", "locomanipulation"])
def test_g1_hand_contact_sensors_resolve_to_rigid_hand_links(task):
    """The sensor patterns must match rigid links on the assembled robot."""
    from isaaclab_tasks.contrib.locomanip_pick_place.fixed_base_upper_body_ik_g1_env_cfg import (
        FixedBaseUpperBodyIKG1EnvCfg,
    )
    from isaaclab_tasks.contrib.locomanip_pick_place.locomanipulation_g1_env_cfg import LocomanipulationG1EnvCfg

    cfg = FixedBaseUpperBodyIKG1EnvCfg() if task == "fixed_base" else LocomanipulationG1EnvCfg()
    stage = _spawn_robot(cfg.scene.robot.spawn)
    robot = stage.GetPrimAtPath(_ROBOT_PATH)
    matched = {}
    for side in ("left", "right"):
        prims = _robot_paths(robot, getattr(cfg.scene, f"{side}_hand_contact").prim_path)
        assert prims, side
        assert all(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in prims)
        matched[side] = {str(prim.GetPath()) for prim in prims}
    assert matched["left"].isdisjoint(matched["right"])


@pytest.fixture(scope="module", params=["gr1t2", "g1_inspire"])
def pink_asset(request):
    """Pair each spawned USD with the Pink model used for standalone control."""
    if request.param == "g1_inspire":
        from isaaclab_tasks.contrib.pick_place.pickplace_unitree_g1_inspire_hand_env_cfg import (
            PickPlaceG1InspireFTPEnvCfg,
        )

        cfg = PickPlaceG1InspireFTPEnvCfg()
        stage = _spawn_robot(cfg.scene.robot.spawn)
        action = cfg.actions.pink_ik_cfg
    else:
        from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import (
            PickPlaceGR1T2EnvCfg,
            prepare_gr1t2_for_ovphysx,
        )

        cfg = PickPlaceGR1T2EnvCfg()
        # Preparing the task widens the hand limits at spawn, so build the robot first.
        stage = _spawn_robot(cfg.scene.robot.spawn)
        prepare_gr1t2_for_ovphysx(cfg)
        action = cfg.actions.upper_body_ik
    return stage, action


def test_kinematics_urdf_matches_the_spawned_asset(pink_asset):
    """The Pink URDF must keep the spawned USD's movable joints and limits [rad]."""
    stage, action = pink_asset
    usd_limits = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            usd_limits[prim.GetName()] = (
                math.radians(joint.GetLowerLimitAttr().Get()),
                math.radians(joint.GetUpperLimitAttr().Get()),
            )
        elif prim.IsA(UsdPhysics.Joint) and not prim.IsA(UsdPhysics.FixedJoint):
            pytest.fail(f"Unexpected non-revolute movable joint {prim.GetPath()}")

    urdf_path = action.controller.urdf_path
    urdf_limits = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        if joint.get("type") == "fixed":
            continue
        limit = joint.find("limit")
        urdf_limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))

    assert set(urdf_limits) == set(usd_limits)
    for name, (lower, upper) in usd_limits.items():
        assert urdf_limits[name] == pytest.approx((lower, upper), abs=1.0e-4), name


def test_gr1t2_mimic_conversion_matches_the_kinematics_urdf():
    """Standalone-backend hands follow the asset's PhysX mimic relations with the URDF's sign and reference."""
    from isaaclab_tasks.contrib.pick_place.gr1t2_bounded_pink_action import physx_mimic_to_linear_relation
    from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import PickPlaceGR1T2EnvCfg

    stage = _spawn_robot(PickPlaceGR1T2EnvCfg().scene.robot.spawn)
    usd_relations = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        gearing = prim.GetAttribute("physxMimicJoint:rotZ:gearing")
        reference = prim.GetRelationship("physxMimicJoint:rotZ:referenceJoint")
        if not (gearing and gearing.HasValue() and reference and reference.GetTargets()):
            continue
        offset = prim.GetAttribute("physxMimicJoint:rotZ:offset")
        usd_relations[prim.GetName()] = (
            reference.GetTargets()[0].name,
            float(gearing.Get()),
            float(offset.Get()) if offset and offset.HasValue() else 0.0,
        )

    urdf_path = (
        Path(__import__("isaaclab_tasks").__file__).parent
        / "contrib/pick_place/assets/GR1T2_fourier_hand_6dof_kinematics.urdf"
    )
    urdf_relations = {
        joint.get("name"): (
            joint.find("mimic").get("joint"),
            float(joint.find("mimic").get("multiplier", 1.0)),
            float(joint.find("mimic").get("offset", 0.0)),
        )
        for joint in ET.parse(urdf_path).getroot().findall("joint")
        if joint.find("mimic") is not None
    }

    assert set(usd_relations) == set(urdf_relations)
    for name, (reference, gearing, offset) in usd_relations.items():
        # The relation offsets are zero, so their PhysX units do not affect the conversion.
        assert offset == 0.0 and urdf_relations[name][2] == 0.0, name
        factor, bias = physx_mimic_to_linear_relation(gearing, offset)
        assert (reference, factor, bias) == (
            urdf_relations[name][0],
            pytest.approx(urdf_relations[name][1], rel=1.0e-6),
            0.0,
        ), name


def test_kinematics_urdf_reproduces_the_asset_forward_kinematics(pink_asset):
    """Every URDF link must sit where the spawned USD's joint frames place it at an asymmetric pose [m, rad].

    Matching joint names and limits would not catch a moved joint origin or a reversed joint axis.
    """
    import numpy as np

    pin = pytest.importorskip("pinocchio")
    stage, action = pink_asset

    def joint_frame(position, orientation) -> np.ndarray:
        transform = np.eye(4)
        quaternion = pin.Quaternion(orientation.GetReal(), *orientation.GetImaginary())
        transform[:3, :3] = quaternion.normalized().toRotationMatrix()
        transform[:3, 3] = position
        return transform

    # Child link -> (joint name, parent link, joint frame on parent, joint frame on child, joint axis).
    joints, limits = {}, {}
    # Welded link -> (parent link, pose on parent).
    welds = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            joints[joint.GetBody1Rel().GetTargets()[0].name] = (
                prim.GetName(),
                joint.GetBody0Rel().GetTargets()[0].name,
                joint_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                joint_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()),
                np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())],
            )
            limits[prim.GetName()] = (
                math.radians(joint.GetLowerLimitAttr().Get()),
                math.radians(joint.GetUpperLimitAttr().Get()),
            )
        elif prim.IsA(UsdPhysics.FixedJoint) and (parents := UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()):
            joint = UsdPhysics.Joint(prim)
            # A separate hand is welded to a mount frame below the wrist link.
            mount = parent = stage.GetPrimAtPath(parents[0])
            while not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                parent = parent.GetParent()
            mount_pose = np.array(UsdGeom.XformCache().ComputeRelativeTransform(mount, parent)[0]).T
            welds[joint.GetBody1Rel().GetTargets()[0].name] = (
                parent.GetName(),
                mount_pose
                @ joint_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
                @ np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
            )

    def usd_link_poses(angles: dict[str, float]) -> dict[str, np.ndarray]:
        """Compose ``parent @ frame0 @ R(axis, angle) @ inv(frame1)`` from the robot base for every jointed link."""
        poses = {action.controller.base_link_name: np.eye(4)}

        def pose(link: str) -> np.ndarray:
            if link not in poses and link in welds:
                parent, offset = welds[link]
                poses[link] = pose(parent) @ offset
            elif link not in poses:
                name, parent, frame0, frame1, axis = joints[link]
                rotation = np.eye(4)
                rotation[:3, :3] = pin.AngleAxis(angles[name], axis).toRotationMatrix()
                poses[link] = pose(parent) @ frame0 @ rotation @ np.linalg.inv(frame1)
            return poses[link]

        return {link: pose(link) for link in joints}

    def pose_change(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) + np.linalg.norm(pin.log3(a[:3, :3].T @ b[:3, :3])))

    # Spread the joints over their ranges at golden-ratio fractions, so neighbouring joints and the
    # two sides take different angles.
    angles = {
        name: lower + (upper - lower) * (0.2 + 0.6 * ((index * 0.618034) % 1.0))
        for index, (name, (lower, upper)) in enumerate(sorted(limits.items()))
    }
    expected = usd_link_poses(angles)

    urdf_path = action.controller.urdf_path
    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    configuration = pin.neutral(model)
    for name, angle in angles.items():
        assert model.existJointName(name), name
        joint = model.joints[model.getJointId(name)]
        assert joint.nq == 1, name
        configuration[joint.idx_q] = angle
    pin.framesForwardKinematics(model, data, configuration)
    base_inverse = data.oMf[model.getFrameId(action.controller.base_link_name)].inverse()
    for link, usd_pose in expected.items():
        assert model.existFrame(link), link
        urdf_pose = (base_inverse * data.oMf[model.getFrameId(link)]).homogeneous
        # Assembled hands sit within 0.05 mm of the pose recorded in the URDF.
        assert urdf_pose[:3, 3] == pytest.approx(usd_pose[:3, 3], abs=5.0e-5), link
        assert np.linalg.norm(pin.log3(urdf_pose[:3, :3].T @ usd_pose[:3, :3])) < 5.0e-4, link

    # The pose must expose a reversed arm axis: negating any one arm joint moves its Pink wrist frame.
    wrists = action.target_eef_link_names
    for side in ("left", "right"):
        wrist = wrists[f"{side}_wrist"]
        arm_joints = [name for name in angles if re.fullmatch(rf"{side}_(shoulder|elbow|wrist)(?:_\w+)?_joint", name)]
        assert len(arm_joints) == 7, arm_joints
        for name in arm_joints:
            reversed_pose = usd_link_poses(angles | {name: -angles[name]})[wrist]
            assert pose_change(reversed_pose, expected[wrist]) > 1.0e-2, name


@pytest.mark.parametrize("task", ["fixed_base_g1", "gr1t2", "gr1t2_waist"])
def test_xr_head_exclusions_hide_only_visual_head_meshes(task):
    """OVXR attach fails closed when an exclusion matches nothing; exclude from the real spawned asset."""
    from isaaclab_tasks.contrib.locomanip_pick_place.fixed_base_upper_body_ik_g1_env_cfg import (
        FixedBaseUpperBodyIKG1EnvCfg,
    )
    from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import PickPlaceGR1T2EnvCfg
    from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_waist_enabled_env_cfg import (
        PickPlaceGR1T2WaistEnabledEnvCfg,
    )

    cfg_type = {
        "fixed_base_g1": FixedBaseUpperBodyIKG1EnvCfg,
        "gr1t2": PickPlaceGR1T2EnvCfg,
        "gr1t2_waist": PickPlaceGR1T2WaistEnabledEnvCfg,
    }[task]
    cfg = cfg_type()
    if cfg.xr is None or not cfg.xr.excluded_visual_meshes:
        pytest.skip("The teleoperation configuration is unavailable")
    from isaaclab_teleop.xr_visual_exclusions import exclude_visual_meshes

    stage = _spawn_robot(cfg.scene.robot.spawn)
    session_sublayers = list(stage.GetSessionLayer().subLayerPaths)
    with exclude_visual_meshes(stage, cfg.xr.excluded_visual_meshes) as paths:
        assert paths
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            assert prim.IsA(UsdGeom.Mesh), path
            assert "head" in path and "collisions" not in path.split("/")
            assert not prim.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
    # The exclusion is temporary: exiting removes its session sublayer and the authored visibility.
    assert list(stage.GetSessionLayer().subLayerPaths) == session_sublayers
    for path in paths:
        assert UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility() == UsdGeom.Tokens.inherited
