# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""TEMPORARY Kit-free copy of the core of Isaac Sim's Robot Assembler.

.. warning::

    This module will be deleted. Do not import it; use :class:`~isaaclab.sim.spawners.from_files.AssemblyCfg`,
    which stays.

TODO: Remove once Isaac Sim ships the assembler without Kit (Isaac Sim 6.3 has it as a Kit extension only):

1. Import Isaac Sim's assembler in :func:`~isaaclab.sim.spawners.from_files.spawn_assembly`, the only user of this file.
2. Delete this file.
3. Drop the two ``robot_assembler`` entries from ``.pre-commit-config.yaml``.

This module copies the welding logic of ``isaacsim.robot_setup.assembler`` 3.3.9
(``robot_assembler.py``, Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0),
so that Isaac Lab can weld an attachment (a hand, a gripper, a tool) onto a robot without Kit.

Changes from the original, to check when switching back:

* Kit commands are replaced with their USD calls: ``ChangePropertyCommand`` with ``Usd.Attribute.Set``,
  ``TransformPrimCommand`` with :func:`~isaaclab.sim.utils.standardize_xform_ops`, ``omni.usd`` transforms
  with :class:`pxr.UsdGeom.XformCache`. The stage is passed in rather than read from the Kit context.
* Only the in-stage weld is copied: the placement of ``begin_assembly`` and ``_assemble_rigid_bodies``. The
  assembly session sublayer, the variant and payload writer of ``finish_assemble``, the timeline, the asset
  refresh while playing, and the UI are not.
* The attachment is placed from its mount frame's pose relative to the attachment prim, rather than from the
  mount frame's local transform, so a mount frame nested below a child link is placed correctly as well.
* An attachment without an articulation root (a single rigid body, such as a tool) is welded as is, rather than
  failing on the missing root.
* The attachment can be placed at an offset from the base mount frame, which the original takes as a move made in
  the UI between ``begin_assembly`` and ``assemble``.
* The unused branch that generated mount frames is dropped; mount frames are required, as in the original.
"""

from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from ...utils import get_first_matching_child_prim, get_next_free_prim_path, standardize_xform_ops

AXES_INDICES = {"X": 0, "Y": 1, "Z": 2}


def set_opposite_body_transform(
    stage: Usd.Stage, cache: UsdGeom.XformCache, prim: Usd.Prim, body0base: bool, fixpos: bool, fixrot: bool
) -> None:
    """Set the transform of one joint body to align with the opposite body.

    This function updates the local position and rotation attributes of a joint body to match the
    relative transform calculated from the opposite body connection.

    Args:
        stage: USD stage containing the joint prim.
        cache: Transform cache for the world transform computations.
        prim: Joint prim whose body transform should be updated.
        body0base: Whether to use body0 as the reference frame.
        fixpos: Whether to update the local position attributes.
        fixrot: Whether to update the local rotation attributes.
    """
    joint = UsdPhysics.Joint(prim)
    rel_tm = get_aligned_body_transform(stage, cache, joint, body0base)

    axis = 255
    if prim.IsA(UsdPhysics.PrismaticJoint):
        axis_attrib = prim.GetAttribute("physics:axis")
        axis = AXES_INDICES[axis_attrib.Get()] if axis_attrib.IsValid() else 255

    if fixpos:
        pos = rel_tm.GetTranslation()
        if body0base:
            if axis < 3:
                pos[axis] = joint.GetLocalPos1Attr().Get()[axis]
            joint.GetLocalPos1Attr().Set(Gf.Vec3f(pos))
        else:
            if axis < 3:
                pos[axis] = joint.GetLocalPos0Attr().Get()[axis]
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(pos))

    if fixrot:
        rot = Gf.Quatf(rel_tm.GetRotation().GetQuat())
        if body0base:
            joint.GetLocalRot1Attr().Set(rot)
        else:
            joint.GetLocalRot0Attr().Set(rot)


def get_aligned_body_transform(
    stage: Usd.Stage, cache: UsdGeom.XformCache, joint: UsdPhysics.Joint, body0base: bool
) -> Gf.Transform:
    """Calculate the relative transform between two bodies connected by a joint.

    This function computes the transform needed to align one body frame with another based on their world
    positions and the joint's local transformations.

    Args:
        stage: USD stage containing the joint and body prims.
        cache: Transform cache for the world transform computations.
        joint: Joint connecting the two bodies.
        body0base: Whether to use body0 as the reference frame for alignment.

    Returns:
        The relative transform between the two bodies.
    """
    # get both bodies if available
    b0paths = joint.GetBody0Rel().GetTargets()
    b1paths = joint.GetBody1Rel().GetTargets()

    b0prim = None
    b1prim = None

    if len(b0paths):
        b0prim = stage.GetPrimAtPath(b0paths[0])
        if not b0prim.IsValid():
            b0prim = None

    if len(b1paths):
        b1prim = stage.GetPrimAtPath(b1paths[0])
        if not b1prim.IsValid():
            b1prim = None

    b0locpos = joint.GetLocalPos0Attr().Get()
    b1locpos = joint.GetLocalPos1Attr().Get()
    b0locrot = joint.GetLocalRot0Attr().Get()
    b1locrot = joint.GetLocalRot1Attr().Get()

    # switch depending on which is the base
    if body0base:
        t0prim = b0prim
        t0locpos = b0locpos
        t0locrot = b0locrot
        t1prim = b1prim
    else:
        t0prim = b1prim
        t0locpos = b1locpos
        t0locrot = b1locrot
        t1prim = b0prim

    if t0prim:
        t0world = cache.GetLocalToWorldTransform(t0prim)
    else:
        t0world = Gf.Matrix4d()
        t0world.SetIdentity()

    if t1prim:
        t1world = cache.GetLocalToWorldTransform(t1prim)
    else:
        t1world = Gf.Matrix4d()
        t1world.SetIdentity()

    t0local = Gf.Transform()
    # A joint's float quaternion can round the real component to 1 while retaining a small rotation.
    # Normalize in double precision before Gf.Rotation converts the quaternion to axis-angle.
    t0local.SetRotation(Gf.Rotation(Gf.Quatd(t0locrot).GetNormalized()))
    t0local.SetTranslation(Gf.Vec3d(t0locpos))
    t0mult = t0local * Gf.Transform(t0world)

    t1world = Gf.Transform(t1world.GetInverse())
    rel_tm = t0mult * t1world
    return rel_tm


class AssembledBodies:
    """Two bodies welded together by a fixed joint.

    Args:
        base_path: Prim path of the base body.
        attach_path: Prim path of the attach body.
        fixed_joint: Fixed joint connecting the bodies.
        root_joints: Root joints of the attach body, disabled by the weld.
        attach_body_articulation_root: Articulation root of the attach body, or None if it had none.
        collision_mask: Collision mask between bodies.
    """

    def __init__(
        self,
        base_path: str,
        attach_path: str,
        fixed_joint: UsdPhysics.FixedJoint,
        root_joints: list[Usd.Prim],
        attach_body_articulation_root: Usd.Prim | None,
        collision_mask: Usd.Relationship | None = None,
    ) -> None:
        self.base_path = base_path
        self.attach_path = attach_path
        self.fixed_joint = fixed_joint
        self.root_joints = root_joints
        self.attach_body_articulation_root = attach_body_articulation_root
        self.collision_mask = collision_mask


class RobotAssembler:
    """Welds an attachment robot onto a base robot at two mount frames.

    The attachment is moved so that its mount frame coincides with the base mount frame, loses its articulation
    root and the joints tying it to the world, and is joined to the base by a fixed joint between the mount frames.

    Args:
        stage: The stage holding both robots.
    """

    def __init__(self, stage: Usd.Stage) -> None:
        self._stage = stage

    def is_root_joint(self, prim: Usd.Prim) -> bool:
        """Check if a prim is a root joint (has no body0 or body1 target).

        Args:
            prim: Prim to check.

        Returns:
            True if prim is a root joint, False otherwise.
        """
        return bool(UsdPhysics.Joint(prim)) and (
            len(UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()) == 0
            or len(UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()) == 0
        )

    def get_articulation_root_api_path(self, prim_path: str) -> str:
        """Get the prim path that has the Articulation Root API applied.

        Args:
            prim_path: Path to a prim.

        Returns:
            Path to the prim that has the Articulation Root API applied, or an empty string if there is none.
        """
        prim = get_first_matching_child_prim(
            prim_path, predicate=lambda prim: prim.HasAPI(UsdPhysics.ArticulationRootAPI), stage=self._stage
        )
        return prim.GetPath().pathString if prim is not None else ""

    def resolve_joint_body_path(self, prim_path: str) -> str:
        """Resolve the rigid body that a joint body target at ``prim_path`` binds to.

        Physics resolves a joint's ``body0``/``body1`` target to the nearest rigid body at or
        above the target prim, so a mount frame that is not itself a rigid body is still a valid
        target as long as one of its ancestors is one.

        Args:
            prim_path: Path to a prim used as a joint body target.

        Returns:
            Path of the nearest prim at or above ``prim_path`` that has the Rigid Body API
            applied, or an empty string if there is no such prim.
        """
        if not prim_path:
            return ""
        prim = self._stage.GetPrimAtPath(prim_path)
        while prim.IsValid():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return prim.GetPath().pathString
            prim = prim.GetParent()
        return ""

    def mask_collisions(self, prim_path_a: str, prim_path_b: str) -> Usd.Relationship:
        """Mask collisions between two prims. All nested prims will also be included.

        Args:
            prim_path_a: Path to a prim.
            prim_path_b: Path to a prim.

        Returns:
            A relationship filtering collisions between prim_path_a and prim_path_b.
        """
        filtering_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(self._stage.GetPrimAtPath(prim_path_a))
        rel = filtering_pairs_api.CreateFilteredPairsRel()
        rel.AddTarget(Sdf.Path(prim_path_b))
        return rel

    def place_attachment(
        self,
        base_mount_path: str,
        attachment_prim_path: str,
        attachment_mount_path: str,
        offset: Gf.Matrix4d | None = None,
    ) -> None:
        """Move the attachment robot so that its mount frame coincides with the base mount frame.

        Args:
            base_mount_path: Path to the mount frame on the base robot.
            attachment_prim_path: Path to the attachment robot prim.
            attachment_mount_path: Path to the mount frame on the attachment robot.
            offset: Pose of the attachment mount frame relative to the base mount frame. Defaults to None,
                in which case the two frames coincide.
        """
        cache = UsdGeom.XformCache()
        attachment_prim = self._stage.GetPrimAtPath(attachment_prim_path)
        mount_pose = cache.GetLocalToWorldTransform(self._stage.GetPrimAtPath(base_mount_path))
        if offset is not None:
            mount_pose = offset * mount_pose
        attachment_world = cache.GetLocalToWorldTransform(attachment_prim)
        # pose of the attachment mount frame relative to the attachment prim
        attachment_pose = (
            cache.GetLocalToWorldTransform(self._stage.GetPrimAtPath(attachment_mount_path))
            * attachment_world.GetInverse()
        )
        base_mount_pose = attachment_pose.GetInverse() * mount_pose
        attachment_parent_pose = cache.GetLocalToWorldTransform(attachment_prim.GetParent())
        attachment_pose_local = Gf.Transform(base_mount_pose * attachment_parent_pose.GetInverse())
        quat = attachment_pose_local.GetRotation().GetQuat()
        standardize_xform_ops(
            attachment_prim,
            translation=tuple(attachment_pose_local.GetTranslation()),
            orientation=(*quat.GetImaginary(), quat.GetReal()),
        )

    def assemble(
        self,
        base_prim_path: str,
        base_mount_path: str,
        attachment_prim_path: str,
        attachment_mount_path: str,
        mask_all_collisions: bool = False,
        offset: Gf.Matrix4d | None = None,
    ) -> AssembledBodies:
        """Weld the attachment robot onto the base robot at the two mount frames.

        This runs what ``begin_assembly`` and ``assemble`` do in Isaac Sim, on the stage's current edit target.
        The fixed joint keeps the attachment at the pose it was placed at, offset included.

        Args:
            base_prim_path: Path to the base robot prim.
            base_mount_path: Path to the mount frame on the base robot.
            attachment_prim_path: Path to the attachment robot prim.
            attachment_mount_path: Path to the mount frame on the attachment robot.
            mask_all_collisions: Whether to mask all collisions between the two robots.
            offset: Pose of the attachment mount frame relative to the base mount frame. Defaults to None,
                in which case the two frames coincide.

        Returns:
            The welded bodies.

        Raises:
            ValueError: If either mount frame is missing or has no rigid body at or above it,
                or the attachment is articulated but the base has no articulation root.
        """
        # validated before the attachment robot is moved, so an unusable mount frame leaves the stage untouched
        self._validate_base_articulation(base_prim_path, attachment_prim_path)
        self._validate_mount_frame(base_mount_path, "base")
        self._validate_mount_frame(attachment_mount_path, "attachment")
        self.place_attachment(base_mount_path, attachment_prim_path, attachment_mount_path, offset)
        return self._assemble_rigid_bodies(
            base_prim_path, attachment_prim_path, base_mount_path, attachment_mount_path, mask_all_collisions
        )

    def _validate_base_articulation(self, base_path: str, attach_path: str) -> str:
        """Require a base articulation before removing an articulated attachment's root.

        Args:
            base_path: Path to the base robot.
            attach_path: Path to the attachment, which may be nested under the base.

        Returns:
            Path to the base articulation root, or an empty string for non-articulated bodies.

        Raises:
            ValueError: If the attachment is articulated but the base has no articulation root.
        """
        attachment_path = Sdf.Path(attach_path)
        base_root_path = ""
        for prim in Usd.PrimRange(self._stage.GetPrimAtPath(base_path)):
            if not prim.GetPath().HasPrefix(attachment_path) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                base_root_path = prim.GetPath().pathString
                break
        if self.get_articulation_root_api_path(attach_path) and not base_root_path:
            raise ValueError(
                f"Base '{base_path}' has no active articulation root outside the attachment. "
                "Select the base robot's Physics variant (physx for PhysX simulation) before "
                "assembling an articulated attachment."
            )
        return base_root_path

    def _validate_mount_frame(self, mount_path: str, role: str) -> None:
        """Check that a mount frame can anchor the fixed joint that welds the robots together.

        Args:
            mount_path: Path to the mount frame prim to validate.
            role: Role of the frame (``"base"`` or ``"attachment"``), used in error messages.

        Raises:
            ValueError: If no mount frame was provided, if the mount frame prim does not exist,
                or if neither the mount frame nor any of its ancestors is a rigid body.
        """
        if not mount_path:
            raise ValueError(
                f"No {role} mount frame was provided. Automatic mount frame creation is not "
                "implemented; pass the path of a robot link or of a prim nested under one."
            )
        if not self._stage.GetPrimAtPath(mount_path).IsValid():
            raise ValueError(f"The {role} mount frame '{mount_path}' does not exist on the stage.")
        if not self.resolve_joint_body_path(mount_path):
            raise ValueError(
                f"The {role} mount frame '{mount_path}' has no rigid body at or above it, so the "
                "fixed joint created by the assembler cannot bind to it. The assembly would appear "
                "to succeed while the attachment robot loses every degree of freedom. Choose a "
                "mount frame that is a robot link or a prim nested under one."
            )

    def _set_joint_states_to_zero(self, prim_path: str) -> None:
        """Set all joint state values to zero for a prim and its children.

        Args:
            prim_path: Path to prim whose joint states should be zeroed.
        """
        for prim in Usd.PrimRange(self._stage.GetPrimAtPath(prim_path)):
            if not UsdPhysics.Joint(prim):
                continue
            if prim.HasProperty("state:angular:physics:position"):
                prim.GetProperty("state:angular:physics:position").Set(0.0)
            if prim.HasProperty("state:angular:physics:velocity"):
                prim.GetProperty("state:angular:physics:velocity").Set(0.0)

    def _assemble_rigid_bodies(
        self,
        base_path: str,
        attach_path: str,
        base_mount_path: str,
        attach_mount_path: str,
        mask_all_collisions: bool = True,
    ) -> AssembledBodies:
        """Assemble two rigid bodies into one physical structure.

        Args:
            base_path: Path to base robot.
            attach_path: Path to attach robot. The attach robot will be unrooted from the stage and attached only
                to the base robot.
            base_mount_path: Path to the frame in the base robot where there is the desired attach point.
            attach_mount_path: Path to the frame in the attach robot where there is the desired attach point.
            mask_all_collisions: Mask all collisions between attach robot and base robot.

        Returns:
            The welded bodies.

        Raises:
            ValueError: If either mount frame is missing or has no rigid body at or above it,
                or the attachment is articulated but the base has no articulation root.
        """
        # Re-checked here because this is the function that authors the joint. It must run before the attachment
        # robot's Articulation Root API is removed: once that is gone, a joint that cannot bind
        # leaves the attachment robot with no articulation at all and no DOFs.
        base_articulation_root_path = self._validate_base_articulation(base_path, attach_path)
        self._validate_mount_frame(base_mount_path, "base")
        self._validate_mount_frame(attach_mount_path, "attachment")

        attach_prim = self._stage.GetPrimAtPath(attach_path)
        articulation_root_path = self.get_articulation_root_api_path(attach_path)
        articulation_root = self._stage.GetPrimAtPath(articulation_root_path) if articulation_root_path else None
        if articulation_root is not None:
            # removed from a root joint too: Lab's property writers also match inactive prims
            articulation_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if self.is_root_joint(articulation_root):
                articulation_root.SetActive(False)
        # Find and remove any fixed joint that tie the robot to world
        root_joints = [p for p in Usd.PrimRange(attach_prim) if self.is_root_joint(p)]
        for root_joint in root_joints:
            root_joint.SetActive(False)

        # Find and Disable Fixed Joints that Tie Object B to the Stage
        root_joints = [p for p in Usd.PrimRange(attach_prim) if self.is_root_joint(p)]
        for root_joint in root_joints:
            root_joint.GetProperty("physics:jointEnabled").Set(False)

        if attach_prim.HasAttribute("physics:kinematicEnabled"):
            attach_prim.GetAttribute("physics:kinematicEnabled").Set(False)

        # Create fixed Joint between attach frames
        fixed_joint = self._create_fixed_joint(attach_mount_path, base_mount_path, attach_mount_path)

        collision_mask = None
        if mask_all_collisions:
            collision_mask = self.mask_collisions(base_articulation_root_path or base_path, attach_path)

        # Strange values can be written into the JointStateAPIs when nesting robots.
        # These values are supposed to be zero.
        # This can cause physics constraint violations and explosions.
        self._set_joint_states_to_zero(base_path)
        self._set_joint_states_to_zero(attach_path)

        return AssembledBodies(base_path, attach_path, fixed_joint, root_joints, articulation_root, collision_mask)

    def _create_fixed_joint(self, prim_path: str, target0: str, target1: str) -> UsdPhysics.FixedJoint:
        """Create a fixed joint between two bodies.

        Args:
            prim_path: Prim path under which to place the new fixed joint.
            target0: Prim path of frame at which to attach fixed joint.
            target1: Prim path of frame at which to attach fixed joint.

        Returns:
            A USD fixed joint.
        """
        fixed_joint_path = get_next_free_prim_path(prim_path + "/AssemblerFixedJoint", stage=self._stage)
        fixed_joint = UsdPhysics.FixedJoint.Define(self._stage, fixed_joint_path)

        fixed_joint_prim = fixed_joint.GetPrim()
        fixed_joint_prim.GetRelationship("physics:body0").SetTargets([Sdf.Path(target0)])
        fixed_joint_prim.GetRelationship("physics:body1").SetTargets([Sdf.Path(target1)])

        cache = UsdGeom.XformCache()
        set_opposite_body_transform(self._stage, cache, fixed_joint_prim, body0base=False, fixpos=True, fixrot=True)
        set_opposite_body_transform(self._stage, cache, fixed_joint_prim, body0base=True, fixpos=True, fixrot=True)

        return fixed_joint
