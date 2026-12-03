# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PhysX USD authoring must work without the Kit integration package."""

import subprocess
import sys
import textwrap

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.kitless, pytest.mark.ov]


def test_physx_authoring_without_kit_integration():
    """Schema writers and their tendon hook survive when the Kit package is absent."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import importlib.abc
            import math
            import sys

            class NoKit(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'isaaclab_isaacsim', 'isaacsim'} or fullname.startswith('omni.kit'):
                        raise ModuleNotFoundError(f'Kit dependency during USD authoring: {fullname}')

            sys.meta_path.insert(0, NoKit())
            from pxr import Plug, Usd, UsdGeom, UsdPhysics
            from isaaclab_ov.physics.schemas import physx_schema_paths
            from isaaclab_ov.sim.schemas import PhysxJointCfg, PhysxRigidBodyCfg, apply_physx_joint
            from isaaclab_ov.sim.spawners.materials import PhysxMaterialCfg
            from isaaclab.sim.schemas import apply_rigid_body_properties
            from isaaclab.sim.schemas.backend_hooks import skip_joint_drive
            from isaaclab.sim.spawners.materials import spawn_physics_material_from_fragments

            Plug.Registry().RegisterPlugins([str(path) for path in physx_schema_paths()])
            stage = Usd.Stage.CreateInMemory()
            body = UsdGeom.Xform.Define(stage, '/Body').GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body)
            apply_rigid_body_properties('/Body', [PhysxRigidBodyCfg(disable_gravity=True)], stage=stage)
            assert body.GetAttribute('physxRigidBody:disableGravity').Get() is True

            joint = UsdPhysics.RevoluteJoint.Define(stage, '/Joint').GetPrim()
            apply_physx_joint(PhysxJointCfg(max_joint_velocity=math.pi), '/Joint', stage)
            assert math.isclose(joint.GetAttribute('physxJoint:maxJointVelocity').Get(), 180.0)

            joint.AddAppliedSchema('PhysxTendonAxisAPI:child')
            assert skip_joint_drive(joint)
            joint.AddAppliedSchema('PhysxTendonAxisRootAPI:root')
            assert not skip_joint_drive(joint)
            material = spawn_physics_material_from_fragments(
                '/Material', PhysxMaterialCfg(compliant_contact_stiffness=2500.0), stage,
            )
            assert material.GetAttribute('physxMaterial:compliantContactStiffness').Get() == 2500.0
        """),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
