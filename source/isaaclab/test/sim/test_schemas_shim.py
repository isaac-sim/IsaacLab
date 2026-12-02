# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests that the forwarding shims resolve the PhysX cfgs that were relocated to
:mod:`isaaclab_isaacsim`. Covers both the schema cfgs (in :mod:`isaaclab.sim.schemas`) and the
material cfgs (in :mod:`isaaclab.sim.spawners.materials`).

These tests do not require Isaac Sim — only Python import semantics.
"""

import warnings

import pytest
from isaaclab_isaacsim.sim.schemas import schemas_cfg as physx_cfg
from isaaclab_isaacsim.sim.spawners.materials import physics_materials_cfg as physx_mat_cfg
from isaaclab_newton.sim.schemas import schemas_cfg as newton_cfg

import isaaclab.sim as sim_utils
import isaaclab.sim.schemas as schemas
import isaaclab.sim.schemas.schemas_cfg as schemas_cfg_submodule
import isaaclab.sim.spawners.materials as materials
import isaaclab.sim.spawners.materials.physics_materials_cfg as materials_cfg_submodule

pytestmark = pytest.mark.integration

FORWARDED_NAMES = [
    "RigidBodyPropertiesCfg",
    "JointDrivePropertiesCfg",
    "PhysxRigidBodyPropertiesCfg",
    "PhysxJointDrivePropertiesCfg",
    "CollisionPropertiesCfg",
    "PhysxCollisionPropertiesCfg",
    "DeformableBodyPropertiesCfg",
    "PhysxDeformableBodyPropertiesCfg",
    "ArticulationRootPropertiesCfg",
    "PhysxArticulationRootPropertiesCfg",
    "MeshCollisionPropertiesCfg",
    "ConvexHullPropertiesCfg",
    "ConvexDecompositionPropertiesCfg",
    "TriangleMeshPropertiesCfg",
    "TriangleMeshSimplificationPropertiesCfg",
    "SDFMeshPropertiesCfg",
    "PhysxConvexHullPropertiesCfg",
    "PhysxConvexDecompositionPropertiesCfg",
    "PhysxTriangleMeshPropertiesCfg",
    "PhysxTriangleMeshSimplificationPropertiesCfg",
    "PhysxSDFMeshPropertiesCfg",
    "FixedTendonPropertiesCfg",
    "SpatialTendonPropertiesCfg",
    "PhysxFixedTendonPropertiesCfg",
    "PhysxSpatialTendonPropertiesCfg",
]

# Deprecated forwarded names that ``test_schemas_deprecation.py`` does not already cover.
DEPRECATED_FORWARDED_NAMES = [
    "DeformableBodyPropertiesCfg",
    "FixedTendonPropertiesCfg",
    "SpatialTendonPropertiesCfg",
]

FORWARDED_MATERIAL_NAMES = [
    "DeformableBodyMaterialCfg",
    "RigidBodyMaterialCfg",
    "SurfaceDeformableBodyMaterialCfg",
    "PhysxRigidBodyMaterialCfg",
    "PhysxDeformableBodyMaterialCfg",
    "PhysxSurfaceDeformableBodyMaterialCfg",
]

DEPRECATED_FORWARDED_MATERIAL_NAMES = [
    "DeformableBodyMaterialCfg",
    "RigidBodyMaterialCfg",
    "SurfaceDeformableBodyMaterialCfg",
]

NEWTON_FORWARDED_NAMES = [
    "MujocoRigidBodyPropertiesCfg",
    "MujocoJointDrivePropertiesCfg",
    "NewtonRigidBodyPropertiesCfg",
    "NewtonJointDrivePropertiesCfg",
    "NewtonCollisionPropertiesCfg",
    "NewtonMeshCollisionPropertiesCfg",
    "NewtonSDFCollisionPropertiesCfg",
    "NewtonMaterialPropertiesCfg",
    "NewtonArticulationRootPropertiesCfg",
]


# (shim module, canonical module, names the shim forwards)
_FORWARDS = (
    [(shim, physx_cfg, FORWARDED_NAMES) for shim in (schemas, sim_utils, schemas_cfg_submodule)]
    + [(shim, newton_cfg, NEWTON_FORWARDED_NAMES) for shim in (schemas, sim_utils, schemas_cfg_submodule)]
    + [(shim, physx_mat_cfg, FORWARDED_MATERIAL_NAMES) for shim in (materials, materials_cfg_submodule, sim_utils)]
)


def test_shims_resolve_to_relocated_classes():
    """Every forwarding import path resolves to the same class object as the relocated definition."""
    for shim, canonical, names in _FORWARDS:
        for name in names:
            assert getattr(shim, name) is getattr(canonical, name), f"{shim.__name__}.{name}"


@pytest.mark.parametrize(
    "module, name",
    [(schemas, name) for name in DEPRECATED_FORWARDED_NAMES]
    + [(materials, name) for name in DEPRECATED_FORWARDED_MATERIAL_NAMES],
)
def test_deprecated_aliases_emit_deprecation_warning(module, name):
    """Instantiating each deprecated forwarded alias via the shim emits exactly one ``DeprecationWarning``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(module, name)()
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1, f"{name}: expected one DeprecationWarning, got {len(deprecations)}"
    assert "3.2" in str(deprecations[0].message)
