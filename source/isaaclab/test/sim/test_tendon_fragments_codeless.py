# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless coverage for PhysX tendon fragments using OVPhysX's codeless USD schemas."""

import dataclasses

import pytest

ovphysx = pytest.importorskip("ovphysx", reason="ovphysx wheel not installed")

from pxr import Plug, Usd

pytestmark = pytest.mark.ov


def _register_codeless_physx_schemas() -> None:
    from isaaclab_ov.physics.schemas import physx_schema_paths

    registry = Plug.Registry()
    registered_names = {plugin.name.casefold() for plugin in registry.GetAllPlugins()}
    schema_paths = [str(path) for path in physx_schema_paths() if path.parent.name.casefold() not in registered_names]
    if schema_paths:
        registry.RegisterPlugins(schema_paths)


def test_tendon_fragments_use_codeless_schema_names_and_types():
    from isaaclab_isaacsim.sim.schemas import PhysxTendonAttachmentRootCfg, PhysxTendonAxisCfg, PhysxTendonAxisRootCfg

    from isaaclab.sim.schemas import apply_fixed_tendon_properties, apply_spatial_tendon_properties
    from isaaclab.utils.string import to_camel_case

    _register_codeless_physx_schemas()

    for cfg_type, schema_type in (
        (PhysxTendonAxisRootCfg, "PhysxTendonAxisRootAPI"),
        (PhysxTendonAxisCfg, "PhysxTendonAxisAPI"),
        (PhysxTendonAttachmentRootCfg, "PhysxTendonAttachmentRootAPI"),
    ):
        definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema_type)
        assert definition is not None
        schema_properties = {
            str(Usd.SchemaRegistry.GetMultipleApplyNameTemplateBaseName(str(name)))
            for name in definition.GetPropertyNames()
            if "__INSTANCE_NAME__" in str(name)
        }
        cfg_properties = {
            to_camel_case(field.name, "cC")
            for field in dataclasses.fields(cfg_type)
            if field.name not in {"func", "instance_names"}
        }
        assert cfg_properties <= schema_properties

    stage = Usd.Stage.CreateInMemory()
    fixed = stage.DefinePrim("/Fixed", "Xform")
    fixed.AddAppliedSchema("PhysxTendonAxisRootAPI:index")
    fixed.AddAppliedSchema("PhysxTendonAxisRootAPI:thumb")
    child_axis = stage.DefinePrim("/Fixed/child", "Xform")
    child_axis.AddAppliedSchema("PhysxTendonAxisAPI:index")

    spatial = stage.DefinePrim("/Spatial", "Xform")
    spatial.AddAppliedSchema("PhysxTendonAttachmentRootAPI:cable")
    spatial.AddAppliedSchema("PhysxTendonAttachmentRootAPI:unused")
    spatial.AddAppliedSchema("PhysxTendonAttachmentLeafAPI:leaf0")

    assert apply_fixed_tendon_properties(
        "/Fixed(/.*)?",
        [
            PhysxTendonAxisRootCfg(instance_names="index", stiffness=3.0),
            PhysxTendonAxisCfg(instance_names="index", gearing=[-0.5], joint_axis=["rotX"]),
        ],
        stage,
    )
    assert apply_spatial_tendon_properties(
        "/Spatial",
        [PhysxTendonAttachmentRootCfg(instance_names="cable", stiffness=4.0, limit_stiffness=0.25)],
        stage,
    )

    assert fixed.GetAttribute("physxTendon:index:stiffness").Get() == pytest.approx(3.0)
    assert not fixed.GetAttribute("physxTendon:thumb:stiffness").HasAuthoredValue()
    for prim in (fixed, child_axis):
        assert list(prim.GetAttribute("physxTendon:index:gearing").Get()) == pytest.approx([-0.5])
        assert list(prim.GetAttribute("physxTendon:index:jointAxis").Get()) == ["rotX"]
    assert not fixed.GetAttribute("physxTendon:thumb:gearing").HasAuthoredValue()

    assert spatial.GetAttribute("physxTendon:cable:stiffness").Get() == pytest.approx(4.0)
    assert spatial.GetAttribute("physxTendon:cable:limitStiffness").Get() == pytest.approx(0.25)
    assert not spatial.GetAttribute("physxTendon:unused:stiffness").HasAuthoredValue()
    assert not spatial.GetAttribute("physxTendon:leaf0:stiffness").IsValid()
